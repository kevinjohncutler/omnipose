"""arch_suite/profile_step.py -- where one training step spends its time.

Runs the real `OmniModel.train` loop (num_workers=0: augmentation on the GPU in
the main process) and times each stage with explicit GPU synchronization at the
stage boundaries, so asynchronous CUDA work is charged to the stage that issued it.

    python scripts/arch_suite/profile_step.py --dataset sim3d --arch pre32
    python scripts/arch_suite/profile_step.py --dataset phase --arch unet --train_max 64
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

T = defaultdict(float)
N = defaultdict(int)
ON = [False]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(name, fn):
    def inner(*a, **k):
        if not ON[0]:
            return fn(*a, **k)
        sync()
        t = time.perf_counter()
        out = fn(*a, **k)
        sync()
        T[name] += time.perf_counter() - t
        N[name] += 1
        return out
    return inner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sim3d")
    ap.add_argument("--arch", default="pre32")
    ap.add_argument("--train_max", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--ref", action="store_true",
                    help="use the frozen pre-rewrite augmentation (outputs/repro/loader_equiv/augment_ref.py)")
    a = ap.parse_args()
    if a.ref:
        import importlib.util
        import omnipose.data.train as dtrain
        spec = importlib.util.spec_from_file_location(
            "augment_ref", HERE.parents[1] / "outputs" / "repro" / "loader_equiv" / "augment_ref.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)

        def _ref_rrr(*args, stats=None, **kw):     # the old function has no stats argument
            return ref.random_rotate_and_resize(*args, **kw)
        dtrain.random_rotate_and_resize = _ref_rrr
    a.init = "default"
    cfg = R.DATASETS[a.dataset]
    images, labels, links, names, *_ = R.load_data(cfg, 2, a.train_max)
    model = R.make_model(a, cfg)

    import omnipose.models.train as train_mod
    from omnipose.data.train import train_set
    from omnipose.transforms import augment as aug_mod
    train_set.__getitem__ = timed("1 augmentation (crop, warp, intensity) [loader]", train_set.__getitem__)
    train_set.compute_flows_gpu = timed("2 flow / distance targets from masks", train_set.compute_flows_gpu)
    train_mod.core_loss = timed("4 loss terms", train_mod.core_loss)
    model.net.forward = timed("3 network forward", model.net.forward)
    torch.Tensor.backward = timed("5 backward", torch.Tensor.backward)
    torch.nn.utils.clip_grad_norm_ = timed("6 gradient clipping", torch.nn.utils.clip_grad_norm_)
    if hasattr(aug_mod, "random_crop_warp"):
        aug_mod.random_crop_warp = timed("  (inside 1) random_crop_warp calls, incl. blank retries", aug_mod.random_crop_warp)
    import omnipose.core.affinity as aff_mod
    import omnipose.metrics.loss as mloss
    for mod in (aff_mod, mloss):
        if hasattr(mod, "_get_affinity_torch"):
            setattr(mod, "_get_affinity_torch",
                    timed("  (inside 4) affinity graphs for the affinity loss", getattr(mod, "_get_affinity_torch")))

    kw = dict(channels=None, channel_axis=None, normalize=True, save_path=None, learning_rate=cfg["lr"],
              batch_size=cfg["batch_size"], num_workers=0, min_train_masks=0, SGD=True, do_rescale=False,
              tyx=cfg.get("tyx"), symmetry_weight=cfg["symmetry_weight"])
    model.train(images, labels, links, n_epochs=1, **kw)          # warm-up (compilation, caches)
    steps = a.epochs * max(1, -(-len(images) // cfg["batch_size"]))
    ON[0] = True
    sync()
    t = time.perf_counter()
    model.train(images, labels, links, n_epochs=a.epochs, **kw)
    sync()
    wall = time.perf_counter() - t
    ON[0] = False
    nstep = max(N["3 network forward"] // (1 if cfg["symmetry_weight"] <= 0 else 1 + cfg["dim"]), 1)
    print(f"\n{'OLD loader' if a.ref else 'NEW loader'} dataset={a.dataset} arch={a.arch} batch={cfg['batch_size']} crop={cfg.get('tyx')} "
          f"steps={nstep} wall={wall:.1f}s ({1e3*wall/nstep:.0f} ms/step incl. per-run setup)")
    print("| stage | ms per step | share of timed stages | calls per step |")
    print("|---|---|---|---|")
    top = {k: v for k, v in T.items() if not k.startswith(" ")}
    tot = sum(top.values())
    for k in sorted(T):
        share = f"{100*T[k]/tot:.0f}%" if k in top else ""
        print(f"| {k.strip()} | {1e3*T[k]/nstep:.0f} | {share} | {N[k]/nstep:.1f} |")
    print(f"| sum of timed stages | {1e3*tot/nstep:.0f} | 100% | |")


if __name__ == "__main__":
    main()
