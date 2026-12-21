"""Per-batch time of the batched GPU augmentation (transforms.augment_gpu) against the per-crop GPU path and the
CPU path of augment.random_rotate_and_resize, on real training data, plus a check of the illumination field
against opensimplex and the calibration of the diameter proxy.

    PYTHONPATH=src python scripts/bench_augment_gpu.py [--calib] [--nbatch 30]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "arch_suite"))
from run import DATASETS, load_data  # noqa: E402

from omnipose.transforms.augment import random_rotate_and_resize, augment_stats  # noqa: E402
from omnipose.transforms import augment_gpu as ag  # noqa: E402

DEV = torch.device("cuda")


def prep(images, labels, dim):
    X = [np.asarray(im, np.float32)[None] if np.ndim(im) == dim else np.asarray(im, np.float32) for im in images]
    Y = [np.asarray(lb) for lb in labels]
    keep = [i for i, (x, y) in enumerate(zip(X, Y)) if y.max() > 0 and all(s >= 8 for s in y.shape)]
    return [X[i] for i in keep], [Y[i] for i in keep]


def bench(name, X, Y, tyx, bs, nbatch, dim):
    rng = np.random.default_rng(0)
    batches = [rng.choice(len(X), bs, replace=len(X) < bs).tolist() for _ in range(nbatch + 3)]
    stats = {i: augment_stats(X[i], Y[i]) for i in range(len(X))}
    cache = ag.GpuSourceCache(DEV)
    res = {}

    def run_new(b):
        return ag.random_rotate_and_resize_batched([X[i] for i in b], [Y[i] for i in b], scale_range=1.5, tyx=tyx,
                                                   nchan=1, device=DEV, stats=[stats[i] for i in b], cache=cache,
                                                   inds=b).images

    def run_old(b, device):
        out = random_rotate_and_resize([X[i] for i in b], [Y[i] for i in b], scale_range=1.5, tyx=tyx, nchan=1,
                                       device=device, stats=[stats[i] for i in b])
        return out[0]

    # warm the cache over the whole dataset (one-time upload), then time
    for k in range(0, len(X), bs):
        run_new(list(range(k, min(k + bs, len(X)))))
    for label, fn in (("new GPU (batched)", run_new), ("old GPU (per crop)", lambda b: run_old(b, DEV)),
                      ("CPU (device=None)", lambda b: run_old(b, None))):
        n = nbatch if "CPU" not in label else max(5, nbatch // 3)
        for b in batches[:3]:
            fn(b)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for b in batches[3:3 + n]:
            out = fn(b)
            if isinstance(out, torch.Tensor):
                out.sum().item()
        torch.cuda.synchronize()
        res[label] = (time.perf_counter() - t) / n * 1e3
    rounds = []
    for b in batches[3:3 + nbatch]:
        run_new(b)
        rounds.append(ag.LAST_REDRAW_ROUNDS)
    print(f"[{name}] redraw rounds per batch (new): mean {np.mean(rounds):.2f} max {max(rounds)}", flush=True)
    print(f"[{name}] {bs} x {tyx}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in res.items()), flush=True)

    # intensity sanity: distribution of output values, new vs old GPU path
    def summ(fn):
        torch.manual_seed(1)
        v = torch.cat([fn(b).flatten() for b in batches[:20]]).float()
        return v.mean().item(), v.std().item(), (v == 0).float().mean().item(), (v >= 0.999).float().mean().item()
    for label, fn in (("new", run_new), ("old", lambda b: run_old(b, DEV))):
        m, s, z, o = summ(fn)
        print(f"[{name}] {label} images: mean {m:.3f} sd {s:.3f} frac0 {z:.4f} frac1 {o:.4f}", flush=True)
    return cache


def calib():
    """Illumination noise: the GPU path's field against opensimplex for the same seeds and fs (per-field maximum
    difference), and the time to make one batch of fields each way."""
    from opensimplex import OpenSimplex
    import math

    def cpu_field(tyx, fs, seed):
        dim = len(tyx)
        f = getattr(OpenSimplex(seed=seed), f"noise{dim}array")(*[np.arange(s, dtype=np.float32) / np.float64(fs)
                                                                  for s in tyx[::-1]])
        f = (f - f.min()) / (f.max() - f.min())
        if dim > 2:
            f = np.clip(0.5 + (f - 0.5) * math.sqrt(dim / 2), 0, 1)
        return f

    for tyx, fs, n in (((224, 224), 24.0, 8), ((224, 224), 60.0, 8), ((64, 64, 64), 16.0, 4)):
        torch.manual_seed(0)
        seeds = torch.randint(0, 2 ** 31, (n,)).tolist()                 # what _smooth_field draws after this seed
        torch.manual_seed(0)
        fr = ag._smooth_field(tyx, torch.full((n, 1), fs, device=DEV)).view(n, *tyx).cpu().numpy()
        t = time.perf_counter()
        cf = np.stack([cpu_field(tyx, fs, s) for s in seeds])
        t_cpu = (time.perf_counter() - t) * 1e3
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            ag._smooth_field(tyx, torch.full((n, 1), fs, device=DEV))
        torch.cuda.synchronize()
        t_gpu = (time.perf_counter() - t) / 10 * 1e3
        md = np.abs(cf - fr).reshape(n, -1).max(1)
        print(f"[calib noise] {n} x {tyx} fs {fs}: max |opensimplex - GPU| per field max {md.max():.1e} | "
              f"opensimplex {t_cpu:.1f} ms, GPU {t_gpu:.2f} ms per batch", flush=True)


def calib_diam(X, Y, tyx, name):
    from ocdkit.measure import diameters
    torch.manual_seed(0)
    r = []
    for k in range(0, min(len(X), 64), 8):
        b = list(range(k, min(k + 8, len(X))))
        lab = ag.random_rotate_and_resize_batched([X[i] for i in b], [Y[i] for i in b], scale_range=1.5, tyx=tyx,
                                                  nchan=1, device=DEV).labels.to(torch.int32)
        prox = ag._crop_diameter(lab).cpu().numpy() / ag.DIAM_GAIN[len(tyx)]
        for p, l in zip(prox, lab.cpu().numpy()):
            if l.max() > 0:
                r.append(diameters(l) / p)
    print(f"[calib diam] {name}: diameters / proxy median {np.median(r):.3f} (IQR {np.percentile(r, 25):.3f}"
          f"-{np.percentile(r, 75):.3f}, n {len(r)})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--nbatch", type=int, default=30)
    ap.add_argument("--only", default="", help="phase or sim3dwgpu")
    a = ap.parse_args()
    if a.calib:
        calib()
    for name, tyx, bs in (("phase", (224, 224), 8), ("sim3dwgpu", (64, 64, 64), 4)):
        if a.only and a.only != name:
            continue
        cfg = DATASETS[name]
        images, labels = load_data(cfg)[:2]
        X, Y = prep(images, labels, cfg["dim"])
        print(f"[{name}] {len(X)} training images, e.g. shape {X[0].shape}", flush=True)
        if a.calib:
            calib_diam(X, Y, tyx, name)
        bench(name, X, Y, tyx, bs, a.nbatch, cfg["dim"])
