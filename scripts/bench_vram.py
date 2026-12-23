"""bench_vram -- peak GPU memory per voxel for 3D Omnipose (CUDA only).

Sections:
  infer  : peak memory of one forward pass (shipped UnetND and prototypes), fp32 and fp16
  train  : peak memory of one forward+backward step, including the symmetry
           forwards as _train_step runs them, mixed precision, and checkpointing
  post   : peak memory of 3D mask reconstruction on synthetic cells, with the
           network replaced by a stub that returns ground-truth fields

    python -u scripts/bench_vram.py --out outputs/bench_arch/vram_cuda.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_arch as BA  # noqa: E402
from omnipose.networks.network import UnetND  # noqa: E402

DEV = torch.device("cuda")
MB = 1024 ** 2
NB = [1, 32, 64, 128, 256]

PROTOS = [
    ("P0 same shape, plain Conv-BN-ReLU, zero pad, no style", dict()),
    ("P1 2 convs/level", dict(nconv=2)),
    ("P3 half width (16-128), 4 convs", dict(widths=(16, 32, 64, 128))),
    ("P4 half width, 2 convs", dict(widths=(16, 32, 64, 128), nconv=2)),
    ("P5 s2d stem: whole net at half res, 4 convs", dict(stem="s2d")),
    ("P6 s2d stem, 2 convs", dict(stem="s2d", nconv=2)),
    ("P7 thin full-res(16) + half-res trunk, 4 convs", dict(stem="light")),
    ("P8 thin full-res(16) + half-res trunk, 2 convs", dict(stem="light", nconv=2)),
    ("P8b thin full-res(8) + half-res trunk, 2 convs", dict(stem="light", nconv=2, full_w=8)),
    ("P9 thin full-res(16) + half-res trunk 24-192, 2 convs", dict(stem="light", nconv=2, widths=(24, 48, 96, 192))),
]


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def first(y):
    return y[0] if isinstance(y, tuple) else y


def peak_infer(net, x, amp):
    clean()
    base = torch.cuda.memory_allocated()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            y = first(net(x))
        torch.cuda.synchronize()
        pk = torch.cuda.max_memory_allocated() - base
        del y
        return pk
    except torch.OutOfMemoryError:
        return None
    finally:
        clean()


def peak_train(net, x, amp=False, sym="none"):
    """sym: 'none' | 'as_coded' (3 flips, graphs kept as in _train_step) | 'no_grad'."""
    net.train()
    net.zero_grad(set_to_none=True)
    clean()
    base = torch.cuda.memory_allocated()
    try:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            y = first(net(x))
            loss = y.float().pow(2).mean()
            if sym != "none":
                losses = []
                y_sym = None
                for ax in (-3, -2, -1):
                    xb = torch.flip(x, dims=[ax])
                    if sym == "no_grad":
                        with torch.no_grad():
                            y_sym = torch.flip(first(net(xb)), dims=[ax])
                    else:
                        y_sym = first(net(xb))
                        y_sym = torch.flip(y_sym, dims=[ax])
                    losses.append(F.mse_loss(y_sym.detach().float(), y.float()))
                loss = loss + torch.stack(losses).mean()
        loss.backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base
    except torch.OutOfMemoryError:
        return None
    finally:
        net.zero_grad(set_to_none=True)
        clean()


def cell(pk, nvox):
    if pk is None:
        return "OOM"
    return f"{pk / MB:,.0f} MB ({pk / nvox:,.0f} B/voxel)"


def shipped(**kw):
    return UnetND(list(NB), 4, 3, dim=3, **kw).to(DEV)


def proto(kw, train_form):
    BA.TRAIN_FORM = train_form
    try:
        return BA.Proto(cin=1, nout=4, dim=3, **kw).to(DEV)
    finally:
        BA.TRAIN_FORM = False


# ---------------------------------------------------------------------------
def sec_infer(res, shapes):
    nets = [("shipped UnetND", lambda: shipped())] + \
           [(n, (lambda kw=kw: proto(kw, False))) for n, kw in PROTOS]
    for shp in shapes:
        nvox = int(np.prod(shp))
        x = torch.randn((1, 1) + tuple(shp), device=DEV)
        print(f"\n### inference peak memory, one forward pass, volume {' x '.join(map(str, shp))} ({nvox/1e6:.1f}M voxels)")
        print("| network | fp32 | fp16 autocast |")
        print("|---|---|---|")
        rows = []
        for name, mk in nets:
            net = mk().eval()
            a, b = peak_infer(net, x, False), peak_infer(net, x, True)
            rows.append((name, a, b))
            print(f"| {name} | {cell(a, nvox)} | {cell(b, nvox)} |", flush=True)
            del net
        res[f"infer_{'x'.join(map(str, shp))}"] = rows
        del x
        clean()


def sec_train(res, shp, B):
    nvox = int(np.prod(shp)) * B
    x = torch.randn((B, 1) + tuple(shp), device=DEV)
    print(f"\n### training peak memory, one forward+backward, batch {B} x {' x '.join(map(str, shp))} (bytes per voxel per sample)")
    print("| network / setting | fp32 | mixed precision |")
    print("|---|---|---|")
    rows = []

    def row(name, net, sym):
        a, b = peak_train(net, x, False, sym), peak_train(net, x, True, sym)
        rows.append((name, a, b))
        print(f"| {name} | {cell(a, nvox)} | {cell(b, nvox)} |", flush=True)

    net = shipped()
    row("shipped, 3 symmetry forwards as coded (default)", net, "as_coded")
    row("shipped, symmetry forwards under no_grad", net, "no_grad")
    row("shipped, no symmetry term", net, "none")
    del net
    net = shipped(checkpoint=True)
    row("shipped, checkpoint=True, no symmetry term", net, "none")
    del net
    for name, kw in PROTOS:
        net = proto(kw, True)
        row(name + " (no symmetry term)", net, "none")
        del net
    res["train"] = dict(shape=shp, batch=B, rows=rows)
    del x
    clean()


# ---------------------------------------------------------------------------
def synth_labels(shp, radius, spacing, seed=0):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    grids = [np.arange(spacing // 2, s, spacing) for s in shp]
    c = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    c += rng.uniform(-(spacing / 2 - radius), spacing / 2 - radius, c.shape).astype(np.float32)
    pts = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shp], indexing="ij"), -1).reshape(-1, 3)
    d, i = cKDTree(c).query(pts, workers=-1)
    lab = np.where(d < radius, i + 1, 0).astype(np.int32).reshape(shp)
    return lab


class FakeNet(torch.nn.Module):
    def __init__(self, fields):
        super().__init__()
        self.f = fields

    def forward(self, x):
        D = self.f.shape[0] - 1
        out = torch.zeros((x.shape[0], D + 1) + tuple(x.shape[2:]), device=x.device)
        out[:, D] = -5.0
        sl = tuple(slice((a - b) // 2, (a - b) // 2 + b) for a, b in zip(x.shape[2:], self.f.shape[1:]))
        out[(slice(None), slice(None)) + sl] = self.f
        return out, torch.zeros(x.shape[0], 256, device=x.device)

    def load_model(self, *a, **k):
        pass


def sec_post(res, shapes):
    import omnipose
    from omnipose import core, models
    import omnipose.models.eval as ev_mod

    phases = {}

    def wrap(fn, key):
        import functools

        @functools.wraps(fn)  # keep the signature: eval routes kwargs by inspecting it
        def inner(*a, **k):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            phases[key] = (torch.cuda.max_memory_allocated(), time.perf_counter() - t)
            torch.cuda.reset_peak_memory_stats()
            return out
        return inner

    ev_mod.follow_flows_batch = wrap(ev_mod.follow_flows_batch, "dense_euler")
    core.compute_masks = wrap(core.compute_masks, "compute_masks")

    model = models.OmniModel(gpu=True, pretrained_model=False, model_type=None,
                             dim=3, nclasses=2, nchan=1, arch='unet')
    real_net = model.net
    base_kw = dict(channels=None, mask_threshold=0, flow_threshold=0, omni=True, resample=True,
                   tile=False, niter=None, augment=False, show_progress=False, normalize=False)
    rows = []
    for shp, radius, spacing in shapes:
        nvox = int(np.prod(shp))
        lab = synth_labels(shp, radius, spacing)
        fg = float((lab > 0).mean())
        out = core.masks_to_flows(lab, use_gpu=True, device=DEV, omni=True, dim=3)
        _np = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
        mu, dist = _np(out.mu), _np(out.dists)
        dist = np.where(lab > 0, dist, -5.0)
        fields = torch.from_numpy(np.concatenate([5 * mu, dist[None]]).astype(np.float32)).to(DEV)
        del out
        vol = np.zeros(shp, np.float32)
        # real network forward at this size, for comparison
        clean()
        xpad = torch.zeros((1, 1) + tuple(s + 16 for s in shp), device=DEV)
        net_pk = peak_infer(real_net.eval(), xpad, False)
        net_pk16 = peak_infer(real_net.eval(), xpad, True)
        del xpad
        model.net = FakeNet(fields)
        for name, kw in (("affinity_seg", dict(affinity_seg=True, cluster=True)),
                         ("euler", dict(affinity_seg=False, cluster=False))):
            phases.clear()
            clean()
            t = time.perf_counter()
            try:
                r = model.eval(vol, **base_kw, **kw)
                ncell = int(np.max(r.masks))
                err = None
            except Exception as e:  # noqa: BLE001
                ncell, err = -1, repr(e)[:200]
            dt = time.perf_counter() - t
            row = dict(shape=list(shp), fg=fg, ncells_true=int(lab.max()), mode=name, ncells=ncell,
                       seconds=dt, err=err, net_fp32=net_pk, net_fp16=net_pk16,
                       dense_euler=phases.get("dense_euler"), compute_masks=phases.get("compute_masks"))
            rows.append(row)
            print(json.dumps(row), flush=True)
        model.net = real_net
        del fields
        clean()

    print("\n### 3D reconstruction peak GPU memory (network stubbed with ground-truth fields)")
    print("| volume | foreground | mode | cells found / true | network fwd fp32 | network fwd fp16 | dense Euler pass | compute_masks | eval seconds |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        nvox = int(np.prod(r["shape"]))
        g = lambda v: "n/a" if v is None else cell(v[0] if isinstance(v, (tuple, list)) else v, nvox)
        print(f"| {' x '.join(map(str, r['shape']))} | {100*r['fg']:.0f}% | {r['mode']} | {r['ncells']} / {r['ncells_true']} | "
              f"{g(r['net_fp32'])} | {g(r['net_fp16'])} | {g(r['dense_euler'])} | {g(r['compute_masks'])} | {r['seconds']:.1f} |")
        if r["err"]:
            print(f"<!-- {r['mode']} error: {r['err']} -->")
    res["post"] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--sections", default="infer,train,post")
    args = ap.parse_args()
    secs = set(args.sections.split(","))
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    print(json.dumps(res))
    if "infer" in secs:
        sec_infer(res, [(128, 128, 128), (32, 512, 512), (256, 256, 256)])
    if "train" in secs:
        sec_train(res, (64, 64, 64), 2)
    if "post" in secs:
        sec_post(res, [((128, 128, 128), 6, 18), ((128, 128, 128), 8, 18), ((32, 512, 512), 6, 18)])
    if args.out:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
        print("\nwrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
