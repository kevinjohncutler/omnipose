"""bench_arch -- where UnetND inference time goes, and what alternatives would cost.

Three sections, all timed on the best available device (CUDA > MPS > CPU):

1. stages   : each encoder/decoder level of the shipped UnetND, run standalone
              on tensors of the right shape (ms, share of total, MACs/pixel).
2. exec     : the shipped UnetND under execution-only variants that keep the
              trained weights valid (fp16, channels_last, cuDNN settings,
              torch.compile) plus two "timing only" probes that bound what
              reflect padding and unfolded BatchNorm cost.
3. proto    : candidate architectures in deployed form (BatchNorm folded,
              zero padding, no style vector). These need retraining; the
              numbers here are latency / parameter / MAC budgets only.

Weights are random: timing does not depend on them.

Example:
    python -u scripts/bench_arch.py --dim 2 --out outputs/bench_arch/mps_2d.json
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnipose.networks.network import UnetND


# ----------------------------------------------------------------------------
# timing helpers
# ----------------------------------------------------------------------------
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def timeit(fn, dev, warm=3, reps=10):
    with torch.inference_mode():
        for _ in range(warm):
            fn()
        sync(dev)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            sync(dev)
            ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def count(net, x):
    """Parameters and multiply-accumulates per input pixel (convs only)."""
    macs = [0.0]

    def hook(m, inp, out):
        k = float(np.prod(m.kernel_size))
        macs[0] += out[0].numel() * (m.in_channels / m.groups) * k

    hs = [m.register_forward_hook(hook) for m in net.modules()
          if isinstance(m, (nn.Conv2d, nn.Conv3d))]
    with torch.inference_mode():
        net(x)
    for h in hs:
        h.remove()
    npix = float(np.prod(x.shape[2:]))
    params = sum(p.numel() for p in net.parameters())
    return params, macs[0] / npix


# ----------------------------------------------------------------------------
# section 3: prototype architectures (deployed form)
# ----------------------------------------------------------------------------
def s2d(x, r, dim):
    if dim == 2:
        return F.pixel_unshuffle(x, r)
    B, C, D, H, W = x.shape
    x = x.view(B, C, D // r, r, H // r, r, W // r, r).permute(0, 1, 3, 5, 7, 2, 4, 6)
    return x.reshape(B, C * r ** 3, D // r, H // r, W // r)


def d2s(x, r, dim):
    if dim == 2:
        return F.pixel_shuffle(x, r)
    B, C, D, H, W = x.shape
    c = C // r ** 3
    x = x.view(B, c, r, r, r, D, H, W).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(B, c, D * r, H * r, W * r)


def conv(cin, cout, k, dim, groups=1, stride=1):
    C = nn.Conv2d if dim == 2 else nn.Conv3d
    pad = k // 2 if stride == 1 else 0
    return C(cin, cout, k, padding=pad, groups=groups, stride=stride)


TRAIN_FORM = False  # True keeps BatchNorm after each conv (training-time memory)


class Plain(nn.Module):
    """3x3 conv + ReLU. Deployed form folds BatchNorm into the conv;
    with TRAIN_FORM the BatchNorm is kept (Conv -> BN -> ReLU)."""
    def __init__(self, cin, cout, dim):
        super().__init__()
        self.c = conv(cin, cout, 3, dim)
        self.bn = (nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d)(cout) if TRAIN_FORM else None

    def forward(self, x):
        x = self.c(x)
        if self.bn is not None:
            return F.relu(self.bn(x), inplace=True)
        return F.relu(x)


class DWS(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 + ReLU."""
    def __init__(self, cin, cout, dim):
        super().__init__()
        self.dw = conv(cin, cin, 3, dim, groups=cin)
        self.pw = conv(cin, cout, 1, dim)

    def forward(self, x):
        return F.relu(self.pw(self.dw(x)))


class CNX(nn.Module):
    """ConvNeXt-style: depthwise 7x7, 1x1 expand x4, GELU, 1x1 project, residual.
    Norm omitted (optimistic: LayerNorm cannot be folded)."""
    def __init__(self, cin, cout, dim):
        super().__init__()
        self.proj = conv(cin, cout, 1, dim) if cin != cout else None
        self.dw = conv(cout, cout, 7, dim, groups=cout)
        self.p1 = conv(cout, 4 * cout, 1, dim)
        self.p2 = conv(4 * cout, cout, 1, dim)

    def forward(self, x):
        if self.proj is not None:
            x = self.proj(x)
        return x + self.p2(F.gelu(self.p1(self.dw(x))))


UNITS = {"plain": Plain, "dws": DWS, "cnx": CNX}


class Stage(nn.Module):
    def __init__(self, cin, cout, n, kind, dim):
        super().__init__()
        U = UNITS[kind]
        self.units = nn.ModuleList([U(cin if i == 0 else cout, cout, dim) for i in range(n)])
        self.res = kind != "cnx"

    def forward(self, x, skip=None):
        x = self.units[0](x)
        if skip is not None:
            x = x + skip
        i = 1
        while i < len(self.units):
            if self.res and i + 1 < len(self.units):
                x = x + self.units[i + 1](self.units[i](x))
                i += 2
            else:
                x = self.units[i](x)
                i += 1
        return x


class Proto(nn.Module):
    """U-Net with additive skips, in deployed form.

    stem: 'none'  -> first level at full resolution (as shipped)
          's2d'   -> pixel-unshuffle x2, whole net at half resolution,
                     pixel-shuffle head back to full resolution
          'light' -> one thin full-resolution conv (full_w channels) kept as a
                     skip, stride-2 conv into the trunk at half resolution,
                     one thin full-resolution conv after upsampling
    """
    def __init__(self, cin=1, nout=3, widths=(32, 64, 128, 256), nconv=4,
                 kind="plain", stem="none", dim=2, full_w=16):
        super().__init__()
        self.dim, self.stem = dim, stem
        c0 = cin
        if stem == "s2d":
            c0 = cin * 2 ** dim
        elif stem == "light":
            self.full_in = Plain(cin, full_w, dim)
            self.down0 = conv(full_w, widths[0], 2, dim, stride=2)
            self.up_proj = conv(widths[0], full_w, 1, dim)
            self.full_out = Plain(full_w, full_w, dim)
            c0 = widths[0]
        self.enc = nn.ModuleList()
        c = c0
        for w in widths:
            self.enc.append(Stage(c, w, nconv, kind, dim))
            c = w
        ups = list(widths[1:]) + [widths[-1]]
        self.dec = nn.ModuleList([Stage(ups[i], w, nconv, kind, dim)
                                  for i, w in enumerate(widths)])
        self.pool = (nn.MaxPool2d if dim == 2 else nn.MaxPool3d)(2)
        head_in = full_w if stem == "light" else widths[0]
        head_out = nout * 2 ** dim if stem == "s2d" else nout
        self.head = conv(head_in, head_out, 1, dim)

    def forward(self, x):
        if self.stem == "s2d":
            x = s2d(x, 2, self.dim)
        elif self.stem == "light":
            f = self.full_in(x)
            x = F.relu(self.down0(f))
        xs = []
        for i, e in enumerate(self.enc):
            if i:
                x = self.pool(x)
            x = e(x)
            xs.append(x)
        x = xs[-1]
        last = len(self.dec) - 1
        for i in range(last, -1, -1):
            if i < last:
                x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = self.dec[i](x, skip=xs[i])
        if self.stem == "s2d":
            return d2s(self.head(x), 2, self.dim)
        if self.stem == "light":
            x = F.interpolate(self.up_proj(x), scale_factor=2, mode="nearest") + f
            x = self.full_out(x)
        return self.head(x)


PROTOS = [
    # name, kwargs
    ("P0 shipped shape, deployed (32-256, 4 convs)", dict()),
    ("P1 2 convs/level (32-256)", dict(nconv=2)),
    ("P2 width 24-192, 4 convs", dict(widths=(24, 48, 96, 192))),
    ("P3 width 16-128, 4 convs", dict(widths=(16, 32, 64, 128))),
    ("P4 width 16-128, 2 convs", dict(widths=(16, 32, 64, 128), nconv=2)),
    ("P5 s2d stem, 32-256, 4 convs", dict(stem="s2d")),
    ("P6 s2d stem, 32-256, 2 convs", dict(stem="s2d", nconv=2)),
    ("P7 light full-res(16) + half-res trunk 32-256, 4 convs", dict(stem="light")),
    ("P8 light full-res(16) + half-res trunk 32-256, 2 convs", dict(stem="light", nconv=2)),
    ("P9 light full-res(16) + half-res trunk 24-192, 2 convs", dict(stem="light", nconv=2, widths=(24, 48, 96, 192))),
    ("P10 depthwise-separable, 32-256, 4 convs", dict(kind="dws")),
    ("P11 ConvNeXt-style, 32-256, 2 blocks", dict(kind="cnx", nconv=2)),
    ("P12 3 levels (32-128), 4 convs", dict(widths=(32, 64, 128))),
]


# ----------------------------------------------------------------------------
# section 2 helpers
# ----------------------------------------------------------------------------
def strip_bn(net):
    for name, m in list(net.named_children()):
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            setattr(net, name, nn.Identity())
        else:
            strip_bn(m)
    return net


def zero_pad(net):
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            m.padding_mode = "zeros"
    return net


def run_modes(net, x, dev, dim, reps):
    """fp32 / fp16 / (2D) channels_last timings for one net. Returns dict."""
    out = {}
    net = net.to(dev).eval()
    out["fp32"] = timeit(lambda: net(x), dev, reps=reps)
    try:
        nh, xh = copy.deepcopy(net).half(), x.half()
        out["fp16"] = timeit(lambda: nh(xh), dev, reps=reps)
    except Exception as e:  # noqa: BLE001
        out["fp16"] = None
        out["fp16_err"] = repr(e)[:120]
    if dim == 2:
        try:
            nc = copy.deepcopy(net).to(memory_format=torch.channels_last)
            xc = x.contiguous(memory_format=torch.channels_last)
            out["fp32_cl"] = timeit(lambda: nc(xc), dev, reps=reps)
            nch, xch = nc.half(), xc.half()
            out["fp16_cl"] = timeit(lambda: nch(xch), dev, reps=reps)
        except Exception as e:  # noqa: BLE001
            out["cl_err"] = repr(e)[:120]
    return out


def fmt(v):
    return "n/a" if v is None else f"{v:.1f}"


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shapes", default=None,
                    help="semicolon list of B,S (batch, side), e.g. '8,224;1,1024'")
    ap.add_argument("--skip", default="", help="comma list of sections to skip")
    args = ap.parse_args()
    dim, reps = args.dim, args.reps
    skip = set(args.skip.split(","))

    dev = pick_device()
    if args.shapes:
        shapes = [tuple(int(v) for v in s.split(",")) for s in args.shapes.split(";")]
    else:
        shapes = [(8, 224), (1, 1024)] if dim == 2 else [(1, 96)]
    nout = dim + 1
    nbase = [1, 32, 64, 128, 256]
    res = dict(device=str(dev), dim=dim, torch=torch.__version__,
               host=platform.node(), machine=platform.machine(), shapes=shapes)
    if dev.type == "cuda":
        res["gpu"] = torch.cuda.get_device_name(0)
    print(json.dumps(res))

    def mk():
        return UnetND(list(nbase), nout, 3, dim=dim).to(dev).eval()

    def X(B, S, c=1, scale=1):
        return torch.randn((B, c) + (S // scale,) * dim, device=dev)

    # ---------------- section 1: stages ----------------
    if "stages" not in skip:
        net = mk()
        nbup = net.nbaseup
        for (B, S) in shapes:
            rows = []
            for n in range(4):
                xin = X(B, S, nbase[n], 2 ** n)
                blk = net.downsample.down[n]
                t = timeit(lambda: blk(xin), dev, reps=reps)
                _, m = count(blk, xin)
                rows.append((f"down{n} ({nbase[n]}->{nbase[n+1]}, 1/{2**n})", t, m / (2 ** n) ** dim))
            style = torch.randn(B, nbup[-1], device=dev)
            for k in range(3, -1, -1):
                xin = X(B, S, nbup[k + 1], 2 ** k)
                y = X(B, S, nbup[k], 2 ** k)
                blk = net.upsample.up[k]
                t = timeit(lambda: blk(xin, y, style), dev, reps=reps)
                macs = [0.0]

                def hook(m_, inp, out):
                    macs[0] += out[0].numel() * m_.in_channels * float(np.prod(m_.kernel_size))
                hs = [m_.register_forward_hook(hook) for m_ in blk.modules()
                      if isinstance(m_, (nn.Conv2d, nn.Conv3d))]
                with torch.inference_mode():
                    blk(xin, y, style)
                for h in hs:
                    h.remove()
                rows.append((f"up{k} ({nbup[k+1]}->{nbup[k]}, 1/{2**k})", t, macs[0] / S ** dim))
            xfull = X(B, S)
            total = timeit(lambda: net(xfull), dev, reps=reps)
            ssum = sum(r[1] for r in rows)
            print(f"\n### stages, input {B} x 1 x {S}^{dim}  (whole net {total:.1f} ms, stage sum {ssum:.1f} ms)")
            print("| stage | ms | share | MACs per input pixel |")
            print("|---|---|---|---|")
            for name, t, m in rows:
                print(f"| {name} | {t:.2f} | {100*t/ssum:.0f}% | {m/1e3:.1f}k |")
            res[f"stages_{B}x{S}"] = dict(total=total, rows=rows)

    # ---------------- section 2: execution variants ----------------
    if "exec" not in skip:
        for (B, S) in shapes:
            x = X(B, S)
            rows = []
            if dev.type == "cuda":
                # omnipose default: deterministic FP32 lock (networks/precision.py)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
            base = run_modes(mk(), x, dev, dim, reps)
            rows.append(("shipped (omnipose default backend settings)", base))
            if dev.type == "cuda":
                torch.backends.cudnn.deterministic = False
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = True
                rows.append(("cuDNN unlocked (benchmark, non-deterministic, TF32)",
                             run_modes(mk(), x, dev, dim, reps)))
            rows.append(("zero padding instead of reflect (timing probe)",
                         run_modes(zero_pad(mk()), x, dev, dim, reps)))
            rows.append(("BatchNorm removed (timing probe: bound on folding)",
                         run_modes(strip_bn(mk()), x, dev, dim, reps)))
            rows.append(("zero padding + BatchNorm removed (timing probe)",
                         run_modes(strip_bn(zero_pad(mk())), x, dev, dim, reps)))
            if dev.type == "cuda":
                try:
                    cnet = torch.compile(mk())
                    t = timeit(lambda: cnet(x), dev, warm=5, reps=reps)
                    rows.append(("torch.compile (default mode)", dict(fp32=t)))
                    with torch.autocast("cuda", dtype=torch.float16):
                        t = timeit(lambda: cnet(x), dev, warm=5, reps=reps)
                    rows.append(("torch.compile + autocast fp16", dict(fp16=t)))
                except Exception as e:  # noqa: BLE001
                    rows.append((f"torch.compile failed: {repr(e)[:80]}", dict()))
            print(f"\n### execution variants of shipped UnetND, input {B} x 1 x {S}^{dim}")
            print("| variant | fp32 ms | fp16 ms | fp32 channels_last | fp16 channels_last |")
            print("|---|---|---|---|---|")
            for name, r in rows:
                print(f"| {name} | {fmt(r.get('fp32'))} | {fmt(r.get('fp16'))} | "
                      f"{fmt(r.get('fp32_cl'))} | {fmt(r.get('fp16_cl'))} |")
                for k in ("fp16_err", "cl_err"):
                    if k in r:
                        print(f"<!-- {name}: {k} {r[k]} -->")
            res[f"exec_{B}x{S}"] = rows

    # ---------------- section 3: prototypes ----------------
    if "proto" not in skip:
        ref_net = mk()
        p_ref, m_ref = count(ref_net, X(1, shapes[0][1]))
        for (B, S) in shapes:
            x = X(B, S)
            ref = run_modes(mk(), x, dev, dim, reps)
            rows = [("shipped UnetND", p_ref, m_ref, ref)]
            for name, kw in PROTOS:
                try:
                    net = Proto(cin=1, nout=nout, dim=dim, **kw).to(dev).eval()
                    p, m = count(net, X(1, S))
                    rows.append((name, p, m, run_modes(net, x, dev, dim, reps)))
                except Exception as e:  # noqa: BLE001
                    rows.append((name + f" FAILED {repr(e)[:80]}", 0, 0, dict()))
            print(f"\n### prototypes (deployed form, need retraining), input {B} x 1 x {S}^{dim}")
            print("| architecture | params M | MACs/pixel k | fp32 ms | fp16 ms | best ms | speedup vs shipped fp32 |")
            print("|---|---|---|---|---|---|---|")
            for name, p, m, r in rows:
                vals = [v for k, v in r.items() if isinstance(v, float)]
                best = min(vals) if vals else None
                sp = f"{ref['fp32']/best:.1f}x" if best else "n/a"
                print(f"| {name} | {p/1e6:.2f} | {m/1e3:.0f} | {fmt(r.get('fp32'))} | "
                      f"{fmt(r.get('fp16'))} | {fmt(best)} | {sp} |")
            res[f"proto_{B}x{S}"] = rows

    if args.out:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
        print("\nwrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
