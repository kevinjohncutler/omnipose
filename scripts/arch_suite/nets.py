"""Candidate Omnipose networks for the architecture test suite.

All candidates are plain 3x3-conv U-Nets with additive skips, written so that
BatchNorm folds completely at inference (Conv -> BN -> ReLU, zero padding, no
style vector). They differ in width, convs per level, and where full-resolution
work happens:

  stem='none'  : first level at full resolution, like the shipped UnetND
  stem='light' : one thin full-resolution conv kept as a skip, a stride-2 conv
                 into a trunk that runs at half resolution, one thin
                 full-resolution conv after upsampling
  stem='s2d'   : space-to-depth by 2, whole net at half resolution, sub-pixel
                 (depth-to-space) output head

`build(name_or_spec, nchan, nout, dim)` returns a module whose forward returns
`(y, style)` like UnetND, so it can replace `OmniModel.net` directly.
`fuse(net)` returns an inference copy with every BatchNorm folded away.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


def _conv(cin, cout, k, dim, stride=1, bias=False):
    C = nn.Conv2d if dim == 2 else nn.Conv3d
    pad = k // 2 if stride == 1 else 0
    return C(cin, cout, k, padding=pad, stride=stride, bias=bias)


def _bn(c, dim):
    # same eps/momentum as the shipped UnetND
    return (nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d)(c, eps=1e-5, momentum=0.05)


class CB(nn.Module):
    """Conv -> BatchNorm (-> ReLU). BatchNorm is foldable into the conv."""

    def __init__(self, cin, cout, dim, k=3, stride=1, act=True):
        super().__init__()
        self.conv = _conv(cin, cout, k, dim, stride=stride)
        self.bn = _bn(cout, dim)
        self.act = act

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x, inplace=True) if self.act else x

    def fuse_(self):
        self.conv = fuse_conv_bn_eval(self.conv.eval(), self.bn.eval())
        self.bn = nn.Identity()


class Stage(nn.Module):
    """One resolution level.

    nconv=2: conv, conv
    nconv=4: conv, residual pair (conv, conv), conv
    The optional decoder skip is added after the first conv, before its ReLU.
    """

    def __init__(self, cin, cout, nconv, dim):
        super().__init__()
        if nconv not in (1, 2, 3, 4):
            raise ValueError("nconv must be 1..4")
        self.first = CB(cin, cout, dim, act=False)
        self.nconv = nconv
        if nconv == 2:
            self.rest = nn.ModuleList([CB(cout, cout, dim)])
        elif nconv == 3:
            self.rest = nn.ModuleList([CB(cout, cout, dim), CB(cout, cout, dim, act=False)])
        elif nconv == 4:
            self.rest = nn.ModuleList([CB(cout, cout, dim), CB(cout, cout, dim, act=False),
                                       CB(cout, cout, dim)])
        else:
            self.rest = nn.ModuleList()

    def forward(self, x, skip=None):
        x = self.first(x)
        if skip is not None:
            x = x + skip
        x = F.relu(x, inplace=True)
        if self.nconv == 2:
            x = self.rest[0](x)
        elif self.nconv >= 3:
            x = F.relu(x + self.rest[1](self.rest[0](x)), inplace=True)
            if self.nconv == 4:
                x = self.rest[2](x)
        return x


class ResStage(nn.Module):
    """One resolution level made of two ResNet basic blocks (post-activation, so
    every BatchNorm still folds). This mirrors the shipped level: block A has a 1x1
    projection shortcut and takes the decoder skip after its first conv; block B is
    an identity-shortcut block.
    """

    def __init__(self, cin, cout, dim):
        super().__init__()
        self.proj = CB(cin, cout, dim, k=1, act=False)
        self.a1 = CB(cin, cout, dim, act=False)
        self.a2 = CB(cout, cout, dim, act=False)
        self.b1 = CB(cout, cout, dim)
        self.b2 = CB(cout, cout, dim, act=False)

    def forward(self, x, skip=None):
        t = self.a1(x)
        if skip is not None:
            t = t + skip
        x = F.relu(self.proj(x) + self.a2(F.relu(t, inplace=True)), inplace=True)
        return F.relu(x + self.b2(self.b1(x)), inplace=True)


def space_to_depth(x, r, dim):
    if dim == 2:
        return F.pixel_unshuffle(x, r)
    B, C, D, H, W = x.shape
    x = x.view(B, C, D // r, r, H // r, r, W // r, r).permute(0, 1, 3, 5, 7, 2, 4, 6)
    return x.reshape(B, C * r ** 3, D // r, H // r, W // r)


def depth_to_space(x, r, dim):
    if dim == 2:
        return F.pixel_shuffle(x, r)
    B, C, D, H, W = x.shape
    c = C // r ** 3
    x = x.view(B, c, r, r, r, D, H, W).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(B, c, D * r, H * r, W * r)


class LiteUNet(nn.Module):
    def __init__(self, nchan=1, nout=3, dim=2, widths=(32, 64, 128, 256), nconv=2,
                 stem="light", full_w=16, full_nconv=1, full_in_nconv=1, up="nearest",
                 block="plain"):
        super().__init__()
        self.cfg = dict(nchan=nchan, nout=nout, dim=dim, widths=tuple(widths), nconv=nconv,
                        stem=stem, full_w=full_w, full_nconv=full_nconv,
                        full_in_nconv=full_in_nconv, up=up, block=block)
        mk = (lambda ci, co: ResStage(ci, co, dim)) if block == "res" else \
             (lambda ci, co: Stage(ci, co, nconv, dim))
        self.up = up
        self.dim, self.stem, self.nout = dim, stem, nout
        self.nbase = [nchan] + list(widths)   # read by run metadata / DataParallel calibration
        self.mkldnn = False
        c0 = nchan
        if stem == "s2d":
            c0 = nchan * 2 ** dim
        elif stem == "light":
            self.full_in = CB(nchan, full_w, dim)
            self.full_in_extra = nn.Sequential(*[CB(full_w, full_w, dim) for _ in range(full_in_nconv - 1)])
            self.down0 = CB(full_w, widths[0], dim, k=2, stride=2)
            # up='nearest': 1x1 conv then nearest upsampling (every 2x2 block shares one vector)
            # up='shuffle': 1x1 conv to full_w * 2^dim channels then depth-to-space, so each
            #               full-resolution pixel gets its own learned readout of the trunk
            #               (same number of elements as full_w channels at full resolution)
            up_c = full_w * (2 ** dim if up == "shuffle" else 1)
            self.up_proj = CB(widths[0], up_c, dim, k=1, act=False)
            self.full_out = nn.Sequential(*[CB(full_w, full_w, dim) for _ in range(full_nconv)])
            c0 = widths[0]
        elif stem != "none":
            raise ValueError(f"unknown stem {stem}")
        self.enc = nn.ModuleList()
        c = c0
        for w in widths:
            self.enc.append(mk(c, w))
            c = w
        ups = list(widths[1:]) + [widths[-1]]
        self.dec = nn.ModuleList([mk(ups[i], w) for i, w in enumerate(widths)])
        self.pool = (nn.MaxPool2d if dim == 2 else nn.MaxPool3d)(2)
        head_in = full_w if stem == "light" else widths[0]
        head_out = nout * 2 ** dim if stem == "s2d" else nout
        self.head = _conv(head_in, head_out, 1, dim, bias=True)

    def forward(self, x):
        if self.stem == "s2d":
            x = space_to_depth(x, 2, self.dim)
        elif self.stem == "light":
            f = self.full_in_extra(self.full_in(x))
            x = self.down0(f)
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
            y = depth_to_space(self.head(x), 2, self.dim)
        else:
            if self.stem == "light":
                u = self.up_proj(x)
                u = (depth_to_space(u, 2, self.dim) if self.up == "shuffle"
                     else F.interpolate(u, scale_factor=2, mode="nearest"))
                x = self.full_out(u + f)
            y = self.head(x)
        return y, y.new_zeros((y.shape[0], 1))   # (output, style placeholder)

    def he_init(self):
        """He (fan-out) init for the 3x3 convs and identity-at-start residual branches.

        With BatchNorm directly after every conv the weights are scale-invariant, so
        PyTorch's default init (about 6x smaller variance than He) acts like a ~6x larger
        learning rate; narrow variants never started learning with it at lr 0.2.
        """
        for m in self.modules():
            if isinstance(m, CB):
                nn.init.kaiming_normal_(m.conv.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():
            if isinstance(m, Stage) and m.nconv >= 3:
                nn.init.zeros_(m.rest[1].bn.weight)
            if isinstance(m, ResStage):
                nn.init.zeros_(m.a2.bn.weight)
                nn.init.zeros_(m.b2.bn.weight)
        return self

    # --- same persistence interface as UnetND ---
    def save_model(self, filename):
        torch.save(self.state_dict(), filename)

    def load_model(self, filename, cpu=False):
        dev = "cpu" if cpu else next(self.parameters()).device
        self.load_state_dict(torch.load(filename, map_location=dev, weights_only=True))


class BC(nn.Sequential):
    """Pre-activation unit, as in the shipped UnetND: BatchNorm -> ReLU -> Conv,
    here with zero padding (the ablation showed reflect padding does not matter)."""

    def __init__(self, cin, cout, dim, k=3, stride=1, relu=True):
        layers = [_bn(cin, dim)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        layers.append(_conv(cin, cout, k, dim, stride=stride, bias=True))
        super().__init__(*layers)


class PreStage(nn.Module):
    """The shipped residual level without the style vector: two pre-activation
    residual blocks, the first with a 1x1 projection shortcut; the decoder skip is
    added after the first conv (resdown / resup in networks/network.py)."""

    def __init__(self, cin, cout, dim):
        super().__init__()
        self.proj = BC(cin, cout, dim, k=1, relu=False)
        self.c0 = BC(cin, cout, dim)
        self.c1 = BC(cout, cout, dim)
        self.c2 = BC(cout, cout, dim)
        self.c3 = BC(cout, cout, dim)

    def forward(self, x, skip=None):
        t = self.c0(x)
        if skip is not None:
            t = t + skip
        x = self.proj(x) + self.c1(t)
        return x + self.c3(self.c2(x))


class PreUNet(nn.Module):
    """U-Net built from the shipped pre-activation residual levels (no style, zero
    padding), optionally with a thin full-resolution stage and the trunk at half
    resolution. stem='none' reproduces the shipped layout; stem='light' is the
    low-memory variant. BatchNorm does not fold here (it precedes the ReLU)."""

    def __init__(self, nchan=1, nout=3, dim=2, widths=(32, 64, 128, 256), stem="light",
                 full_w=16, up="shuffle", tail=1):
        super().__init__()
        self.cfg = dict(nchan=nchan, nout=nout, dim=dim, widths=tuple(widths), stem=stem,
                        full_w=full_w, up=up, tail=tail, block="pre")
        self.dim, self.stem, self.up, self.nout = dim, stem, up, nout
        self.nbase = [nchan] + list(widths)
        self.mkldnn = False
        c0 = nchan
        if stem == "light":
            self.full_in = _conv(nchan, full_w, 3, dim, bias=True)
            self.down0 = BC(full_w, widths[0], dim, k=2, stride=2)
            up_c = full_w * (2 ** dim if up == "shuffle" else 1)
            self.up_proj = BC(widths[0], up_c, dim, k=1)
            self.tail = nn.ModuleList([nn.Sequential(BC(full_w, full_w, dim), BC(full_w, full_w, dim))
                                       for _ in range(tail)])
            c0 = widths[0]
        elif stem != "none":
            raise ValueError(f"unknown stem {stem}")
        self.enc = nn.ModuleList()
        c = c0
        for w in widths:
            self.enc.append(PreStage(c, w, dim))
            c = w
        ups = list(widths[1:]) + [widths[-1]]
        self.dec = nn.ModuleList([PreStage(ups[i], w, dim) for i, w in enumerate(widths)])
        self.pool = (nn.MaxPool2d if dim == 2 else nn.MaxPool3d)(2)
        self.head = BC(full_w if stem == "light" else widths[0], nout, dim, k=1)

    def forward(self, x):
        if self.stem == "light":
            f = self.full_in(x)
            x = self.down0(f)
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
        if self.stem == "light":
            u = self.up_proj(x)
            u = (depth_to_space(u, 2, self.dim) if self.up == "shuffle"
                 else F.interpolate(u, scale_factor=2, mode="nearest"))
            x = u + f
            for t in self.tail:
                x = x + t(x)
        y = self.head(x)
        return y, y.new_zeros((y.shape[0], 1))

    def save_model(self, filename):
        torch.save(self.state_dict(), filename)

    def load_model(self, filename, cpu=False):
        dev = "cpu" if cpu else next(self.parameters()).device
        self.load_state_dict(torch.load(filename, map_location=dev, weights_only=True))


PRE_PRESETS = {
    "preU":    dict(stem="none"),                                   # shipped layout, no style, zero pad
    "preHalf": dict(stem="none", widths=(16, 32, 64, 128)),
    "pre16":   dict(stem="light", full_w=16, up="shuffle"),
    "pre16n":  dict(stem="light", full_w=16, up="nearest"),
    "pre32":   dict(stem="light", full_w=32, up="shuffle"),
    "pre16t2": dict(stem="light", full_w=16, up="shuffle", tail=2),
}

PRESETS = {
    # full-resolution first level (same layout as shipped), deployed-friendly form
    "plain4":   dict(stem="none", nconv=4),
    "plain2":   dict(stem="none", nconv=2),
    "half4":    dict(stem="none", nconv=4, widths=(16, 32, 64, 128)),
    "half2":    dict(stem="none", nconv=2, widths=(16, 32, 64, 128)),
    # thin full-resolution stage + trunk at half resolution
    "lite16x2": dict(stem="light", full_w=16, nconv=2),
    "lite16x4": dict(stem="light", full_w=16, nconv=4),
    "lite8x2":  dict(stem="light", full_w=8, nconv=2),
    "lite8x4":  dict(stem="light", full_w=8, nconv=4),
    "lite16x4f2": dict(stem="light", full_w=16, nconv=4, full_nconv=2),
    # learned (sub-pixel) upsampling out of the trunk, optionally a deeper thin full-res path
    "lite16x2ps":   dict(stem="light", full_w=16, nconv=2, up="shuffle"),
    "lite16x4ps":   dict(stem="light", full_w=16, nconv=4, up="shuffle"),
    "lite16x4ps22": dict(stem="light", full_w=16, nconv=4, up="shuffle", full_in_nconv=2, full_nconv=2),
    "lite32x2ps":   dict(stem="light", full_w=32, nconv=2, up="shuffle"),
    "lite32x4ps22": dict(stem="light", full_w=32, nconv=4, up="shuffle", full_in_nconv=2, full_nconv=2),
    # residual-block levels (two basic blocks per level, like the shipped net)
    "plainR":    dict(stem="none", block="res"),
    "halfR":     dict(stem="none", block="res", widths=(16, 32, 64, 128)),
    "lite16R":   dict(stem="light", full_w=16, block="res"),
    "lite16Rps": dict(stem="light", full_w=16, block="res", up="shuffle"),
    "lite32Rps": dict(stem="light", full_w=32, block="res", up="shuffle"),
    # everything at half resolution
    "s2d4":     dict(stem="s2d", nconv=4),
    "s2d2":     dict(stem="s2d", nconv=2),
}


def build(name, nchan=1, nout=3, dim=2, init="default"):
    if name in PRE_PRESETS:
        return PreUNet(nchan=nchan, nout=nout, dim=dim, **PRE_PRESETS[name])
    if name not in PRESETS:
        raise KeyError(f"unknown architecture {name}; choose from {sorted(PRESETS)} or 'unet'")
    net = LiteUNet(nchan=nchan, nout=nout, dim=dim, **PRESETS[name])
    return net.he_init() if init == "he" else net


def fuse(net):
    """Inference copy with every BatchNorm folded into its conv."""
    net = copy.deepcopy(net).eval()
    for m in net.modules():
        if isinstance(m, CB):
            m.fuse_()
    return net


if __name__ == "__main__":
    torch.manual_seed(0)
    for dim, S in ((2, 64), (3, 32)):
        x = torch.randn((2, 1) + (S,) * dim)
        for name in PRESETS:
            net = build(name, 1, dim + 1, dim)
            net.train()
            for _ in range(2):
                net(x)        # populate BatchNorm running stats
            net.eval()
            with torch.no_grad():
                y = net(x)[0]
                yf = fuse(net)(x)[0]
            assert y.shape == (2, dim + 1) + (S,) * dim, y.shape
            err = float((y - yf).abs().max())
            assert err < 1e-4, (name, err)
            npar = sum(p.numel() for p in net.parameters())
            print(f"{dim}D {name:11s} params {npar/1e6:6.2f}M  fuse max err {err:.1e}")
        for name in PRE_PRESETS:
            net = build(name, 1, dim + 1, dim).eval()
            with torch.no_grad():
                y = net(x)[0]
            assert y.shape == (2, dim + 1) + (S,) * dim, y.shape
            print(f"{dim}D {name:11s} params {sum(p.numel() for p in net.parameters())/1e6:6.2f}M")
    print("ok")
