"""The heavy steps of the graph augmentation (core/affinity_warp.py) as single Triton kernels.

They run on NVIDIA GPUs and, translated to Metal by metal_kernels.py, on Apple GPUs.

The torch versions build a shifted copy of the batch for every neighbor they look at, several dozen per step. These kernels
read each pixel's neighbors directly. Every function here replaces the torch function named in its docstring and gives the
same result bit for bit (tests/test_graph_triton.py); affinity_warp picks them when Triton is available and falls back to
torch otherwise. OMNI_AFFINITY_FAST=0 forces torch. Fixed shapes and no host sync, so a CUDA graph can hold them.
"""
from __future__ import annotations

import functools
import os

import torch

from . import metal_kernels
from .affinity_triton import device_ok, triton_cdiv

BITS = 62                       # affinity_warp.BITS_PER_WORD


def usable(t: torch.Tensor) -> bool:
    return t.device.type in ("cuda", "mps") and os.environ.get("OMNI_AFFINITY_FAST", "1") != "0" and device_ok(t)


@functools.cache
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def clamped(P, b, y, x, H, W, DY: tl.constexpr, DX: tl.constexpr, m):
        """P at the neighbor (DY, DX), clamped to the frame."""
        yy = tl.minimum(tl.maximum(y + DY, 0), H - 1)
        xx = tl.minimum(tl.maximum(x + DX, 0), W - 1)
        return tl.load(P + (b * H + yy) * W + xx, mask=m, other=0) != 0

    @triton.jit
    def inside(P, b, y, x, H, W, DY: tl.constexpr, DX: tl.constexpr, m):
        """P at the neighbor (DY, DX), False outside the frame."""
        yy = y + DY
        xx = x + DX
        ok = m & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        return tl.load(P + (b * H + yy) * W + xx, mask=ok, other=0) != 0

    @triton.jit
    def ring(AFF, FG, N, b, y, x, H, W, m):
        """Pixels around p that p is connected to, in ring order (affinity_warp._RING), clamped at the frame."""
        i = (b * H + y) * W + x
        c0 = (tl.load(AFF + 0 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, -1, -1, m)
        c1 = (tl.load(AFF + 1 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, -1, 0, m)
        c2 = (tl.load(AFF + 2 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, -1, 1, m)
        c3 = (tl.load(AFF + 5 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, 0, 1, m)
        c4 = (tl.load(AFF + 8 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, 1, 1, m)
        c5 = (tl.load(AFF + 7 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, 1, 0, m)
        c6 = (tl.load(AFF + 6 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, 1, -1, m)
        c7 = (tl.load(AFF + 3 * N + i, mask=m, other=0) != 0) & clamped(FG, b, y, x, H, W, 0, -1, m)
        return c0, c1, c2, c3, c4, c5, c6, c7

    @triton.jit
    def spur_bridge(AFF, N, b, y, x, H, W, m, c0, c1, c2, c3, c4, c5, c6, c7):
        """(fewer than 2 face connections, 2 or more groups around p): affinity_warp._flags without the foreground of p."""
        I: tl.constexpr = 1
        l0 = c0 & c1 & clamped(AFF + 5 * N, b, y, x, H, W, -1, -1, m)
        l1 = c1 & c2 & clamped(AFF + 5 * N, b, y, x, H, W, -1, 0, m)
        l2 = c2 & c3 & clamped(AFF + 7 * N, b, y, x, H, W, -1, 1, m)
        l3 = c3 & c4 & clamped(AFF + 7 * N, b, y, x, H, W, 0, 1, m)
        l4 = c4 & c5 & clamped(AFF + 3 * N, b, y, x, H, W, 1, 1, m)
        l5 = c5 & c6 & clamped(AFF + 3 * N, b, y, x, H, W, 1, 0, m)
        l6 = c6 & c7 & clamped(AFF + 1 * N, b, y, x, H, W, 1, -1, m)
        l7 = c7 & c0 & clamped(AFF + 1 * N, b, y, x, H, W, 0, -1, m)
        h1 = c1 & c3 & clamped(AFF + 8 * N, b, y, x, H, W, -1, 0, m)
        h3 = c3 & c5 & clamped(AFF + 6 * N, b, y, x, H, W, 0, 1, m)
        h5 = c5 & c7 & clamped(AFF + 0 * N, b, y, x, H, W, 1, 0, m)
        h7 = c7 & c1 & clamped(AFF + 2 * N, b, y, x, H, W, 0, -1, m)
        face = c1.to(tl.int32) + c3.to(tl.int32) + c5.to(tl.int32) + c7.to(tl.int32)
        V = face + c0.to(tl.int32) + c2.to(tl.int32) + c4.to(tl.int32) + c6.to(tl.int32)
        E = (l0.to(tl.int32) + l1.to(tl.int32) + l2.to(tl.int32) + l3.to(tl.int32) + l4.to(tl.int32) + l5.to(tl.int32)
             + l6.to(tl.int32) + l7.to(tl.int32) + h1.to(tl.int32) + h3.to(tl.int32) + h5.to(tl.int32) + h7.to(tl.int32))
        T = ((l1 & l2 & h1).to(tl.int32) + (l3 & l4 & h3).to(tl.int32) + (l5 & l6 & h5).to(tl.int32)
             + (l7 & l0 & h7).to(tl.int32))
        A = (h1 | (l1 & l2)) & (h3 | (l3 & l4)) & (h5 | (l5 & l6)) & (h7 | (l7 & l0))
        return face < 2, V - E + T + A.to(tl.int32) >= 2

    @triton.jit
    def pixels(N, H, W, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        x = i % W
        t = i // W
        return i, m, t // H, t % H, x

    @triton.jit
    def corner(LOCAL, base, y, x, hh, ww, m):
        yc = tl.minimum(tl.maximum(y, 0), hh - 1)
        xc = tl.minimum(tl.maximum(x, 0), ww - 1)
        lin = base + yc * ww + xc
        a = tl.load(LOCAL + lin, mask=m, other=0).to(tl.int32)
        return lin, tl.where((yc == y) & (xc == x), a, 0)

    @triton.jit
    def group(mem, J: tl.constexpr, w0, w1, w2, w3):
        s = mem >> (4 * J)
        z = tl.where((s & 1) != 0, w0, 0.0)
        z = z + tl.where((s & 2) != 0, w1, 0.0)
        z = z + tl.where((s & 4) != 0, w2, 0.0)
        return z + tl.where((s & 8) != 0, w3, 0.0)

    @triton.jit
    def vote_kernel(WORDS, LOCAL, BASE, HH, WW, UY, UX, LUT, RP, YP, XP, THR, N, H, W, NW: tl.constexpr, BLOCK: tl.constexpr):
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        base = tl.load(BASE + b, mask=m, other=0)
        hh = tl.load(HH + b, mask=m, other=1)
        ww = tl.load(WW + b, mask=m, other=1)
        uy = tl.load(UY + i, mask=m, other=0.0)
        ux = tl.load(UX + i, mask=m, other=0.0)
        y0f = tl.floor(uy)
        x0f = tl.floor(ux)
        fy = uy - y0f
        fx = ux - x0f
        y0 = y0f.to(tl.int64)
        x0 = x0f.to(tl.int64)
        g0, a0 = corner(LOCAL, base, y0, x0, hh, ww, m)
        g1, a1 = corner(LOCAL, base, y0, x0 + 1, hh, ww, m)
        g2, a2 = corner(LOCAL, base, y0 + 1, x0, hh, ww, m)
        g3, a3 = corner(LOCAL, base, y0 + 1, x0 + 1, hh, ww, m)
        f0 = (a0 >> 4) & 1
        f1 = (a1 >> 4) & 1
        f2 = (a2 >> 4) & 1
        f3 = (a3 >> 4) & 1
        code = (f0 + 2 * f1 + 4 * f2 + 8 * f3 + 16 * (((a0 >> 5) & 1) & f1) + 32 * (((a0 >> 7) & 1) & f2)
                + 64 * (((a0 >> 8) & 1) & f3) + 128 * (((a1 >> 6) & 1) & f2) + 256 * (((a1 >> 7) & 1) & f3)
                + 512 * (((a2 >> 5) & 1) & f3))
        mem = tl.load(LUT + code, mask=m, other=0)
        w0 = (1 - fy) * (1 - fx)
        w1 = (1 - fy) * fx
        w2 = fy * (1 - fx)
        w3 = fy * fx
        o0 = tl.where((mem & 1) != 0, w0, 0.0)
        o1 = tl.where((mem & 32) != 0, w1, 0.0)
        o2 = tl.where((mem & 1024) != 0, w2, 0.0)
        o3 = tl.where((mem & 32768) != 0, w3, 0.0)
        s0 = group(mem, 0, w0, w1, w2, w3) + 1e-3 * o0 + 3e-6
        s1 = group(mem, 1, w0, w1, w2, w3) + 1e-3 * o1 + 2e-6
        s2 = group(mem, 2, w0, w1, w2, w3) + 1e-3 * o2 + 1e-6
        s3 = group(mem, 3, w0, w1, w2, w3) + 1e-3 * o3
        best = s0
        pick = g0
        pick = tl.where(s1 > best, g1, pick)
        best = tl.maximum(best, s1)
        pick = tl.where(s2 > best, g2, pick)
        best = tl.maximum(best, s2)
        pick = tl.where(s3 > best, g3, pick)
        fg = o0 + o1 + o2 + o3 >= THR
        loc = pick - base
        yp = loc // ww
        tl.store(YP + i, yp.to(tl.int32), mask=m)
        tl.store(XP + i, (loc - yp * ww).to(tl.int32), mask=m)
        hw = H * W
        for q in tl.static_range(NW):
            v = tl.load(WORDS + pick * NW + q, mask=m & fg, other=0)
            tl.store(RP + (b * NW + q) * hw + i - b * hw, v, mask=m)

    @triton.jit
    def link_kernel(RP, YP, XP, AFF, FG, N, H, W, K, NW: tl.constexpr, BLOCK: tl.constexpr):
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        hw = H * W
        r = i - b * hw
        W2 = 2 * K + 1
        cb = K * W2 + K
        cw = cb // 62
        cs = (cb % 62).to(tl.int64)
        R = RP + b * NW * hw + r
        fg = ((tl.load(R + cw * hw, mask=m, other=0) >> cs) & 1) != 0
        tl.store(FG + i, fg.to(tl.uint8), mask=m)
        yp = tl.load(YP + i, mask=m, other=0)
        xp = tl.load(XP + i, mask=m, other=0)
        for k in tl.static_range(9):
            if k == 4:
                tl.store(AFF + k * N + i, tl.zeros([BLOCK], dtype=tl.uint8), mask=m)
            else:
                yy = tl.minimum(tl.maximum(y + (k // 3 - 1), 0), H - 1)
                xx = tl.minimum(tl.maximum(x + (k % 3 - 1), 0), W - 1)
                s = yy * W + xx
                oy = tl.load(YP + b * hw + s, mask=m, other=0) - yp
                ox = tl.load(XP + b * hw + s, mask=m, other=0) - xp
                ok = m & (oy >= -K) & (oy <= K) & (ox >= -K) & (ox <= K)
                bit = tl.where(ok, (oy + K) * W2 + (ox + K), 0)
                w = tl.load(R + (bit // 62) * hw, mask=ok, other=0)
                f = (tl.load(RP + (b * NW + cw) * hw + s, mask=m, other=0) >> cs) & 1
                a = ok & (((w >> (bit % 62).to(tl.int64)) & 1) != 0) & (f != 0)
                tl.store(AFF + k * N + i, a.to(tl.uint8), mask=m)

    @triton.jit
    def flags_kernel(AFF, FG, SP, BR, RING, N, H, W, BLOCK: tl.constexpr):
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        fg = tl.load(FG + i, mask=m, other=0) != 0
        c0, c1, c2, c3, c4, c5, c6, c7 = ring(AFF, FG, N, b, y, x, H, W, m)
        s, g = spur_bridge(AFF, N, b, y, x, H, W, m, c0, c1, c2, c3, c4, c5, c6, c7)
        tl.store(SP + i, (fg & s).to(tl.uint8), mask=m)
        tl.store(BR + i, (fg & g).to(tl.uint8), mask=m)
        r = (c0.to(tl.int32) + 2 * c1.to(tl.int32) + 4 * c2.to(tl.int32) + 8 * c3.to(tl.int32) + 16 * c4.to(tl.int32)
             + 32 * c5.to(tl.int32) + 64 * c6.to(tl.int32) + 128 * c7.to(tl.int32))
        tl.store(RING + i, r.to(tl.uint8), mask=m)

    @triton.jit
    def hurt_kernel(AFF, FG, REST, FLAGGED, CAND, HURT, N, H, W, BLOCK: tl.constexpr):
        # REST: the foreground without the candidates
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        rest = tl.load(REST + i, mask=m, other=0) != 0
        fg = tl.load(FG + i, mask=m, other=0) != 0
        cand = tl.load(CAND + i, mask=m, other=0) != 0
        flagged = tl.load(FLAGGED + i, mask=m, other=0) != 0
        c0, c1, c2, c3, c4, c5, c6, c7 = ring(AFF, REST, N, b, y, x, H, W, m)
        s, g = spur_bridge(AFF, N, b, y, x, H, W, m, c0, c1, c2, c3, c4, c5, c6, c7)
        any_fg = tl.zeros([BLOCK], dtype=tl.int32) != 0
        any_rest = any_fg
        for k in tl.static_range(9):
            if k != 4:
                a = tl.load(AFF + k * N + i, mask=m, other=0) != 0
                any_fg = any_fg | (a & inside(FG, b, y, x, H, W, k // 3 - 1, k % 3 - 1, m))
                any_rest = any_rest | (a & inside(REST, b, y, x, H, W, k // 3 - 1, k % 3 - 1, m))
        hurt = (rest & (s | g) & ~flagged) | (any_fg & fg & ~(any_rest & rest) & ~cand)
        tl.store(HURT + i, hurt.to(tl.uint8), mask=m)

    @triton.jit
    def unsafe_kernel(CAND, RING, HURT, OUT, N, H, W, BLOCK: tl.constexpr):
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        cand = tl.load(CAND + i, mask=m, other=0) != 0
        r = tl.load(RING + i, mask=m, other=0).to(tl.int32)
        u = ((r & 1) != 0) & inside(HURT, b, y, x, H, W, -1, -1, m)
        u = u | (((r & 2) != 0) & inside(HURT, b, y, x, H, W, -1, 0, m))
        u = u | (((r & 4) != 0) & inside(HURT, b, y, x, H, W, -1, 1, m))
        u = u | (((r & 8) != 0) & inside(HURT, b, y, x, H, W, 0, 1, m))
        u = u | (((r & 16) != 0) & inside(HURT, b, y, x, H, W, 1, 1, m))
        u = u | (((r & 32) != 0) & inside(HURT, b, y, x, H, W, 1, 0, m))
        u = u | (((r & 64) != 0) & inside(HURT, b, y, x, H, W, 1, -1, m))
        u = u | (((r & 128) != 0) & inside(HURT, b, y, x, H, W, 0, -1, m))
        tl.store(OUT + i, (cand & u).to(tl.uint8), mask=m)

    @triton.jit
    def erase_kernel(AFF, FG, RP, GONE, AO, FO, N, H, W, NW: tl.constexpr, BLOCK: tl.constexpr):
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        gone = tl.load(GONE + i, mask=m, other=0) != 0
        fg = tl.load(FG + i, mask=m, other=0) != 0
        tl.store(FO + i, (fg & ~gone).to(tl.uint8), mask=m)
        for k in tl.static_range(9):
            a = tl.load(AFF + k * N + i, mask=m, other=0) != 0
            a = a & ~gone & ~clamped(GONE, b, y, x, H, W, k // 3 - 1, k % 3 - 1, m)
            tl.store(AO + k * N + i, a.to(tl.uint8), mask=m)
        z = tl.zeros([BLOCK], dtype=tl.int64)
        for q in tl.static_range(NW):
            tl.store(RP + (b * NW + q) * H * W + i - b * H * W, z, mask=m & gone)

    @triton.jit
    def join_kernel(AFF, SOUND, BAD, SIDE, N, H, W, BLOCK: tl.constexpr):
        # p is one corner of a 2 x 2 block; the other three are sound and connected to one another
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        bad = m & (tl.load(BAD + i, mask=m, other=0) != 0)
        n = inside(SOUND, b, y, x, H, W, -1, 0, bad)
        s = inside(SOUND, b, y, x, H, W, 1, 0, bad)
        w = inside(SOUND, b, y, x, H, W, 0, -1, bad)
        e = inside(SOUND, b, y, x, H, W, 0, 1, bad)
        nw = inside(SOUND, b, y, x, H, W, -1, -1, bad)
        ne = inside(SOUND, b, y, x, H, W, -1, 1, bad)
        sw = inside(SOUND, b, y, x, H, W, 1, -1, bad)
        se = inside(SOUND, b, y, x, H, W, 1, 1, bad)
        R = AFF + 5 * N
        DL = AFF + 6 * N
        D = AFF + 7 * N
        DR = AFF + 8 * N
        a = (e & s & se & inside(D, b, y, x, H, W, 0, 1, bad) & inside(R, b, y, x, H, W, 1, 0, bad)
             & inside(DL, b, y, x, H, W, 0, 1, bad))
        c = (w & sw & s & inside(D, b, y, x, H, W, 0, -1, bad) & inside(R, b, y, x, H, W, 1, -1, bad)
             & inside(DR, b, y, x, H, W, 0, -1, bad))
        d = (n & ne & e & inside(R, b, y, x, H, W, -1, 0, bad) & inside(D, b, y, x, H, W, -1, 1, bad)
             & inside(DR, b, y, x, H, W, -1, 0, bad))
        f = (nw & n & w & inside(R, b, y, x, H, W, -1, -1, bad) & inside(D, b, y, x, H, W, -1, -1, bad)
             & inside(DL, b, y, x, H, W, -1, 0, bad))
        side = tl.where(a, 1, tl.where(c, -1, tl.where(d, 1, tl.where(f, -1, 0))))
        tl.store(SIDE + i, tl.where(bad, side, 0).to(tl.int8), mask=m)

    @triton.jit
    def inset(F, b, y, x, H, W, m):
        """(y, x) is background with 3 or more foreground face neighbors."""
        n = (inside(F, b, y, x, H, W, -1, 0, m).to(tl.int32) + inside(F, b, y, x, H, W, 0, -1, m).to(tl.int32)
             + inside(F, b, y, x, H, W, 0, 1, m).to(tl.int32) + inside(F, b, y, x, H, W, 1, 0, m).to(tl.int32))
        return ~inside(F, b, y, x, H, W, 0, 0, m) & (n >= 3)

    @triton.jit
    def notch_kernel(FG, FA, MM, OUT, N, H, W, BLOCK: tl.constexpr):
        i, m, b, y, x = pixels(N, H, W, BLOCK)
        mm = m & (tl.load(MM + i, mask=m, other=0) != 0)
        bad = tl.zeros([BLOCK], dtype=tl.int32) != 0
        for k in tl.static_range(9):
            if k % 2 == 1:
                yy = y + (k // 3 - 1)
                xx = x + (k % 3 - 1)
                ok = mm & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                bad = bad | (ok & inset(FA, b, yy, xx, H, W, ok) & ~inset(FG, b, yy, xx, H, W, ok))
        tl.store(OUT + i, bad.to(tl.uint8), mask=m)

    return dict(vote=vote_kernel, link=link_kernel, flags=flags_kernel, hurt=hurt_kernel, unsafe=unsafe_kernel,
                erase=erase_kernel, join=join_kernel, notch=notch_kernel)


def _kernel(name, t):
    return metal_kernels.kernels(__file__, name + "_kernel")[0] if t.device.type == "mps" else _kernels()[name]


def _run(name, shape, *args, block=256, **const):
    B, H, W = shape
    n = B * H * W
    if n:
        args = [a.view(torch.uint8) if isinstance(a, torch.Tensor) and a.dtype == torch.bool else a for a in args]
        with metal_kernels.on_device(args[0]):
            _kernel(name, args[0])[(triton_cdiv(n, block),)](*args, n, H, W, **const, BLOCK=block, num_warps=4, enable_fp_fusion=False)


def _bools(like, *lead):
    return torch.empty(tuple(lead) + tuple(like.shape[-3:]), dtype=torch.bool, device=like.device)


_lut_cache: dict = {}


def vote(words, local, base, hh, ww, uy, ux, table, thresh):
    """affinity_warp._vote for coordinates that are already padded. ``table``: affinity_warp._VOTE."""
    dev = words.device
    if str(dev) not in _lut_cache:
        bits = (table.reshape(1024, 16) > 0).astype("int64") @ (1 << torch.arange(16)).numpy()
        _lut_cache[str(dev)] = torch.from_numpy(bits).to(torch.int32).to(dev)
    B, H, W = uy.shape
    nw = words.shape[1]
    Rp = torch.empty((B, nw, H, W), dtype=torch.int64, device=dev)
    yp, xp = torch.empty((2, B, H, W), dtype=torch.int32, device=dev)
    _run("vote", (B, H, W), words.contiguous(), local.contiguous(), base.contiguous().view(-1), hh.contiguous().view(-1), ww.contiguous().view(-1),
         uy.contiguous(), ux.contiguous(), _lut_cache[str(dev)], Rp, yp, xp, thresh, NW=nw)
    return Rp, yp, xp


def warp_affinity(Rp, yp, xp, K):
    """affinity_warp.warp_affinity."""
    aff, fg = _bools(yp, 9), _bools(yp)
    B, H, W = yp.shape
    n = B * H * W
    if n:
        with metal_kernels.on_device(Rp):
            _kernel("link", Rp)[(triton_cdiv(n, 256),)](Rp.contiguous(), yp.contiguous(), xp.contiguous(), aff.view(torch.uint8), fg.view(torch.uint8),
                                                       n, H, W, int(K), NW=Rp.shape[1], BLOCK=256, num_warps=4)
    return aff, fg


def flags(aff, fg):
    """affinity_warp._flags; the ring masks come packed, bit i for ring position i (uint8)."""
    sp, br = _bools(fg), _bools(fg)
    r = torch.empty(fg.shape, dtype=torch.uint8, device=fg.device)
    _run("flags", fg.shape, aff.contiguous(), fg.contiguous(), sp, br, r)
    return sp, br, r


def erasable(aff, fg, sp, br, ring, cand):
    """affinity_warp._erasable, with the packed ring masks of ``flags``."""
    hurt, unsafe = _bools(fg), _bools(fg)
    _run("hurt", fg.shape, aff.contiguous(), fg.contiguous(), fg & ~cand, sp | br, cand, hurt)
    _run("unsafe", fg.shape, cand, ring, hurt, unsafe)
    return cand & ~unsafe, unsafe


def erase(aff, fg, Rp, gone):
    """affinity_warp._erase (Rp in place, contiguous)."""
    a, f = _bools(fg, 9), _bools(fg)
    _run("erase", fg.shape, aff.contiguous(), fg.contiguous(), Rp, gone.contiguous(), a, f, NW=Rp.shape[1])
    return a, f


def join_from(aff, sound, bad):
    """affinity_warp._join_from."""
    side = torch.empty(bad.shape, dtype=torch.int8, device=bad.device)
    _run("join", bad.shape, aff.contiguous(), sound, bad, side)
    return side != 0, side


def new_insets(fg, fa, mm):
    """affinity_warp._new_insets."""
    out = _bools(fg)
    _run("notch", fg.shape, fg.contiguous(), fa, mm, out)
    return out
