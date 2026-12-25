"""One iteration of Omnipose's full-grid eikonal solve (fields._eikonal_step) as a single Triton kernel.

fields._eikonal_step materializes all 3^D shifted copies of the field per iteration (``(3^D, *spatial)``
floats written and read back), which made the 3D solve GPU-bound at about 0.4 ms per iteration on a 64^3 x 4
batch. This kernel reads each voxel's neighbors directly, with the affinity graph packed once into one
32-bit mask per voxel (bit k = connected along step k), and writes only the new field.

Same arithmetic as eikonal_update_torch: per neighbor type (faces, edges, corners), the minimum over each
opposite pair, sorted with a sorting network, the masked sorted-sum update, the product over types, and
the 1/n-th root, times the foreground mask. Boundaries match _pad_and_stack_neighbors (replicate padding,
each coordinate clamped on its own) and the seam rule of _make_seam_mask (a step along the first spatial
axis that crosses a seam between concatenated crops reads the voxel itself). 2D and 3D, float32.

The non-iterative parts use the same design: first_step() is the t = 0 block of fields._iterate_grid (the
step kernel reading the bool affinity directly, packing it on the way, and not masking the foreground, then
a neighbor-mean kernel), and gradient() is fields._gradient_grid (a finite-difference kernel, then the
coherence-weighting kernel).

On Apple GPUs metal_kernels.py translates these kernels to Metal.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import torch
from ocdkit.utils.gpu import triton_ready

from . import metal_kernels


@functools.cache
def available() -> bool:
    """Whether Triton can start and has the features these kernels use.

    ``triton.language.extra.libdevice``
    (and ``enable_fp_fusion``) arrived in Triton 3.0; torch 2.2 and 2.3 ship Triton 2.x, which gets the torch
    path instead of an ImportError at the first launch."""
    try:
        import triton
        import triton.language  # noqa: F401
        from triton.language.extra import libdevice  # noqa: F401
        return int(triton.__version__.split(".")[0]) >= 3 and triton_ready()
    except Exception:
        return False


def supported(T, affinity, seam_ends, seam_starts) -> bool:
    """Whether step() applies.

    It needs CUDA or MPS float32, 2 or 3 spatial dims, and seams that are the regular tile seams of
    concatenate_labels (every L rows along the first axis)."""
    nd = T.dim()
    if not (T.dtype == torch.float32 and nd in (2, 3) and affinity.shape[0] == 3 ** nd):
        return False
    if T.device.type == 'mps':
        if not metal_kernels.available():
            return False
    elif not (T.is_cuda and available() and torch.version.hip is None
              and torch.cuda.get_device_capability(T.device) >= (7, 0)):
        return False
    return _seam_period(T.shape[0], seam_ends, seam_starts) is not None


def _seam_period(n0, seam_ends, seam_starts):
    """Tile length L if seams are exactly every L rows (as concatenate_labels makes them), n0 if none."""
    seam_ends, seam_starts = list(seam_ends), list(seam_starts)
    if not seam_ends and not seam_starts:
        return n0
    L = seam_starts[0] if seam_starts else seam_ends[0] + 1
    if L <= 0 or n0 % L:
        return None
    if seam_ends != [i * L - 1 for i in range(1, n0 // L)] or seam_starts != [i * L for i in range(1, n0 // L)]:
        return None
    return L


def pack_affinity(affinity: torch.Tensor) -> torch.Tensor:
    """``(3^D, *spatial)`` bool -> ``(*spatial)`` int32, bit k set where connected along step k."""
    n = affinity.shape[0]
    w = (torch.ones(n, dtype=torch.int32, device=affinity.device) << torch.arange(n, device=affinity.device,
                                                                                 dtype=torch.int32))
    return (affinity.to(torch.int32) * w.view(-1, *(1,) * (affinity.dim() - 1))).sum(0, dtype=torch.int32)


@functools.cache
def _constants(nd):
    """Per neighbor type: (f, fsq * npair / n) as float32, as eikonal_update_torch computes them."""
    fact = np.array([0.0] + [math.sqrt(k) for k in range(1, nd + 1)], np.float32)
    out = []
    for k in range(1, nd + 1):
        npair = sum(1 for s in itertools.product((-1, 0, 1), repeat=nd) if sum(map(abs, s)) == k) // 2
        f = torch.tensor(fact[k])
        fsq = (torch.tensor(fact) ** 2)[k] * (npair / nd)      # float32 like the torch code
        out.append((float(f), float(fsq)))
    return tuple(out)


@functools.cache
def _kernels():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _cs(a, b):
        return tl.minimum(a, b), tl.maximum(a, b)

    @triton.jit
    def _upd2(m0, m1, fsq):
        a0 = tl.minimum(m0, m1)
        a1 = tl.maximum(m0, m1)
        s = a0 + a1
        s2 = a0 * a0 + a1 * a1
        return 0.5 * (s + tl.sqrt(tl.maximum(s * s - 2 * (s2 - fsq), 0.0)))

    @triton.jit
    def _upd3(a0, a1, a2, f, fsq):
        a0, a1 = _cs(a0, a1)
        a1, a2 = _cs(a1, a2)
        a0, a1 = _cs(a0, a1)
        b0 = tl.where(a0 - a2 < f, a0, 0.0)
        b1 = tl.where(a1 - a2 < f, a1, 0.0)
        b2 = tl.where(a2 - a2 < f, a2, 0.0)
        s = b0 + b1 + b2
        s2 = b0 * b0 + b1 * b1 + b2 * b2
        return (1.0 / 3.0) * (s + tl.sqrt(tl.maximum(s * s - 3 * (s2 - fsq), 0.0)))

    @triton.jit
    def _upd4(a0, a1, a2, a3, f, fsq):
        a0, a1 = _cs(a0, a1)
        a2, a3 = _cs(a2, a3)
        a0, a2 = _cs(a0, a2)
        a1, a3 = _cs(a1, a3)
        a1, a2 = _cs(a1, a2)
        b0 = tl.where(a0 - a3 < f, a0, 0.0)
        b1 = tl.where(a1 - a3 < f, a1, 0.0)
        b2 = tl.where(a2 - a3 < f, a2, 0.0)
        b3 = tl.where(a3 - a3 < f, a3, 0.0)
        s = b0 + b1 + b2 + b3
        s2 = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3
        return 0.25 * (s + tl.sqrt(tl.maximum(s * s - 4 * (s2 - fsq), 0.0)))

    @triton.jit
    def _upd6(a0, a1, a2, a3, a4, a5, f, fsq):
        # optimal 12-comparator network for 6 inputs
        a0, a5 = _cs(a0, a5)
        a1, a3 = _cs(a1, a3)
        a2, a4 = _cs(a2, a4)
        a1, a2 = _cs(a1, a2)
        a3, a4 = _cs(a3, a4)
        a0, a3 = _cs(a0, a3)
        a2, a5 = _cs(a2, a5)
        a0, a1 = _cs(a0, a1)
        a2, a3 = _cs(a2, a3)
        a4, a5 = _cs(a4, a5)
        a1, a2 = _cs(a1, a2)
        a3, a4 = _cs(a3, a4)
        b0 = tl.where(a0 - a5 < f, a0, 0.0)
        b1 = tl.where(a1 - a5 < f, a1, 0.0)
        b2 = tl.where(a2 - a5 < f, a2, 0.0)
        b3 = tl.where(a3 - a5 < f, a3, 0.0)
        b4 = tl.where(a4 - a5 < f, a4, 0.0)
        b5 = tl.where(a5 - a5 < f, a5, 0.0)
        s = b0 + b1 + b2 + b3 + b4 + b5
        s2 = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3 + b4 * b4 + b5 * b5
        return (1.0 / 6.0) * (s + tl.sqrt(tl.maximum(s * s - 6 * (s2 - fsq), 0.0)))

    @triton.jit
    def _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, DY: tl.constexpr, DX: tl.constexpr):
        K: tl.constexpr = (DY + 1) * 3 + (DX + 1)
        yy = tl.minimum(tl.maximum(y + DY, 0), Y - 1)
        xx = tl.minimum(tl.maximum(x + DX, 0), X - 1)
        v = tl.load(T + yy * X + xx, mask=m, other=0.0)
        if DY > 0:
            v = tl.where(s_end, tself, v)
        if DY < 0:
            v = tl.where(s_start, tself, v)
        return tl.where(((bits >> K) & 1) != 0, v, 0.0)

    @triton.jit
    def _pack(AFF, i, N, m, NK: tl.constexpr):
        # bit k = affinity[k] at this voxel; AFF is the (NK, N) bool affinity viewed as uint8
        bits = tl.zeros_like(i)
        for k in tl.static_range(NK):
            a = tl.load(AFF + k * N + i, mask=m, other=0)
            bits = bits | ((a != 0).to(tl.int32) << k)
        return bits

    @triton.jit
    def _bits(AFF, B, i, N, m, NK: tl.constexpr, FROM_AFF: tl.constexpr):
        # FROM_AFF: pack the bool affinity here and store the bits for the next kernel
        if FROM_AFF:
            bits = _pack(AFF, i, N, m, NK)
            tl.store(B + i, bits, mask=m)
        else:
            bits = tl.load(B + i, mask=m, other=0)
        return bits

    @triton.jit
    def step2d(T, B, AFF, OUT, Y, X, L, f1, q1, f2, q2, BLOCK: tl.constexpr, FROM_AFF: tl.constexpr,
               MASK_FG: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < Y * X
        y = i // X
        x = i % X
        bits = _bits(AFF, B, i, Y * X, m, 9, FROM_AFF)
        tself = tl.load(T + i, mask=m, other=0.0)
        s_end = ((y % L) == L - 1) & (y < Y - 1)
        s_start = ((y % L) == 0) & (y > 0)
        # faces: pairs (1,7) (3,5); diagonals: (0,8) (2,6)
        n1 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, -1, 0)
        n7 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, 1, 0)
        n3 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, 0, -1)
        n5 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, 0, 1)
        n0 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, -1, -1)
        n8 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, 1, 1)
        n2 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, -1, 1)
        n6 = _nb2(T, y, x, Y, X, bits, tself, s_end, s_start, m, 1, -1)
        u1 = _upd2(tl.minimum(n1, n7), tl.minimum(n3, n5), q1)
        u2 = _upd2(tl.minimum(n0, n8), tl.minimum(n2, n6), q2)
        phi = u1 * u2
        out = tl.sqrt(phi)
        if MASK_FG:
            out = tl.where(bits != 0, out, 0.0)
        tl.store(OUT + i, out, mask=m)

    @triton.jit
    def _nb3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, DZ: tl.constexpr, DY: tl.constexpr, DX: tl.constexpr):
        K: tl.constexpr = ((DZ + 1) * 3 + (DY + 1)) * 3 + (DX + 1)
        zz = tl.minimum(tl.maximum(z + DZ, 0), Z - 1)
        yy = tl.minimum(tl.maximum(y + DY, 0), Y - 1)
        xx = tl.minimum(tl.maximum(x + DX, 0), X - 1)
        v = tl.load(T + (zz * Y + yy) * X + xx, mask=m, other=0.0)
        if DZ > 0:
            v = tl.where(s_end, tself, v)
        if DZ < 0:
            v = tl.where(s_start, tself, v)
        return tl.where(((bits >> K) & 1) != 0, v, 0.0)

    @triton.jit
    def _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, DZ: tl.constexpr, DY: tl.constexpr, DX: tl.constexpr):
        a = _nb3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, DZ, DY, DX)
        b = _nb3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -DZ, -DY, -DX)
        return tl.minimum(a, b)

    @triton.jit
    def step3d(T, B, AFF, OUT, Z, Y, X, L, f1, q1, f2, q2, f3, q3, BLOCK: tl.constexpr, FROM_AFF: tl.constexpr,
               MASK_FG: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < Z * Y * X
        x = i % X
        y = (i // X) % Y
        z = i // (X * Y)
        bits = _bits(AFF, B, i, Z * Y * X, m, 27, FROM_AFF)
        tself = tl.load(T + i, mask=m, other=0.0)
        s_end = ((z % L) == L - 1) & (z < Z - 1)
        s_start = ((z % L) == 0) & (z > 0)
        # faces (3 pairs), in the order of inds[1] = [4, 10, 12, ...]: steps (-1,0,0) (0,-1,0) (0,0,-1)
        a0 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, 0, 0)
        a1 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, 0, -1, 0)
        a2 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, 0, 0, -1)
        u1 = _upd3(a0, a1, a2, f1, q1)
        # edges (6 pairs): inds[2] first half = [1, 3, 5, 7, 9, 11]
        e0 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, -1, 0)
        e1 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, 0, -1)
        e2 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, 0, 1)
        e3 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, 1, 0)
        e4 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, 0, -1, -1)
        e5 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, 0, -1, 1)
        u2 = _upd6(e0, e1, e2, e3, e4, e5, f2, q2)
        # corners (4 pairs): inds[3] first half = [0, 2, 6, 8]
        c0 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, -1, -1)
        c1 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, -1, 1)
        c2 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, 1, -1)
        c3 = _pmin3(T, z, y, x, Z, Y, X, bits, tself, s_end, s_start, m, -1, 1, 1)
        u3 = _upd4(c0, c1, c2, c3, f3, q3)
        phi = u1 * u2 * u3
        out = libdevice.pow(phi, 1.0 / 3.0)
        if MASK_FG:
            out = tl.where(bits != 0, out, 0.0)
        tl.store(OUT + i, out, mask=m)

    # ── Dimension-generic helpers for the smoothing and gradient kernels ─────────────────────────────────────
    # 2D runs as 3D with Z = 1. Step K of kernel_setup(ND) (itertools.product order) has offsets
    # (DZ, DY, DX) = (K // 9 - 1, K // 3 % 3 - 1, K % 3 - 1) in 3D and (0, K // 3 - 1, K % 3 - 1) in 2D; D0 is
    # the offset along the first spatial axis, the one the seams of concatenate_labels cut.

    @triton.jit
    def _coords(i, Z, Y, X, L, ND: tl.constexpr):
        # (the body must use tl: Triton resolves the string annotations from the function's closure)
        tl.static_assert((ND == 2) or (ND == 3))
        x = i % X
        y = (i // X) % Y
        z = i // (X * Y)
        if ND == 3:
            a0 = z
            n0 = Z
        else:
            a0 = y
            n0 = Y
        s_end = ((a0 % L) == L - 1) & (a0 < n0 - 1)
        s_start = ((a0 % L) == 0) & (a0 > 0)
        return z, y, x, s_end, s_start

    @triton.jit
    def _nbg(P, z, y, x, Z, Y, X, pself, s_end, s_start, m,
             D0: tl.constexpr, DZ: tl.constexpr, DY: tl.constexpr, DX: tl.constexpr):
        # P at the neighbor (DZ, DY, DX): replicate padding per coordinate, seam rule of _make_seam_mask
        zz = tl.minimum(tl.maximum(z + DZ, 0), Z - 1)
        yy = tl.minimum(tl.maximum(y + DY, 0), Y - 1)
        xx = tl.minimum(tl.maximum(x + DX, 0), X - 1)
        v = tl.load(P + (zz * Y + yy) * X + xx, mask=m, other=0.0)
        if D0 > 0:
            v = tl.where(s_end, pself, v)
        if D0 < 0:
            v = tl.where(s_start, pself, v)
        return v

    @triton.jit
    def _nbk(P, z, y, x, Z, Y, X, pself, s_end, s_start, m, K: tl.constexpr, ND: tl.constexpr):
        # P at step K of kernel_setup(ND); the opposite step is NK - 1 - K
        tl.static_assert((ND == 2) or (ND == 3))
        DX: tl.constexpr = K % 3 - 1
        DY: tl.constexpr = (K // 3) % 3 - 1
        DZ: tl.constexpr = (K // 9 - 1) * (ND - 2)
        D0: tl.constexpr = DZ * (ND - 2) + DY * (3 - ND)
        return _nbg(P, z, y, x, Z, Y, X, pself, s_end, s_start, m, D0, DZ, DY, DX)

    @triton.jit
    def smooth(TN, B, OUT, Z, Y, X, L, ND: tl.constexpr, BLOCK: tl.constexpr):
        # _iterate_grid's first-step smoothing: mean over all 3^ND steps of the connected neighbors (the
        # center step included, as its affinity bit says), times the foreground (any bit set)
        NK: tl.constexpr = 9 + 18 * (ND - 2)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < Z * Y * X
        z, y, x, s_end, s_start = _coords(i, Z, Y, X, L, ND)
        bits = tl.load(B + i, mask=m, other=0)
        tself = tl.load(TN + i, mask=m, other=0.0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for K in tl.static_range(NK):
            v = _nbk(TN, z, y, x, Z, Y, X, tself, s_end, s_start, m, K, ND)
            acc += tl.where(((bits >> K) & 1) != 0, v, 0.0)
        out = acc * (1.0 / NK)
        tl.store(OUT + i, tl.where(bits != 0, out, 0.0), mask=m)

    @triton.jit
    def _gacc(a0, a1, a2, d2, K: tl.constexpr, ND: tl.constexpr, TYPE: tl.constexpr):
        # a_c += 2 step[K][c] (T_hi - T_lo) if step K is of neighbor type TYPE (= number of nonzero offsets)
        tl.static_assert((ND == 2) or (ND == 3))
        DX: tl.constexpr = K % 3 - 1
        DY: tl.constexpr = (K // 3) % 3 - 1
        DZ: tl.constexpr = (K // 9 - 1) * (ND - 2)
        S0: tl.constexpr = DZ * (ND - 2) + DY * (3 - ND)
        S1: tl.constexpr = DY * (ND - 2) + DX * (3 - ND)
        S2: tl.constexpr = DX * (ND - 2)
        TY: tl.constexpr = DZ * DZ + DY * DY + DX * DX
        if TY == TYPE:
            if S0 > 0:
                a0 = a0 + d2
            if S0 < 0:
                a0 = a0 - d2
            if S1 > 0:
                a1 = a1 + d2
            if S1 < 0:
                a1 = a1 - d2
            if S2 > 0:
                a2 = a2 + d2
            if S2 < 0:
                a2 = a2 - d2
        return a0, a1, a2

    @triton.jit
    def grad_mu(T, AFF, B, MU, Z, Y, X, L, q1, w1, q2, w2, q3, w3, ND: tl.constexpr, BLOCK: tl.constexpr):
        # The finite-difference flow of _gradient_grid (mu, before the coherence weighting), and the packed
        # affinity for grad_out. Per neighbor type t: sum over its opposite pairs (lo, hi) of
        # 2 * step[hi] * (T[hi] - T[lo]) (connected neighbors only), in the pair order of the torch matmul,
        # divided by (2 f_t)^2 and by npair_t / ND; then the mean over types.
        NK: tl.constexpr = 9 + 18 * (ND - 2)
        N = Z * Y * X
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        z, y, x, s_end, s_start = _coords(i, Z, Y, X, L, ND)
        bits = _pack(AFF, i, N, m, NK)
        tl.store(B + i, bits, mask=m)
        tself = tl.load(T + i, mask=m, other=0.0)
        a10 = tl.zeros([BLOCK], dtype=tl.float32)
        a11 = tl.zeros([BLOCK], dtype=tl.float32)
        a12 = tl.zeros([BLOCK], dtype=tl.float32)
        a20 = tl.zeros([BLOCK], dtype=tl.float32)
        a21 = tl.zeros([BLOCK], dtype=tl.float32)
        a22 = tl.zeros([BLOCK], dtype=tl.float32)
        a30 = tl.zeros([BLOCK], dtype=tl.float32)
        a31 = tl.zeros([BLOCK], dtype=tl.float32)
        a32 = tl.zeros([BLOCK], dtype=tl.float32)
        for K2 in tl.static_range(NK // 2):
            # lo = K2 ascending (the matmul's pair order), hi = its opposite NK - 1 - K2
            vh = _nbk(T, z, y, x, Z, Y, X, tself, s_end, s_start, m, NK - 1 - K2, ND)
            vh = tl.where(((bits >> (NK - 1 - K2)) & 1) != 0, vh, 0.0)
            vl = _nbk(T, z, y, x, Z, Y, X, tself, s_end, s_start, m, K2, ND)
            vl = tl.where(((bits >> K2) & 1) != 0, vl, 0.0)
            d2 = 2.0 * (vh - vl)          # exact: |u| = 2 for every nonzero component
            a10, a11, a12 = _gacc(a10, a11, a12, d2, NK - 1 - K2, ND, 1)
            a20, a21, a22 = _gacc(a20, a21, a22, d2, NK - 1 - K2, ND, 2)
            a30, a31, a32 = _gacc(a30, a31, a32, d2, NK - 1 - K2, ND, 3)
        if ND == 3:
            mu0 = (libdevice.div_rn(a10, q1) * w1 + libdevice.div_rn(a20, q2) * w2
                   + libdevice.div_rn(a30, q3) * w3) * (1.0 / 3.0)
            mu1 = (libdevice.div_rn(a11, q1) * w1 + libdevice.div_rn(a21, q2) * w2
                   + libdevice.div_rn(a31, q3) * w3) * (1.0 / 3.0)
            mu2 = (libdevice.div_rn(a12, q1) * w1 + libdevice.div_rn(a22, q2) * w2
                   + libdevice.div_rn(a32, q3) * w3) * (1.0 / 3.0)
            tl.store(MU + 2 * N + i, mu2, mask=m)
        else:
            mu0 = (libdevice.div_rn(a10, q1) * w1 + libdevice.div_rn(a20, q2) * w2) * 0.5
            mu1 = (libdevice.div_rn(a11, q1) * w1 + libdevice.div_rn(a21, q2) * w2) * 0.5
        tl.store(MU + i, mu0, mask=m)
        tl.store(MU + N + i, mu1, mask=m)

    @triton.jit
    def grad_out(MU, B, OUT, Z, Y, X, L, ND: tl.constexpr, BLOCK: tl.constexpr):
        # _gradient_grid's coherence weighting: average of the neighbors' mu (center included, every step's
        # mu seam-clamped but not affinity-masked) weighted by |mu_neighbor . mu| on connected steps
        NK: tl.constexpr = 9 + 18 * (ND - 2)
        N = Z * Y * X
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        z, y, x, s_end, s_start = _coords(i, Z, Y, X, L, ND)
        bits = tl.load(B + i, mask=m, other=0)
        m0 = tl.load(MU + i, mask=m, other=0.0)
        m1 = tl.load(MU + N + i, mask=m, other=0.0)
        m2 = tl.zeros([BLOCK], dtype=tl.float32)
        if ND == 3:
            m2 = tl.load(MU + 2 * N + i, mask=m, other=0.0)
        wsum = tl.zeros([BLOCK], dtype=tl.float32)
        n0 = tl.zeros([BLOCK], dtype=tl.float32)
        n1 = tl.zeros([BLOCK], dtype=tl.float32)
        n2 = tl.zeros([BLOCK], dtype=tl.float32)
        for K in tl.static_range(NK):
            r0 = _nbk(MU, z, y, x, Z, Y, X, m0, s_end, s_start, m, K, ND)
            r1 = _nbk(MU + N, z, y, x, Z, Y, X, m1, s_end, s_start, m, K, ND)
            if ND == 3:
                r2 = _nbk(MU + 2 * N, z, y, x, Z, Y, X, m2, s_end, s_start, m, K, ND)
                dot = r0 * m0 + r1 * m1 + r2 * m2
            else:
                r2 = m2
                dot = r0 * m0 + r1 * m1
            w = tl.where(((bits >> K) & 1) != 0, tl.abs(dot), 0.0)
            wsum += w
            n0 += r0 * w
            n1 += r1 * w
            if ND == 3:
                n2 += r2 * w
        nz = wsum != 0
        safe = tl.where(nz, wsum, 1.0)
        tl.store(OUT + i, tl.where(nz, libdevice.div_rn(n0, safe), 0.0), mask=m)
        tl.store(OUT + N + i, tl.where(nz, libdevice.div_rn(n1, safe), 0.0), mask=m)
        if ND == 3:
            tl.store(OUT + 2 * N + i, tl.where(nz, libdevice.div_rn(n2, safe), 0.0), mask=m)

    return step2d, step3d, smooth, grad_mu, grad_out


def _kernels_for(t):
    return metal_kernels.kernels(__file__, 'step2d', 'step3d', 'smooth', 'grad_mu', 'grad_out') if t.device.type == 'mps' else _kernels()


def reads_affinity(affinity: torch.Tensor) -> bool:
    """Whether first_step() and gradient() can read this affinity directly: bool, offsets within int32."""
    return affinity.dtype == torch.bool and affinity.numel() < 2 ** 31


def _zyx(T):
    return (1,) + tuple(T.shape) if T.dim() == 2 else tuple(T.shape)


def _launch_step(T, bits, aff, out, L, from_aff, mask_fg, block):
    # Callers enter torch.cuda.device(T.device): Triton launches on the current device and its stream.
    nd = T.dim()
    consts = [c for pair in _constants(nd) for c in pair]
    grid = (triton_cdiv(T.numel(), block),)
    step2d, step3d = _kernels_for(T)[:2]
    if nd == 2:
        step2d[grid](T, bits, aff, out, T.shape[0], T.shape[1], L, *consts, BLOCK=block, FROM_AFF=from_aff,
                     MASK_FG=mask_fg)
    else:
        step3d[grid](T, bits, aff, out, T.shape[0], T.shape[1], T.shape[2], L, *consts, BLOCK=block,
                     FROM_AFF=from_aff, MASK_FG=mask_fg)


def step(T: torch.Tensor, bits: torch.Tensor, seam_ends=(), seam_starts=(), out=None, block=256):
    """One eikonal iteration: the new field from T and the packed affinity (pack_affinity)."""
    L = _seam_period(T.shape[0], seam_ends, seam_starts)
    T = T.contiguous()          # the kernel indexes flat memory
    bits = bits.contiguous()
    out = torch.empty_like(T) if out is None else out
    assert out.is_contiguous() and out.shape == T.shape
    with metal_kernels.on_device(T):
        _launch_step(T, bits, bits, out, L, False, True, block)
    return out


def first_step(T: torch.Tensor, affinity: torch.Tensor, seam_ends=(), seam_starts=(), block=256):
    """The t = 0 step of fields._iterate_grid, from the bool affinity.

    One eikonal update (not masked by the
    foreground), then the mean over connected neighbors times the foreground. Returns (T, packed affinity);
    the packed affinity is pack_affinity(affinity), for step()."""
    L = _seam_period(T.shape[0], seam_ends, seam_starts)
    T = T.contiguous()
    aff = affinity.contiguous().view(torch.uint8)
    bits = torch.empty(T.shape, dtype=torch.int32, device=T.device)
    tnew = torch.empty_like(T)
    out = torch.empty_like(T)
    smooth = _kernels_for(T)[2]
    with metal_kernels.on_device(T):
        _launch_step(T, bits, aff, tnew, L, True, False, block)
        smooth[(triton_cdiv(T.numel(), block),)](tnew, bits, out, *_zyx(T), L, ND=T.dim(), BLOCK=block)
    return out, bits


@functools.cache
def _grad_constants(nd):
    """Per neighbor type: ((2 f)^2, 1 / (npair / nd)) as float32, as _gradient_grid computes them (a 0-dim
    float32 CUDA tensor divides; a Python float divisor becomes a multiply by its float32 reciprocal)."""
    out = []
    for k in range(1, 4):
        if k > nd:
            out += [1.0, 1.0]
            continue
        npair = sum(1 for s in itertools.product((-1, 0, 1), repeat=nd) if sum(map(abs, s)) == k) // 2
        f = np.float32(math.sqrt(k))
        q = (np.float32(2.0) * f) * (np.float32(2.0) * f)
        w = np.float32(1.0) / np.float32(npair / nd)
        out += [float(q), float(w)]
    return tuple(out)


def gradient(T: torch.Tensor, affinity: torch.Tensor, seam_ends=(), seam_starts=(), block=256):
    """fields._gradient_grid on the standard kernel_setup steps: ``(nd, *spatial)`` flow from the distance field."""
    nd = T.dim()
    L = _seam_period(T.shape[0], seam_ends, seam_starts)
    T = T.contiguous()
    aff = affinity.contiguous().view(torch.uint8)
    bits = torch.empty(T.shape, dtype=torch.int32, device=T.device)
    mu = torch.empty((nd,) + tuple(T.shape), dtype=T.dtype, device=T.device)
    out = torch.empty_like(mu)
    grid = (triton_cdiv(T.numel(), block),)
    _, _, _, grad_mu, grad_out = _kernels_for(T)
    # No fused multiply-adds here: the torch code rounds every product before summing.
    with metal_kernels.on_device(T):
        grad_mu[grid](T, aff, bits, mu, *_zyx(T), L, *_grad_constants(nd), ND=nd, BLOCK=block,
                      enable_fp_fusion=False)
        grad_out[grid](mu, bits, out, *_zyx(T), L, ND=nd, BLOCK=block, enable_fp_fusion=False)
    return out


def triton_cdiv(a, b):
    return (a + b - 1) // b
