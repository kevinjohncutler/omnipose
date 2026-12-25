"""The affinity graph of a label volume and its boundary as single Triton kernels.

They replace affinity.compute_affinity_gpu and affinity.affinity_to_boundary_gpu on NVIDIA GPUs and, translated
to Metal by metal_kernels.py, on Apple GPUs.

The torch versions materialize every shifted copy of the labels: a float32 replicate-padded copy, a stack of
all 3^D shifted copies, an int64 copy of that stack, a seam mask of the same size, and then the comparison.
On a 3D batch of four 64^3 crops that is about 1.5 ms of GPU time for a 28 MB boolean result. These kernels
read each voxel's neighbors directly and write only the result.

The result is bit-identical to the torch functions, including their quirks:

- Boundaries: each neighbor coordinate is clamped on its own (replicate padding).
- The torch code reads neighbors through a float32 copy of the labels, so a neighbor label above 2^24 is
  rounded to the nearest float32 before it is compared with the (exact) center label. The kernel does the
  same round trip. A step that crosses a seam reads the exact center label, as the torch seam fix does.
- Seams (rows along the first spatial axis): a step with a positive first component reads the voxel itself
  on a ``seam_ends`` row, a step with a negative first component on a ``seam_starts`` row. Regular seams
  (every L rows, as concatenate_labels makes them) are computed from the row index, with no host data, so
  the kernel can be captured in a CUDA graph; other seam lists use a small per-row flag table.
- Links: the (max_label + 1)^2 link matrix is built exactly as the torch code builds it, and looked up per
  voxel and step. Only used when labels are in [0, 2^24) (otherwise the caller falls back to torch).
"""
from __future__ import annotations

import functools
import itertools

import numpy as np
import torch
from ocdkit.utils.gpu import triton_ready

from . import metal_kernels

_LABEL_DTYPES = (torch.int32, torch.int64)


@functools.cache
def available() -> bool:
    """Whether Triton 3.0 or later is installed and can start.

    These kernels are written and tested for that version (the same check as eikonal_triton.available). torch 2.2 and 2.3 ship Triton 2.x and get the torch path."""
    try:
        import triton
        import triton.language  # noqa: F401
        from triton.language.extra import libdevice  # noqa: F401
        return int(triton.__version__.split(".")[0]) >= 3 and triton_ready()
    except Exception:
        return False


@functools.cache
def _standard_steps(nd):
    return np.array(list(itertools.product((-1, 0, 1), repeat=nd)))


def device_ok(t: torch.Tensor) -> bool:
    if t.device.type == 'mps':
        return metal_kernels.available()
    return (t.is_cuda and available() and torch.version.hip is None
            and torch.cuda.get_device_capability(t.device) >= (7, 0))


def affinity_supported(clabels: torch.Tensor, steps) -> bool:
    """Whether compute_affinity() applies.

    It needs CUDA or MPS int32/int64 labels, 2 or 3 spatial dims, and the standard
    3^D step table of utils.kernel_setup (itertools.product order)."""
    nd = clabels.dim()
    if nd not in (2, 3) or clabels.dtype not in _LABEL_DTYPES or not device_ok(clabels):
        return False
    st = np.asarray(steps)
    return st.shape == (3 ** nd, nd) and np.array_equal(st, _standard_steps(nd))


def seam_spec(n0, seam_ends, seam_starts):
    """How the seams between concatenated images are laid out.

    ``('none', None)`` | ``('regular', L)`` | ``('flags', int8 numpy array of length n0)`` | ``(None, None)`` if a seam
    index is out of range (the torch code raises; the caller falls back to it)."""
    seam_ends, seam_starts = [int(s) for s in seam_ends], [int(s) for s in seam_starts]
    if not seam_ends and not seam_starts:
        return 'none', None
    L = seam_starts[0] if seam_starts else seam_ends[0] + 1
    if (L > 0 and n0 % L == 0 and seam_ends == [i * L - 1 for i in range(1, n0 // L)]
            and seam_starts == [i * L for i in range(1, n0 // L)]):
        return 'regular', L
    if any(not (-n0 <= s < n0) for s in seam_ends + seam_starts):
        return None, None
    flags = np.zeros(n0, np.int8)
    for s in seam_ends:
        flags[s] |= 1          # numpy indexes negative rows like torch does
    for s in seam_starts:
        flags[s] |= 2
    return 'flags', flags


@functools.cache
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def affinity_kernel(CL, FLAGS, LM, OUT, BD, S0, S1, S2, L, M1, N,
                        ND: tl.constexpr, SEAM: tl.constexpr, HAS_LINKS: tl.constexpr,
                        WANT_BD: tl.constexpr, BLOCK: tl.constexpr):
        # Spatial axes (a0, a1, a2) of sizes (S0, S1, S2); a 2D volume is passed as (Y, 1, X).
        # SEAM: 0 none, 1 regular period L, 2 per-row flags (bit 0 seam end, bit 1 seam start).
        pid = tl.program_id(0)
        i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        a2 = i % S2
        t = i // S2
        a1 = t % S1
        a0 = t // S1
        c = tl.load(CL + i, mask=m, other=0).to(tl.int64)
        fg = c > 0
        if SEAM == 1:
            r = a0 % L
            s_end = (r == L - 1) & (a0 < S0 - 1)
            s_start = (r == 0) & (a0 > 0)
        elif SEAM == 2:
            fl = tl.load(FLAGS + a0, mask=m, other=0).to(tl.int32)
            s_end = (fl & 1) != 0
            s_start = (fl & 2) != 0
        cnt = tl.zeros([BLOCK], dtype=tl.int32)
        NS: tl.constexpr = 3 ** ND
        CENTER: tl.constexpr = NS // 2
        P0: tl.constexpr = 3 ** (ND - 1)
        for k in tl.static_range(NS):
            if k == CENTER:
                tl.store(OUT + k * N + i, tl.zeros([BLOCK], dtype=tl.uint8), mask=m)
            else:
                D0 = k // P0 - 1
                D1 = ((k // 3) % 3 - 1) * (ND - 2)
                D2 = k % 3 - 1
                b0 = a0
                b1 = a1
                b2 = a2
                if D0 != 0:
                    b0 = tl.minimum(tl.maximum(a0 + D0, 0), S0 - 1)
                if D1 != 0:
                    b1 = tl.minimum(tl.maximum(a1 + D1, 0), S1 - 1)
                if D2 != 0:
                    b2 = tl.minimum(tl.maximum(a2 + D2, 0), S2 - 1)
                nb = tl.load(CL + (b0 * S1 + b1) * S2 + b2, mask=m, other=0)
                nb = nb.to(tl.float32).to(tl.int64)       # the torch code reads labels through float32
                if SEAM != 0:
                    if D0 > 0:
                        nb = tl.where(s_end, c, nb)
                    if D0 < 0:
                        nb = tl.where(s_start, c, nb)
                a = (nb == c) & fg
                if HAS_LINKS:
                    lk = tl.load(LM + c * M1 + nb, mask=m, other=0)
                    a = a | ((lk != 0) & fg)
                tl.store(OUT + k * N + i, a.to(tl.uint8), mask=m)
                if WANT_BD:
                    cnt += a.to(tl.int32)
        if WANT_BD:
            bd = (cnt < NS - 1) & (cnt > 0) & fg
            tl.store(BD + i, bd.to(tl.uint8), mask=m)

    @triton.jit
    def boundary_kernel(AFF, FG, OUT, N, NS: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        cnt = tl.zeros([BLOCK], dtype=tl.int32)
        for k in tl.static_range(NS):
            cnt += (tl.load(AFF + k * N + i, mask=m, other=0) != 0).to(tl.int32)
        fg = tl.load(FG + i, mask=m, other=0) != 0
        bd = (cnt < NS - 1) & (cnt > 0) & fg
        tl.store(OUT + i, bd.to(tl.uint8), mask=m)

    return affinity_kernel, boundary_kernel


def _kernels_for(t):
    return metal_kernels.kernels(__file__, 'affinity_kernel', 'boundary_kernel') if t.device.type == 'mps' else _kernels()


def compute_affinity(clabels: torch.Tensor, seam, link_matrix=None, want_boundary=False, block=512):
    """``(3^D, *spatial)`` bool affinity of ``clabels`` (and its ``(*spatial)`` boundary if want_boundary).
    ``seam`` is seam_spec()'s result; ``link_matrix`` a (M+1, M+1) bool tensor or None."""
    kind, val = seam
    cl = clabels.contiguous()
    shape = tuple(cl.shape)
    nd = cl.dim()
    S0, S1, S2 = (shape[0], 1, shape[1]) if nd == 2 else shape
    N = cl.numel()
    dev = cl.device
    out = torch.empty((3 ** nd,) + shape, dtype=torch.bool, device=dev)
    bd = torch.empty(shape, dtype=torch.bool, device=dev) if want_boundary else out
    seam_code, L, flags = 0, 1, cl
    if kind == 'regular':
        seam_code, L = 1, int(val)
    elif kind == 'flags':
        seam_code, flags = 2, torch.as_tensor(val, device=dev)
    if link_matrix is not None:
        lm, M1 = link_matrix.contiguous().view(torch.uint8), int(link_matrix.shape[0])
    else:
        lm, M1 = cl, 1
    if N:
        affinity_kernel, _ = _kernels_for(cl)
        # Triton launches on the current device and its stream, so make it the labels' device
        with metal_kernels.on_device(cl):
            affinity_kernel[(triton_cdiv(N, block),)](
                cl, flags, lm, out.view(torch.uint8), bd.view(torch.uint8), S0, S1, S2, L, M1, N,
                ND=nd, SEAM=seam_code, HAS_LINKS=link_matrix is not None, WANT_BD=bool(want_boundary),
                BLOCK=block, num_warps=4)
    return (out, bd) if want_boundary else out


def boundary_supported(affinity: torch.Tensor, foreground: torch.Tensor) -> bool:
    return (affinity.dtype == torch.bool and foreground.dtype == torch.bool and affinity.dim() >= 2
            and 2 <= affinity.shape[0] <= 125 and tuple(foreground.shape) == tuple(affinity.shape[1:])
            and foreground.device == affinity.device and device_ok(affinity))


def affinity_to_boundary(affinity: torch.Tensor, foreground: torch.Tensor, block=1024):
    aff = affinity.contiguous()
    fg = foreground.contiguous()
    out = torch.empty(fg.shape, dtype=torch.bool, device=fg.device)
    N = fg.numel()
    if N:
        _, boundary_kernel = _kernels_for(aff)
        with metal_kernels.on_device(fg):
            boundary_kernel[(triton_cdiv(N, block),)](aff.view(torch.uint8), fg.view(torch.uint8),
                                                      out.view(torch.uint8), N, NS=int(aff.shape[0]),
                                                      BLOCK=block, num_warps=4)
    return out


def triton_cdiv(a, b):
    return (a + b - 1) // b
