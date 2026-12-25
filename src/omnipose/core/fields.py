"""Operations on flow and distance fields: divergence, normalization, and the grid eikonal solver."""
from __future__ import annotations
from .imports import *

import functools
import os
from typing import List
import torch.nn.functional as F
from scipy.special import expit
from ocdkit.utils.gpu import triton_ready


@functools.cache
def _inductor_compiles_for(device: torch.device) -> bool:
    """Whether torch.compile's default backend (Inductor) can generate code for device.

    Inductor compiles CUDA and ROCm kernels with Triton, so it needs the triton
    package (Linux wheels of PyTorch bring it, Windows wheels do not) and, on
    NVIDIA, compute capability 7.0 or newer (Pascal cards such as the GTX 1070 are
    6.x). Without either, the first call of a compiled function raises
    GPUTooOldForTriton or TritonMissing. Triton also has to start, which needs a
    C compiler and the Python headers. MPS and CPU tensors stay eager.
    """
    if device.type != "cuda":
        return False
    if torch.version.hip is None and torch.cuda.get_device_capability(device) < (7, 0):
        return False
    return triton_ready()


def _maybe_compile(fn):
    """torch.compile fn for the devices Inductor supports, eager everywhere else.

    The choice is made per call from the first argument's device. Compilation is
    lazy, so deciding when fn is defined (for example from
    torch.cuda.is_available()) cannot tell whether it will succeed.
    """
    try:
        compiled = torch.compile(fn)
    except Exception:  # a PyTorch build or Python version without Dynamo
        return fn

    @functools.wraps(fn)
    def run(x, *args, **kwargs):
        # Inside another compiled function, let that trace inline fn.
        if not torch.compiler.is_compiling() and _inductor_compiles_for(x.device):
            return compiled(x, *args, **kwargs)
        return fn(x, *args, **kwargs)

    return run



def roll_and_clamp(x: torch.Tensor,
                   step: Sequence[int],
                   dim_offset: int = 0,
                   seam_ends: Sequence[int] = (),
                   seam_starts: Sequence[int] = ()) -> torch.Tensor:
    """Roll x by -step in each spatial dimension, clamping at boundaries.

    At true grid boundaries the circular-roll wraparound is replaced by the
    original boundary value (Neumann no-flux condition).

    ``seam_ends`` / ``seam_starts`` extend this clamping to the internal
    stitching seams produced by ``concatenate_labels``.  The CPU
    ``get_neighbors`` implementation clips neighbors that cross a seam back
    to the seam pixel itself (``is_edge = True``); these arguments replicate
    that behavior on the GPU.

    Parameters
    ----------
    x : torch.Tensor
        tensor to roll. Spatial dims start at ``dim_offset``.
    step : tuple of int
        per-spatial-dimension shift amounts.
    dim_offset : int, default 0
        leading non-spatial dims (0 for scalar, 1 for vector).
    seam_ends : sequence of int, default ()
        rows in spatial-dim 0 that are the *last* row of a tile
        (clamp when step[0] > 0, i.e. stepping across the seam).
    seam_starts : sequence of int, default ()
        rows in spatial-dim 0 that are the *first* row of the
        next tile (clamp when step[0] < 0).

    Returns
    -------
    rolled : torch.Tensor
        tensor with the shape of ``x``
    """
    out = x
    for d, s in enumerate(step):
        if s != 0:
            real_d = d + dim_offset
            prev = out
            out = torch.roll(prev, -s, real_d)

            # True boundary clamp (prevents wrap-around at grid edges).
            idx = [slice(None)] * out.ndim
            idx[real_d] = -1 if s > 0 else 0
            out[tuple(idx)] = prev[tuple(idx)]

            # Seam clamp: treat stitching-seam rows the same as true
            # boundaries so the Eikonal field does not propagate across them.
            # Only needed for spatial dim 0 (the concatenation axis).
            if d == 0:
                seam_rows = seam_ends if s > 0 else seam_starts
                # Scalar loop avoids list/fancy indexing (can fail on some backends).
                # out and prev are different tensors (prev=before roll, out=after),
                # so there is no aliasing here.
                for sr in seam_rows:
                    sr_idx = [slice(None)] * out.ndim
                    sr_idx[real_d] = sr
                    out[tuple(sr_idx)] = prev[tuple(sr_idx)]
    return out


def _pad_and_stack_neighbors(x: torch.Tensor,
                              steps: Sequence[Sequence[int]]) -> torch.Tensor:
    """Vectorized neighbor extraction via F.pad + slice stack (no Python loop per step).

    Replaces the ``roll_and_clamp`` Python loop in ``_iterate_grid`` /
    ``_gradient_grid`` / ``compute_affinity_gpu``.  Runs one GPU pad kernel
    + one stack instead of ``nsteps`` roll+clamp calls.

    Seam handling is NOT done here — callers use ``_make_seam_mask`` +
    ``torch.where`` to apply the correction after stacking.  This avoids
    in-place writes to ``x_pad`` (which can cause aliasing issues).

    Args:
        x:     (*spatial) or (C, *spatial) tensor.
               Spatial dims are the LAST ``len(steps[0])`` dims.
        steps: iterable of int sequences, length = n_spatial_dims.

    Returns:
        (nsteps, *x.shape) tensor — x shifted by each step.
    """
    ndim_spatial = len(steps[0])
    x_shape = x.shape                          # (*spatial) or (C, *spatial)
    spatial = x_shape[-ndim_spatial:]          # spatial dims only
    non_sp = x.ndim - ndim_spatial            # leading non-spatial dims (0 scalar, 1 vector)

    # Pad spatial dims with replicate BC (+1 on every side).
    # F.pad pads from the *last* dim inward.
    pad_widths = (1, 1) * ndim_spatial
    x_pad = F.pad(x.unsqueeze(0), pad_widths, mode='replicate').squeeze(0)

    slices_list = []
    for step in steps:
        idx = ([slice(None)] * non_sp
               + [slice(1 + s, sh + 1 + s) for s, sh in zip(step, spatial)])
        slices_list.append(x_pad[tuple(idx)])

    return torch.stack(slices_list)   # (nsteps, *x_shape)


def _make_seam_mask(nsteps: int,
                    spatial,
                    steps_list: List[Sequence[int]],
                    seam_ends: Sequence[int],
                    seam_starts: Sequence[int],
                    device) -> torch.Tensor:
    """Build a (nsteps, *spatial) bool mask for seam-row correction.

    Returns True at position (k, row, ...) when step k crosses a concatenation
    seam at that row, so the caller can replace the pad+stack value with the
    self-value via ``torch.where``.

    Uses only scalar indexing (no list / fancy indexing that
    would trigger Metal Internal Errors).

    Args:
        nsteps:      number of neighbor steps.
        spatial:     spatial shape tuple, e.g. (H, W).
        steps_list:  list of step tuples, length nsteps.
        seam_ends:   row indices that are the *last* row of a tile.
                     Downward steps (step[0]>0) at these rows need clamping.
        seam_starts: row indices that are the *first* row of the next tile.
                     Upward steps (step[0]<0) at these rows need clamping.
        device:      torch device.

    Returns:
        mask: (nsteps, *spatial) bool tensor.
    """
    mask = torch.zeros((nsteps,) + tuple(spatial), dtype=torch.bool, device=device)
    for k, step in enumerate(steps_list):
        s0 = step[0]
        if s0 > 0:          # downward step: last row of each tile crosses seam
            for se in seam_ends:
                mask[k, se] = True
        elif s0 < 0:        # upward step: first row of next tile crosses seam
            for ss in seam_starts:
                mask[k, ss] = True
    return mask


# @torch.no_grad()
def update_torch(a, f, fsq):
    # Turns out we can just avoid a ton of individual if/else by evaluating the update function
    # for every upper limit on the sorted pairs. I do this by pieces using cumsum. The radicand
    # being nonegative sets the upper limit on the sorted pairs, so we simply select the largest
    # upper limit that works. I also put a couple of the indexing tensors outside of the loop.
    """Update function for solving the Eikonal equation."""
    d = a.shape[0]  # d acutally needed to be the number of elements being compared, not dimension
    if d == 2:
        # Special-case: for exactly 2 inputs, torch.sort is ~70x slower than min/max.
        # For sorted [a0, a1]: mask (a - a[-1]) < f is always True (a[0]<=a[1], f>0),
        # so am=a, sum_a=a0+a1, sum_a2=a0^2+a1^2 — identical to the general path.
        a0 = torch.minimum(a[0], a[1])
        a1 = torch.maximum(a[0], a[1])
        sum_a = a0 + a1
        sum_a2 = a0 * a0 + a1 * a1
        return 0.5 * (sum_a + torch.sqrt(torch.clamp(sum_a * sum_a - 2 * (sum_a2 - fsq), min=0)))
    a, _ = torch.sort(a, dim=0)  # sorting was the source of the small artifact bug
    am = a * ((a - a[-1]) < f)
    sum_a = am.sum(dim=0)
    sum_a2 = (am ** 2).sum(dim=0)
    return (1 / d) * (sum_a + torch.sqrt(torch.clamp((sum_a ** 2) - d * (sum_a2 - fsq), min=0)))


def _iterate(T: torch.Tensor,
             neigh_inds: torch.Tensor,
             central_inds: torch.Tensor,
             centroid_inds: torch.Tensor,
             idx: torch.Tensor,
             d: torch.Tensor,
             inds: List[torch.Tensor],
             fact: torch.Tensor,
             isneigh: torch.Tensor,
             n_iter: int,
             omni: bool,
             verbose: bool):
    """Update function for iterating the Eikonal/diffusion equation.

    Early-exit on convergence: check err every CHECK_EVERY iterations via
    .item() to avoid per-iteration CPU-GPU syncs while still exiting early.
    """

    eps = 1e-3
    CHECK_EVERY = 10  # .item() forces a GPU sync
    r = central_inds

    if verbose:
        print('n_iter is', n_iter)

    if omni:
        T0 = T.clone()

        for t in range(n_iter):
            Tneigh = T[neigh_inds]
            Tneigh *= isneigh
            T = eikonal_update_torch(Tneigh, r, d, inds, fact)

            if t < 1:   # one-time initial smoothing on first iteration
                Tneigh = T[neigh_inds]
                Tneigh *= isneigh
                T = Tneigh.mean(dim=0)

            # Compare against the state CHECK_EVERY iterations ago, as _iterate_grid does.
            # Comparing consecutive iterations stopped the 3D solve before convergence.
            if (t % CHECK_EVERY) == (CHECK_EVERY - 1):
                err = (T - T0).square().mean()
                if err.item() < eps:
                    break
                T0.copy_(T)

    else:
        for t in range(n_iter):
            T[centroid_inds] += 1
            Tneigh = T[neigh_inds]
            Tneigh *= isneigh
            T = Tneigh.mean(dim=0)
        T = torch.log(1. + T)

    if verbose:
        print(f'_iterate ran {t + 1} iterations')

    return T


@_maybe_compile
def _eikonal_step(T: torch.Tensor,
                  affinity: torch.Tensor,
                  seam_mask,          # Tensor or None — compile specialises per case
                  fg_float: torch.Tensor,
                  d: torch.Tensor,
                  inds: List[torch.Tensor],
                  fact: torch.Tensor,
                  steps_list) -> torch.Tensor:
    """One compiled Eikonal grid step (no seam / smoothing logic).

    Called in a tight Python loop from ``_iterate_grid``.  All Python control
    flow (seam_mask check, steps_list loop inside _pad_and_stack_neighbors) is
    resolved at compile time, so the runtime inner loop is pure GPU with no
    Python overhead.
    """
    Tneigh = _pad_and_stack_neighbors(T, steps_list)
    if seam_mask is not None:
        Tneigh = torch.where(seam_mask, T.unsqueeze(0), Tneigh)
    Tneigh.mul_(affinity)
    T_new = eikonal_update_torch(Tneigh, None, d, inds, fact)
    T_new.mul_(fg_float)
    return T_new


# Early stop of _iterate_grid's torch path (as in Omnipose before the Triton kernels): check every
# _GRID_CHECK_EVERY iterations, stop when the mean squared change since the last check is below _GRID_EPS.
_GRID_EPS = 1e-3
_GRID_CHECK_EVERY = 10


def _iterate_grid(T: torch.Tensor,
                  affinity: torch.Tensor,
                  steps_list: List[Sequence[int]],
                  idx_center: int,
                  d: torch.Tensor,
                  inds: List[torch.Tensor],
                  fact: torch.Tensor,
                  n_iter: int,
                  omni: bool,
                  alpha: float = 1.0,
                  seam_ends: Sequence[int] = (),
                  seam_starts: Sequence[int] = (),
                  verbose: bool = False) -> torch.Tensor:
    """Full-grid Eikonal iteration.

    The Eikonal update is a monotone contraction: T increases toward the
    distance field and stabilises at the fixed point.  The Triton path runs
    exactly n_iter iterations with no host syncs (CUDA-graph capturable); the
    torch path stops early once converged (see _GRID_EPS). The last-step error
    is printed once after the loop if verbose.

    Args:
        T:          (*spatial) float tensor, 1.0 inside masks, 0.0 outside.
        affinity:   (nsteps, *spatial) bool tensor from compute_affinity_gpu.
        steps_list: Python list of step tuples, length nsteps.
        idx_center: index of the (0,…,0) step — no self-connections.
        d:          scalar tensor, spatial dimensionality.
        inds:       connectivity index lists from kernel_setup.
        fact:       distance factors from kernel_setup.
        n_iter:     number of iterations to run (at most, on the torch path).
        omni:       True → Eikonal, False → not implemented here.
        alpha:      unused (kept for API compat); damping removed since the
                    Eikonal update is inherently monotone.
    """
    if not omni:
        raise NotImplementedError("_iterate_grid only supports omni=True")

    # On NVIDIA GPUs the whole solve runs as Triton kernels (core/eikonal_triton.py), see the loop below.
    from . import eikonal_triton
    use_triton = (os.environ.get("OMNI_EIKONAL_TRITON", "1") != "0"
                  and eikonal_triton.supported(T, affinity, seam_ends, seam_starts))

    # ── t = 0: one Eikonal step then smooth with neighbor mean ─────────────
    # Done outside the main loop so the loop body has no Python conditionals
    # and torch.compile can fuse the entire iteration into a single kernel.
    # Triton: two kernels (the eikonal update, which also packs the affinity bits, then the neighbor mean)
    # in place of 3^D-fold stacks: 2.3 ms -> 0.04 ms of GPU time on a 64^3 x 4 batch (RTX 4090), 0.16 ->
    # 0.007 ms on 224^2 x 8. Same values to float32 rounding (about 1e-6 relative).
    fg_float = seam_mask = bits = None
    if use_triton and eikonal_triton.reads_affinity(affinity):
        T, bits = eikonal_triton.first_step(T, affinity, seam_ends, seam_starts)
    else:
        fg_float = affinity.any(0).float()   # (*spatial) float

        # Seam mask: precomputed once, resolved at compile time inside _eikonal_step.
        if seam_ends or seam_starts:
            seam_mask = _make_seam_mask(len(steps_list), T.shape, steps_list,
                                        seam_ends, seam_starts, T.device)

        Tneigh = _pad_and_stack_neighbors(T, steps_list)
        if seam_mask is not None:
            Tneigh = torch.where(seam_mask, T.unsqueeze(0), Tneigh)
        Tneigh.mul_(affinity)
        T_new = eikonal_update_torch(Tneigh, None, d, inds, fact)

        Tneigh2 = _pad_and_stack_neighbors(T_new, steps_list)
        if seam_mask is not None:
            Tneigh2 = torch.where(seam_mask, T_new.unsqueeze(0), Tneigh2)
        Tneigh2.mul_(affinity)
        T = Tneigh2.mean(dim=0).mul_(fg_float)

    # ── t = 1 … n_iter-1: fixed-point loop ──────────────────────────────────
    # Triton path (NVIDIA GPUs): each iteration is one kernel (core/eikonal_triton.py) that reads the
    # neighbors directly instead of materializing all 3^D shifted copies, 50x faster per iteration in 3D,
    # same arithmetic to float32 rounding (about 1e-6 relative). It always runs n_iter iterations: the
    # early stop below reads the error on the host, and a data-dependent iteration count cannot be
    # captured in a CUDA graph. In a graph the whole solve costs about 0.1 ms of GPU time. On real crops
    # the fixed 50 iterations move the distance field by up to about 7e-3 (2D) and 1.4e-2 (3D) relative
    # to the early stop, toward the converged field.
    # Torch path (MPS, CPU, Pascal, ROCm, OMNI_EIKONAL_TRITON=0): Omnipose's early stop, every
    # _GRID_CHECK_EVERY iterations, when the mean squared change since the last check is below _GRID_EPS,
    # so these devices cost what they did before. Skipped while a CUDA graph is being captured.
    T_prev = T
    t = 0
    if use_triton:
        if bits is None:
            bits = eikonal_triton.pack_affinity(affinity)
        for t in range(1, n_iter):
            T_prev = T
            T = eikonal_triton.step(T, bits, seam_ends, seam_starts)
    else:
        early_stop = not (T.is_cuda and torch.cuda.is_current_stream_capturing())
        T0 = T.clone() if early_stop else None
        for t in range(1, n_iter):
            T_prev = T
            T = _eikonal_step(T, affinity, seam_mask, fg_float, d, inds, fact, steps_list)
            if early_stop and t % _GRID_CHECK_EVERY == _GRID_CHECK_EVERY - 1:
                err = (T - T0).square().mean()
                if err.item() < _GRID_EPS:
                    break
                T0.copy_(T)

    if verbose:
        final_err = (T - T_prev).square().mean().item() if t > 0 else 0.0
        print(f'_iterate_grid: {t + 1} iters, last-step MSE={final_err:.2e}')
    return T


def _gradient_grid(T: torch.Tensor,
                   affinity: torch.Tensor,
                   steps: torch.Tensor,
                   fact: torch.Tensor,
                   inds: List[torch.Tensor],
                   seam_ends: Sequence[int] = (),
                   seam_starts: Sequence[int] = (),
                   steps_list=None) -> torch.Tensor:
    """Full-grid gradient of T using torch.roll, matching _gradient semantics.

    Args:
        T:          (*spatial) float tensor (solved distance field).
        affinity:   (nsteps, *spatial) bool tensor.
        steps:      (nsteps, ndim) int tensor.
        fact:       (nfact,) float tensor from kernel_setup.
        inds:       connectivity index lists from kernel_setup.
        steps_list: pre-converted list-of-tuples for steps (avoids GPU sync).

    Returns:
        mu: (ndim, *spatial) flow field tensor.
    """
    # On NVIDIA GPUs: two Triton kernels (finite differences, then the coherence weighting) that read the
    # neighbors directly instead of stacking 3^D shifted copies of T and of mu: 6.0 ms -> 0.07 ms of GPU time
    # on a 64^3 x 4 batch (RTX 4090), 0.41 -> 0.013 ms on 224^2 x 8. Same values to float32 rounding. They
    # compute in full float32, whereas the matmul below would run in TF32 under set_float32_matmul_precision('high'),
    # which moves some 2D flows by up to 1e-4 (networks/precision.py sets "highest"). They assume the
    # kernel_setup(ndim) steps, which flows.py passes.
    from . import eikonal_triton
    if (os.environ.get("OMNI_EIKONAL_TRITON", "1") != "0"
            and eikonal_triton.supported(T, affinity, seam_ends, seam_starts)
            and eikonal_triton.reads_affinity(affinity)):
        return eikonal_triton.gradient(T, affinity, seam_ends, seam_starts)

    spatial = T.shape
    ndim = len(spatial)
    if steps_list is None:
        steps_list = steps.tolist()  # GPU→CPU sync; pass steps_list to avoid
    n_axes = len(fact) - 1

    seam_mask = None
    if seam_ends or seam_starts:
        seam_mask = _make_seam_mask(len(steps_list), spatial, steps_list,
                                    seam_ends, seam_starts, T.device)

    # Vectorized neighbor gather for T: one F.pad + slice-stack.
    rolled_T = _pad_and_stack_neighbors(T, steps_list)
    if seam_mask is not None:
        rolled_T = torch.where(seam_mask, T.unsqueeze(0), rolled_T)
    rolled_T = rolled_T * affinity                   # (nsteps, *spatial)

    finite_differences = torch.zeros(
        (n_axes, ndim) + spatial, device=T.device, dtype=T.dtype
    )

    for ax, (ind, f) in enumerate(zip(inds[1:], fact[1:])):
        vals = rolled_T[ind]                         # (len(ind), *spatial)
        mid = len(ind) // 2
        r = torch.arange(mid, device=T.device)
        vecs = steps[ind].float()                    # (len(ind), ndim)
        uvecs = (vecs[-(r + 1)] - vecs[r]).T         # (ndim, mid)

        diff = vals[-(r + 1)] - vals[r]              # (mid, *spatial)
        flat_diff = diff.flatten(1)                  # (mid, prod_spatial)
        # Summing u (u . grad T) over the mid opposite pairs of one neighbor type gives
        # (mid / ndim) grad T (see eikonal_update_torch); the ratio is exactly 1 in 2D.
        result = torch.matmul(uvecs, flat_diff) / (2.0 * f) ** 2 / (mid / ndim)
        finite_differences[ax] = result.view(ndim, *spatial)

    mu = finite_differences.mean(dim=0)              # (ndim, *spatial)

    # Coherence weighting: favor neighbor flows aligned with local flow.
    rolled_mu = _pad_and_stack_neighbors(mu, steps_list)
    if seam_mask is not None:
        # seam_mask is (nsteps, *spatial); unsqueeze(1) broadcasts over ndim.
        rolled_mu = torch.where(seam_mask.unsqueeze(1), mu.unsqueeze(0), rolled_mu)
    # (nsteps, ndim, *spatial)

    weight = (rolled_mu * mu.unsqueeze(0)).sum(dim=1).abs()  # (nsteps, *spatial)
    weight = weight * affinity
    wsum = weight.sum(dim=0)                         # (*spatial)

    numerator = (rolled_mu * weight.unsqueeze(1)).sum(dim=0)  # (ndim, *spatial)
    return torch.where(
        wsum.unsqueeze(0) != 0,
        numerator / wsum.unsqueeze(0),
        torch.zeros_like(mu),
    )


def _gradient(T, d, steps, fact,
              inds: List[torch.Tensor],
              isneigh,
              neigh_inds: torch.Tensor,
              central_inds: torch.Tensor,
              s: List[int]):

    finite_differences = torch.zeros(s, device=T.device, dtype=T.dtype)
    cvals = T[central_inds]
    for ax, (ind, f) in enumerate(zip(inds[1:], fact[1:])):

        vals = T[neigh_inds[ind]]
        vals[~isneigh[ind]] = 0

        mid = len(ind) // 2
        r = torch.arange(mid)
        vecs = steps[ind].float()
        uvecs = (vecs[-(r + 1)] - vecs[r]).T

        diff = (vals[-(r + 1)] - vals[r])

        # (mid / ndim) normalizes the pair sum; see _gradient_grid. Exactly 1 in 2D.
        finite_differences[ax] = torch.matmul(uvecs, diff) / (2 * f) ** 2 / (mid / steps.shape[1])

    mu = torch.mean(finite_differences, dim=0)

    weight = torch.sum(mu[:, neigh_inds] * (mu[:, central_inds].unsqueeze(1)), dim=0).abs()
    weight[~isneigh] = 0
    wsum = weight.sum(dim=0)
    return torch.where(wsum != 0,
                       (mu[:, neigh_inds] * weight).sum(dim=1) / wsum,
                       torch.zeros_like(wsum))

@_maybe_compile
def eikonal_update_torch(Tneigh: torch.Tensor,
                             r: torch.Tensor,
                             d: torch.Tensor,
                             index_list: List[torch.Tensor],
                             factors: torch.Tensor):
    """Vectorized variant of eikonal update for better compile performance."""
    geometric = 1
    phi_total = torch.ones_like(Tneigh[0, :]) if geometric else torch.zeros_like(Tneigh[0, :])

    n = len(factors) - 1  # number of neighbor types = number of spatial dimensions

    for inds, f, fsq in zip(index_list[1:], factors[1:], factors[1:] ** 2):
        npair = len(inds) // 2
        left = inds[:npair]
        right = torch.flip(inds, dims=[0])[:npair]
        mins = torch.minimum(Tneigh[left], Tneigh[right])

        # For unit directions u over the npair opposite pairs of one neighbor type,
        # sum(u u^T) = (npair / n) I, so the squared directional differences of a field
        # with |grad T| = 1 sum to npair / n, not 1. The ratio is exactly 1 for both
        # types in 2D (2 pairs, 2 dimensions) but 2 and 4/3 for edges and corners in 3D.
        update = update_torch(mins, f, fsq * (npair / n))

        if geometric:
            phi_total *= update
        else:
            phi_total += update

    phi_total = torch.pow(phi_total, 1 / n) if geometric else phi_total / n
    return phi_total


    


# Omnipose requires (a) a special suppressed Euler step and (b) a special mask reconstruction algorithm.

# no reason to use njit here except for compatibility with jitted functions that call it
# this way, the same factor is used everywhere (CPU with/without interp, GPU)
# @njit()
def step_factor(t, dim=2):
    """Euler integration suppression factor: step t is divided by (1 + t) ** (1 / (dim - 1)).

    Where a pixel ends up depends only on its total travel S, the sum of these factors over the iterations. To keep
    two touching cells apart, every pixel must leave the boundary layer of its cell (its 3 ** dim neighborhood must
    end up inside the cell). That takes a depth of at most 1.5 * sqrt(dim), and depth grows at 1 / dim per unit of
    travel in a right-angled corner, where dim faces meet, so S = 1.5 * dim ** 1.5 is always enough there, whatever
    the cell size. 1 / t adds up to only log(niter): enough in 2D, not above. The exponent 1 / (dim - 1) is 1 / t in
    2D and reaches that S within about 20 to 40 iterations in 2 to 5 dimensions. It is a choice that meets the
    requirement, not a derived law. Much more travel splits constricted cells."""
    return (1 + t) ** (1 / max(dim - 1, 1))


def div_rescale(dP, mask, p=1):
    """Normalize the flow magnitude to rescaled 0-1 divergence.

    Parameters
    ----------
    dP : ND array, float
        flow field
    mask : ND array, int
        label matrix
    p : float, default 1
        exponent applied to the rescaled divergence; 0 only normalizes the flow

    Returns
    -------
    dP : ND array, float
        rescaled flow field
    """
    dP = dP.copy()
    dP *= mask
    dP = normalize_field(dP)
    if p > 0:
        div = normalize99(divergence(dP)) ** p
        dP *= div
    return dP


def div_rescale_torch(dP, mask):
    """``div_rescale(dP, mask)`` for torch tensors on any device: dP ``(D, *spatial)``, mask ``(*spatial)``."""
    dP = dP * mask
    mag = dP.square().sum(dim=0).sqrt()
    dP = dP / torch.where(mag > 0, mag, 1.0)
    div = divergence(dP[None])[0]
    # the percentiles of normalize99 (0.01 and 99.99, linear interpolation), from the few values at either end
    v = div.flatten()
    pos = 1e-4 * (v.numel() - 1)
    k = int(pos)
    frac = pos - k
    ends = [torch.topk(s * v, min(k + 2, v.numel())).values for s in (-1, 1)]
    lo, hi = (s * (e[k] + (e[min(k + 1, len(e) - 1)] - e[k]) * frac) for s, e in zip((-1, 1), ends))
    return dP * ((div - lo) / torch.where(hi > lo, hi - lo, torch.inf)).clamp_(0, 1)


divergence_torch = divergence  # backward-compat alias
