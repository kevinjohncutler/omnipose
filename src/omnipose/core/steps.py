"""Euler integration of pixels along the flow field."""
from .imports import *

from ocdkit.utils.gpu import supports_grid3d
from .fields import step_factor


def _resolve_grid_mode(want_mode: str, device, dim: int) -> str:
    """Fall back nearest -> bilinear when the device lacks 3D nearest support.

    grid_sample on flow values is sampling a continuous field, so bilinear
    is a benign fallback. Used for MPS in particular, where 3D nearest is
    only supported on torch nightly (>=2.12) as of May 2026.
    """
    if dim == 3 and want_mode == 'nearest' and not supports_grid3d(device, mode='nearest'):
        return 'bilinear'
    return want_mode


def _edge_speed(v, depth, min_depth):
    """Factor that raises speeds below 1 to 1 (pixel per step) where ``depth`` is under ``min_depth``.

    Pixels at the edge of a cell, where a network's flow is weak and noisy, would otherwise stay there and join
    neighboring cells. Only their direction is used until they are deep enough. v: (B, D, ...) in pixels per step;
    depth: (B, 1, ...), the predicted distance to the edge at the current positions."""
    boost = (v * v).sum(dim=1, keepdim=True).clamp_(min=1e-12).rsqrt_().clamp_(min=1)
    return torch.where(depth < min_depth, boost, torch.ones_like(boost))


def _depth_steps(min_depth, dim, niter):
    """Number of steps (at most niter) after which the depth no longer has to be checked, which keeps min_depth cheap.

    At full speed, depth grows by at least 1 / dim per unit of travel, even in a right-angled corner where dim faces
    meet, so a travel of dim * min_depth is enough."""
    travel, t = 0., 0
    while travel < dim * min_depth and t < niter:
        travel += 1 / step_factor(t, dim)
        t += 1
    return t


def _sample_flow_grid(dP_t, positions, sizes, dim):
    """Sample flow at scattered positions using grid_sample (bilinear).

    Normalizes positions to [-1, 1] on-the-fly for each grid_sample call,
    rather than normalizing all coordinates upfront like steps_batch.
    """
    norm = 2.0 * positions / (sizes.unsqueeze(1) - 1) - 1.0  # (D, N)
    norm = norm.clamp(-1.0, 1.0)  # clamp so zeros padding is equivalent to border (MPS doesn't support border)
    if dim == 2:
        grid = torch.stack([norm[1], norm[0]], dim=-1)  # (N, 2)
        grid = grid.unsqueeze(0).unsqueeze(0)  # (1, 1, N, 2)
        sampled = torch.nn.functional.grid_sample(dP_t, grid, mode='bilinear',
                                                  align_corners=True, padding_mode='zeros')
        return sampled[0, :, 0, :]  # (D, N)
    elif dim == 3:
        grid = torch.stack([norm[2], norm[1], norm[0]], dim=-1)  # (N, 3)
        grid = grid.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1, 1, 1, N, 3)
        sampled = torch.nn.functional.grid_sample(dP_t, grid, mode='bilinear',
                                                  align_corners=True, padding_mode='zeros')
        return sampled[0, :, 0, 0, :]  # (D, N)
    else:
        raise ValueError(f"Unsupported dim={dim}")


def _follow_flows_sparse(flow, mask, niter, device, suppress=False, interp=True, dist=None, min_depth=0):
    """Foreground-only Euler integration. Torch in, torch out.

    Pre-normalizes the flow field to normalized-coordinate units once before the
    loop — inside the loop it's just grid_sample + clamp per step, no per-step
    rescaling.  Supports suppress=True (step-damped momentum, matching steps_batch).

    Parameters
    ----------
    flow: (D, *spatial) torch tensor, flow field (already scaled, e.g. /5 or div_rescale output)
    mask: (*spatial) torch tensor, binary foreground mask
    niter: int, number of Euler steps
    device: torch device
    suppress: bool, if True use damped momentum integration matching steps_batch
    interp: bool, if True prefer bilinear; suppress=True forces nearest to match steps_batch
    dist: (*spatial) torch tensor, predicted distance to the cell edge (needed for min_depth)
    min_depth: float, with suppress, pixels move at least one pixel per (undamped) step until dist reaches it
        (checked for the first _depth_steps steps)

    Returns
    -------
    p: (D, *spatial) torch tensor, final pixel positions
    inds: tuple of torch tensors, foreground pixel indices
    """
    dim = flow.shape[0]
    spatial = flow.shape[1:]

    if mask is None:
        mask = flow.abs().sum(dim=0) > 0

    inds = torch.nonzero(mask, as_tuple=True)
    if len(inds[0]) == 0:
        return torch.zeros((dim,) + spatial, dtype=torch.float32, device=device), inds

    # Pre-normalize flow to normalized-coordinate units (2/(size-1) per dim).
    # In normalized space: pt_new = pt_old + flow_norm_at(pt_old) — no rescaling inside loop.
    shape = [s - 1.0 for s in spatial]
    scale = torch.tensor([2.0 / s for s in shape], dtype=torch.float32, device=device)
    flow_norm = flow.unsqueeze(0) * scale.view(1, dim, *([1] * len(spatial)))  # (1, D, *spatial)

    # Initial positions in normalized space
    pt = torch.stack([2.0 * inds[d].float() / shape[d] - 1.0 for d in range(dim)])  # (D, N)

    # Match steps_batch: suppress forces nearest interpolation in 2D. In 3D keep bilinear: nearest
    # sampling leaves sparse, jagged convergence clouds that face-connected grouping (masks.get_masks)
    # splits (perfect 3D fields: JI 0.985 versus 1.000 at IoU 0.8 on dense volumes).
    mode = 'bilinear' if (interp and (not suppress or dim > 2)) else 'nearest'
    mode = _resolve_grid_mode(mode, device, dim)

    if dim == 2:
        def _grid(q): return torch.stack([q[1], q[0]], dim=-1).view(1, 1, -1, 2)
    else:
        def _grid(q): return torch.stack([q[2], q[1], q[0]], dim=-1).view(1, 1, 1, -1, 3)

    F_gs = torch.nn.functional.grid_sample

    deepen = suppress and dist is not None and min_depth > 0
    if deepen:
        # sample the distance together with the flow
        flow_norm = torch.cat((flow_norm, dist.to(flow_norm)[None, None]), dim=1)
        half = torch.tensor(shape, dtype=torch.float32, device=device).view(dim, 1) / 2     # normalized -> pixels
        flow_only, ndeep = flow_norm[:, :dim], _depth_steps(min_depth, dim, niter)

    if suppress:
        # Pre-sample at starting position (matches steps_batch's dPt0 initialization)
        dPt0 = F_gs(flow_norm, _grid(pt), mode=mode, align_corners=True,
                    padding_mode='zeros').view(flow_norm.shape[1], -1)[:dim].clone()

    for t in range(niter):
        if deepen and t == ndeep:
            deepen, flow_norm = False, flow_only
        dPt = F_gs(flow_norm, _grid(pt), mode=mode, align_corners=True,
                   padding_mode='zeros').view(flow_norm.shape[1], -1)

        if suppress:
            depth = dPt[dim:]
            dPt = (dPt[:dim] + dPt0) / 2.0
            dPt0.copy_(dPt)
            if deepen:
                dPt = dPt * _edge_speed((dPt * half)[None], depth[None], min_depth)[0]
            dPt = dPt / step_factor(t, dim)

        pt = torch.clamp(pt + dPt, -1.0, 1.0)

    # Denormalize back to pixel coordinates
    positions = torch.stack([(pt[d] + 1.0) * 0.5 * shape[d] for d in range(dim)])

    # Write back to full spatial array (background pixels keep their grid coords)
    coords_grid = [torch.arange(s, dtype=torch.float32, device=device) for s in spatial]
    mesh = torch.meshgrid(coords_grid, indexing='ij')
    p = torch.stack(mesh)  # (D, *spatial)
    for d in range(dim):
        p[d][inds] = positions[d]

    return p, inds


def follow_flows_batch(dP, niter, omni=True, suppress=False, interp=True, dist=None, min_depth=0, mask=None):
    """Batched dense Euler integration. GPU in, GPU out.

    Tracks every pixel in the image simultaneously across the batch, or only the pixels in mask.
    dP should already be scaled (e.g. divided by 5).

    Parameters
    ----------
    dP : torch.Tensor
        ``(B, D, *spatial)`` float tensor on device.
    niter : int
        integration steps.
    omni : bool, default True
        allow the Omnipose damping that ``suppress`` turns on.
    suppress : bool, default False
        average each step with the one before it and shrink the steps over time, so that pixels settle.
    interp : bool, default True
        interpolate the flow between pixels; ignored with suppress, which reads the nearest pixel.
    dist : torch.Tensor, optional
        ``(B, *spatial)`` predicted distance to the cell edge (needed for min_depth).
    min_depth : float, default 0
        see steps_batch.
    mask : torch.Tensor, optional
        ``(B, *spatial)`` bool; pixels outside it keep their own coordinates.

    Returns
    -------
    p : torch.Tensor
        ``(B, D, *spatial)`` float tensor on device, final pixel positions.
    """
    B, D, *spatial = dP.shape
    grid = torch.meshgrid([torch.arange(s, device=dP.device, dtype=torch.float32) for s in spatial], indexing='ij')
    grid = torch.stack(grid).reshape(D, -1)                               # (D, N)
    kw = dict(omni=omni, suppress=suppress, interp=interp, calc_trace=False, dist=dist, min_depth=min_depth)
    if mask is None:
        final_p, _ = steps_batch(grid[None].expand(B, -1, -1).clone(), dP, niter, **kw)   # (B, D, N)
        return final_p.reshape(B, D, *spatial)

    # The pixels of each image, padded to the same number with copies of pixel 0
    b, i = mask.reshape(B, -1).nonzero(as_tuple=True)
    out = grid[None].repeat(B, 1, 1)
    if len(i):
        n = mask.reshape(B, -1).sum(dim=1)                                # (torch.bincount takes 0.1 s on Apple GPUs)
        j = torch.arange(len(i), device=dP.device) - (n.cumsum(0) - n)[b]
        px = torch.zeros((B, int(n.max())), dtype=torch.long, device=dP.device)
        px[b, j] = i
        final_p, _ = steps_batch(grid[:, px].transpose(0, 1).contiguous(), dP, niter, **kw)
        out[b, :, i] = final_p.reshape(B, D, -1)[b, :, j]
    return out.reshape(B, D, *spatial)


def steps_batch(p, dP, niter, omni=True, suppress=True, interp=True,
                calc_trace=False, calc_bd=False, verbose=False, dist=None, min_depth=0):
    """Euler integration of pixel locations p subject to flow dP for niter steps in N dimensions.

    With suppress, dist ``(B, *spatial)``, and min_depth > 0, pixels move at least one pixel per (undamped) step until
    the predicted distance to the cell edge at their position reaches min_depth (see _depth_steps)."""
    align_corners = True

    interp = interp and not suppress
    mode = 'bilinear' if interp else 'nearest'
    mode = _resolve_grid_mode(mode, dP.device, dP.ndim - 2)

    d = dP.shape[1]
    shape = dP.shape[2:]
    inds = list(range(d))[::-1]

    shape = np.array(shape)[inds] - 1.
    B, D, I = p.shape
    pt = p[:, inds].permute(0, 2, 1).view([B] + [1] * (D - 1) + [I, D]).float()

    flow = dP[:, inds]

    for k in range(d):
        if shape[k] == 0:
            # Degenerate dimension (size 1): single pixel, no movement possible.
            pt[..., k] = 0.0   # [-1,1] centre for grid_sample align_corners=True
            flow[:, k] = 0.0
        else:
            pt[..., k] = 2 * pt[..., k] / shape[k] - 1
            flow[:, k] = 2 * flow[:, k] / shape[k]

    if calc_trace:
        dims = [-1, niter] + [-1] * (pt.ndim - 1)
        trace = torch.clone(pt).detach().unsqueeze(1).expand(*dims)

    deepen = omni and suppress and dist is not None and min_depth > 0
    if deepen:
        # sample the distance together with the flow
        flow = torch.cat((flow, dist.to(flow)[:, None]), dim=1)
        half = torch.tensor(list(shape), dtype=flow.dtype, device=flow.device).view([1, d] + [1] * d) / 2     # normalized -> pixels
        flow_only, ndeep = flow[:, :d], _depth_steps(min_depth, d, niter)

    if omni and suppress:
        dPt0 = torch.nn.functional.grid_sample(flow, pt, mode=mode, align_corners=align_corners)[:, :d].clone()

    for t in range(niter):
        if calc_trace and t > 0:
            trace[:, t].copy_(pt)
        if deepen and t == ndeep:
            deepen, flow = False, flow_only

        dPt = torch.nn.functional.grid_sample(flow, pt, mode=mode,
                                              align_corners=align_corners)

        if omni and suppress:
            depth = dPt[:, d:]
            dPt = (dPt[:, :d] + dPt0) / 2.
            dPt0.copy_(dPt)
            if deepen:
                dPt *= _edge_speed(dPt * half, depth, min_depth)
            dPt /= step_factor(t, d)

        for k in range(d):
            pt[..., k] = torch.clamp(pt[..., k] + dPt[:, k], -1., 1.)

    pt = (pt + 1) * 0.5
    for k in range(d):
        pt[..., k] *= shape[k]

    if calc_trace:
        trace = (trace + 1) * 0.5
        for k in range(d):
            trace[..., k] *= shape[k]

    if calc_trace:
        tr = trace[..., inds].transpose(-1, 1).contiguous()
    else:
        tr = None
    p = pt[..., inds].transpose(-1, 1).contiguous()

    return p, tr
