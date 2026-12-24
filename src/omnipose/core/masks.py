"""Mask reconstruction from the network output: compute_masks and the flow-following helpers."""
from __future__ import annotations
from .imports import *

from .affinity import (
    _despur,
    _get_affinity_torch,
    affinity_to_boundary,
    affinity_to_boundary_gpu,
    affinity_to_masks,
    affinity_to_masks_torch,
    get_neighbors_torch,
    given_affinity_to_grid,
)
from .diam import diameters, dist_to_diam
from .fields import div_rescale, div_rescale_torch
from .flows import masks_to_flows_batch
from .steps import steps_batch, _follow_flows_sparse

omnipose_logger = get_logger('core')


def compute_masks(dP, dist, affinity_graph=None, bd=None, p=None, coords=None, iscell=None, niter=None, rescale_factor=1.0, resize=None,
                  mask_threshold=0.0, diam_threshold=12., flow_threshold=0.4,
                  interp=True, cluster=False, affinity_seg=False, do_3D=False,
                  min_size=None, max_size=None, hole_size=None, omni=True,
                  calc_trace=False, verbose=False, use_gpu=False, device=None, nclasses=2,
                  dim=2, eps=None, flow_factor=1, debug=False, override=False, suppress=None, despur=False,
                  connectivity=None, min_depth=1.5):
    """Compute masks using dynamics from dP, dist, and boundary outputs.

    Parameters
    ----------
    dP : ND array, float
        predicted flow, one component per axis, ``(dim, *spatial)``
    dist : ND array, float
        predicted distance field, ``(*spatial)``
    affinity_graph : array or tensor, optional
        links between neighboring pixels, used with affinity_seg instead of computing them from the flow. Either one
        column per foreground pixel, ``(3^dim, number of pixels)``, in the order of coords if given and else of
        np.nonzero(iscell), or one map per neighbor step, ``(3^dim, *image shape)``.
    bd : ND array, optional
        predicted boundary field
    p : ND array, optional
        final pixel positions; the flow is followed here when None
    coords : tuple or 2D array, int, optional
        coordinates of the foreground pixels, used when iscell is None and to order affinity_graph
    iscell : ND array, bool, optional
        foreground pixels; found from dist and mask_threshold when None
    niter : int, optional
        number of steps for which pixels follow the flow; set from the mean cell diameter when None
    rescale_factor : float, default 1.0
        factor by which the image was resized; the flow is divided by it (with suppress)
    resize : tuple of int, optional
        shape to resize the masks to
    mask_threshold : float, default 0.0
        pixels with a distance above this are foreground, along with connected pixels up to 1 below it
    diam_threshold : float, default 12.
        mean cell diameter in pixels at or below which cluster is turned on
    flow_threshold : float, default 0.4
        masks with a larger flow error are removed; 0 or None keeps all masks. Not used with do_3D.
    interp : bool, default True
        interpolate the flow between pixels; in 2D this applies only with suppress=False
    cluster : bool, default False
        group the final pixel positions by subpixel clustering
    affinity_seg : bool, default False
        build an affinity graph from the flow and get the masks from it (allows self-contact)
    do_3D : bool, default False
        set dim to 3 and skip the flow error check
    min_size : int, optional
        smallest mask to keep, in pixels; 3^dim when None
    max_size : int, optional
        largest mask to keep, in pixels; no limit when None
    hole_size : float, optional
        fill holes of up to this percentage of the smallest mask next to them; 3^(dim//2) when None
    omni : bool, default True
        use Omnipose mask reconstruction
    calc_trace : bool, default False
        also return the path of every pixel
    verbose : bool, default False
        log details and timing
    use_gpu : bool, default False
        run on the GPU
    device : torch.device, optional
        device to run on; picked from use_gpu when None
    nclasses : int, default 2
        number of prediction classes of the network
    dim : int, default 2
        number of spatial dimensions
    eps : float, optional
        neighbor distance for clustering; sqrt(2) when None
    flow_factor : float, default 1
        factor on the flow in 3D
    debug : bool, default False
        also return the labels as they were before filtering
    override : bool, default False
        use the Omnipose steps even with omni=False
    suppress : bool, optional
        damp the motion of pixels so that they settle; None turns it on with omni unless affinity_seg is set
    despur : bool, default False
        with affinity_seg in 2D, remove spurs from the affinity graph
    connectivity : int, optional
        which converged pixels count as touching when they are grouped into masks (1 to dim, as in
        skimage.measure.label): 1 joins only pixels that share an edge (2D) or a face (3D),
        dim (the default, None) also joins diagonal neighbors.
    min_depth : float, default 1.5
        how deep, in pixels of the predicted distance field, pixels must get into their cell before they move at
        the speed of the predicted flow. Until then they move at full speed, using only the direction of the flow,
        so that pixels at a cell edge, where the flow is weak and noisy, do not stay there and join neighboring
        cells. 0 turns this off. Larger values merge fewer cells but cut more of them, mostly thin ones: 1.5 was the
        best balance on simulated 3D cells 6 to 10 pixels wide. Used only with suppress
        (the default) and not with affinity_seg, which compares displacements instead. None means the default.

    Returns
    -------
    masks : ND array, int
        labels, 0 = background, 1,2,...,N = mask labels
    p : ND array, float
        final pixel positions
    tr : ND array or list
        pixel paths, filled only with calc_trace
    bounds : ND array
        boundary map of the masks
    affinity : ND array or list
        with affinity_seg, the neighbor coordinates of each mask pixel followed by its links; empty otherwise
    """
    if min_depth is None:
        min_depth = 1.5

    pad = 0
    if do_3D:
        dim = 3
    pad_seq = [(0,) * 2] + [(pad,) * 2] * dim
    unpad = tuple([slice(pad, -pad) if pad else slice(None, None)] * dim)

    if hole_size is None:
        hole_size = 3 ** (dim // 2)

    labels = None

    if verbose:
        startTime0 = time.time()
        omnipose_logger.info(f'mask_threshold is {mask_threshold}')

    if iscell is None:
        if coords is not None:
            iscell = np.zeros_like(dist, dtype=np.int32)
            iscell[tuple(coords)] = 1
        else:
            if omni or override:
                if verbose:
                    omnipose_logger.info('Using hysteresis threshold.')
                if use_gpu and device is not None:
                    # Torch-native hysteresis — stays on GPU, expects (N,C,*spatial)
                    dist_t = torch.as_tensor(dist, dtype=torch.float32).to(device)
                    iscell = _hysteresis(dist_t, mask_threshold - 1, mask_threshold)
                else:
                    iscell = filters.apply_hysteresis_threshold(dist, mask_threshold - 1, mask_threshold)
            else:
                iscell = dist > mask_threshold

    iscell_is_tensor = isinstance(iscell, torch.Tensor)
    if (iscell.any() if iscell_is_tensor else np.any(iscell)) and nclasses > 1:

        if suppress is None:
            suppress = omni and not affinity_seg

        if affinity_seg:
            # ═══ Torch-native affinity segmentation ═══
            # Optional per-step profiling: set OMNIPOSE_PROFILE_RESEGMENT=1.
            # Reveals where the resegment latency (slider lag) goes — typical
            # breakdown: setup ~50ms, euler ~400-500ms, _get_affinity_torch
            # ~1800-2200ms (dominant cost).
            import os as _po
            _profile = bool(_po.environ.get("OMNIPOSE_PROFILE_RESEGMENT"))
            if _profile:
                import time as _t, sys as _s
                _T0 = _t.perf_counter()
            hole_size = 0
            pad = 1
            pad_seq = [(0,)*2] + [(pad,)*2]*dim
            unpad = tuple([slice(pad, -pad)]*dim)

            if niter is None:
                niter = int(diameters(iscell, dist) / 2)


            _device = device if device is not None else (torch_GPU if use_gpu else torch_CPU)

            # Convert to torch ONCE (iscell may already be a GPU tensor from hysteresis_threshold)
            dP_t   = torch.as_tensor(dP,    dtype=torch.float32).to(_device)
            dist_t = torch.as_tensor(dist,  dtype=torch.float32).to(_device)
            mask_t = (iscell.float().to(_device) if iscell_is_tensor
                      else torch.as_tensor(iscell, dtype=torch.float32).to(_device))

            # Pad on GPU
            _pad_args = (pad, pad) * dim
            mask_pad = torch.nn.functional.pad(mask_t[None, None], _pad_args).squeeze()
            dist_pad_t = torch.nn.functional.pad(dist_t[None, None], _pad_args).squeeze()
            flows_pad = torch.nn.functional.pad(dP_t[None], _pad_args).squeeze(0)
            dP_scaled = flows_pad / 5.0
            if _profile:
                _T1 = _t.perf_counter()

            # Euler integration (torch in, torch out)
            p_torch, _ = _follow_flows_sparse(dP_scaled, mask=mask_pad, niter=niter, device=_device)
            if _profile:
                _T2 = _t.perf_counter()

            # Torch meshgrid for initial positions
            _mesh_coords = [torch.arange(s, device=_device) for s in mask_pad.shape]
            initial = torch.stack(torch.meshgrid(_mesh_coords, indexing='ij')).float()

            # Affinity graph (torch in, ensure_torch is near-no-op for torch inputs)
            steps, inds, idx, fact, sign = utils.kernel_setup(dim)
            supporting_inds = utils.get_supporting_inds(steps)

            given_graph = affinity_graph is not None
            if not given_graph:
                if verbose:
                    omnipose_logger.info('computing affinity graph (torch-native)')
                # _get_affinity_torch is batched: (B, D, *spatial) -> (S, B, *DIMS).
                # The inference path is single-image, so add a B=1 axis here; the
                # batch axis is dropped again below.
                affinity_graph = _get_affinity_torch(initial[None], p_torch[None], dP_scaled[None],
                                                     dist_pad_t[None], mask_pad.float()[None],
                                                     steps, fact, inds,
                                                     supporting_inds, niter, device=_device)
            if _profile:
                _T3 = _t.perf_counter()
                print(
                    f"[compute_masks.profile] setup={(_T1-_T0)*1000:.0f}ms "
                    f"euler(niter={niter})={(_T2-_T1)*1000:.0f}ms "
                    f"affinity={(_T3-_T2)*1000:.0f}ms",
                    file=_s.stderr, flush=True,
                )

            # iscell_pad, coords, shape — small arrays, always needed
            iscell_pad = mask_pad.cpu().numpy().astype(bool)
            shape = iscell_pad.shape

            # Keep the affinity graph on the GPU as long as possible, always as (nsteps, *shape).
            if given_graph:
                affinity_graph_gpu = torch.as_tensor(
                    given_affinity_to_grid(affinity_graph, iscell_pad, steps, coords=coords, pad=pad), device=_device)
            else:
                affinity_graph_gpu = affinity_graph[:, 0]       # one image: drop the batch axis

            despur = dim == 2 and despur
            if verbose and not despur:
                omnipose_logger.info('despur disabled')

            # Above 2D, label the affinity graph directly. boundary_to_masks labels the interior left
            # after removing boundary pixels and grows it back by sqrt(2), which assumes a one-pixel
            # boundary reachable within a 2D diagonal: in 3D it misses the sqrt(3) corner voxels and
            # thicker boundaries, and drops small cells whose interior is under min_size (on perfect
            # 3D fields: JI 0.016 at IoU 0.9 versus 0.97 for the graph labels).
            cluster = cluster or dim > 2

            # On CUDA the sparse graph (neighbors, pixel indices, sparse affinity) and its connected
            # components stay on the GPU, and the augmented affinity output is assembled there too:
            # integer-exact, the same labels as the CPU path (3D volume 64x224x224: 0.35 s of CPU work
            # becomes ~0.1 s).
            _graph_gpu = cluster and not despur and torch.device(_device).type == 'cuda'
            if _graph_gpu:
                coords_t = torch.nonzero(mask_pad > 0).T            # row-major, the order of np.nonzero
                neighbors_t = get_neighbors_torch(coords_t, steps, shape, pad=pad)
                npix = coords_t.shape[1]
                ind_matrix_t = torch.full(shape, -1, dtype=torch.long, device=coords_t.device)
                ind_matrix_t[tuple(coords_t)] = torch.arange(npix, device=coords_t.device)
                neigh_inds_t = ind_matrix_t[tuple(neighbors_t)]      # (nsteps, npix)
                affinity_t = affinity_graph_gpu[(slice(None), *coords_t)]
                labels = affinity_to_masks_torch(affinity_t, neigh_inds_t, coords_t, shape).cpu().numpy()
                coords = coords_t.cpu().numpy().astype(np.int32)
                affinity_graph = affinity_t.cpu().numpy()
                bounds = affinity_to_boundary(iscell_pad, affinity_graph, tuple(coords))
                neighbors = ind_matrix = None
            else:
                coords = np.array(np.nonzero(iscell_pad)).astype(np.int32)
                # neighbors always needed for augmented_affinity output; ind_matrix built directly
                # (get_neigh_inds is only needed for despur/cluster — deferred below)
                neighbors = utils.get_neighbors(tuple(coords), steps, dim, shape, pad=pad)
                npix = coords.shape[1]
                ind_matrix = -np.ones(shape, int)
                ind_matrix[tuple(coords)] = np.arange(npix)

            if _graph_gpu:
                pass
            elif cluster or despur:
                # Sparse CPU format required: numba union-find (cluster) or numba (despur)
                affinity_graph = affinity_graph_gpu.cpu().numpy()[(Ellipsis,) + tuple(coords)]
                neigh_inds = ind_matrix[tuple(neighbors)]   # (nsteps, npix)
                if despur:
                    non_self = np.array(list(set(np.arange(len(steps))) - {inds[0][0]}))
                    cardinal = np.concatenate(inds[1:2])
                    ordinal = np.concatenate(inds[2:])
                    indexes = np.arange(npix)
                    affinity_graph = _despur(affinity_graph, neigh_inds, indexes, steps,
                                            non_self, cardinal, ordinal, dim)
                bounds = affinity_to_boundary(iscell_pad, affinity_graph, tuple(coords))
                if cluster:
                    labels = affinity_to_masks(affinity_graph, neigh_inds, iscell_pad, coords, verbose=verbose)
                else:
                    labels, bounds, _ = boundary_to_masks(bounds, iscell_pad)
            else:
                # Boundary on the GPU
                bounds = affinity_to_boundary_gpu(affinity_graph_gpu,
                                                  torch.from_numpy(iscell_pad).to(_device)).cpu().numpy()
                if verbose:
                    omnipose_logger.info('doing affinity seg without cluster.')
                labels, bounds, _ = boundary_to_masks(bounds, iscell_pad)
                # Download sparse affinity for augmented_affinity output (deferred until after boundary)
                affinity_graph = affinity_graph_gpu.cpu().numpy()[(Ellipsis,) + tuple(coords)]

            # Set remaining variables for post-processing
            p = p_torch.cpu().numpy()
            tr = []
            dP_pad = np.pad(dP, pad_seq)
            dt_pad = dist_pad_t.cpu().numpy()
            bd_pad = np.pad(bd, pad)

        else:
            # ═══ Existing numpy path (non-affinity) ═══
            iscell_np = iscell.cpu().numpy() if iscell_is_tensor else np.asarray(iscell)
            iscell_pad = iscell_np
            shape = iscell_pad.shape

            # With p given (eval's batched GPU Euler path) the rescaled flow and niter feed nothing below
            # (they are used only by the integration and by get_masks_cp), so skip div_rescale and diameters.
            _need_flow = p is None or not (omni or override)
            # GPU-native path: the flow stays on the device from rescaling to the final positions
            _flow_gpu = p is None and use_gpu and omni and suppress and not calc_trace
            if not _need_flow or _flow_gpu:
                dP_ = dP
            elif omni:
                if suppress:
                    dP_ = div_rescale(dP, iscell_np) / rescale_factor
                else:
                    dP_ = dP.copy() / 5.

                if dim > 2 and suppress and flow_factor != 1:
                    # Off by default: amplifying the 3D flows overshoots thin cells, splitting them and
                    # eroding their boundaries (perfect 3D fields, flow_factor 6: JI 0.71 at IoU 0.8 on
                    # isolated cells versus 0.97 at 1).
                    dP_ *= flow_factor
            else:
                dP_ = dP * iscell / 5.

            dP_pad, dt_pad, bd_pad = dP_, dist, bd            # no padding on this path (pad = 0)
            bounds = None

            if niter is None and _need_flow:
                niter = int(diameters(iscell, dist))

            if p is None:
                if _flow_gpu:
                    _device = device if device is not None else torch_GPU
                    mask_t = torch.as_tensor(iscell, dtype=torch.float32).to(_device)
                    dP_t = div_rescale_torch(torch.as_tensor(dP, dtype=torch.float32).to(_device), mask_t)
                    dP_t = dP_t / rescale_factor * (flow_factor if dim > 2 else 1)
                    p_torch, _ = _follow_flows_sparse(dP_t, mask_t, niter=niter, device=_device,
                                                      suppress=True, interp=interp,
                                                      dist=torch.as_tensor(dt_pad), min_depth=min_depth)
                    p = p_torch.cpu().numpy()
                    tr = []
                else:
                    coords = np.array(np.nonzero(iscell_pad)).astype(np.int32)
                    p, coords, tr = follow_flows(dP_pad, dt_pad, coords, niter=niter, interp=interp,
                                                 use_gpu=use_gpu, device=device, omni=omni,
                                                 suppress=suppress, min_depth=min_depth,
                                                 calc_trace=calc_trace, verbose=verbose)
            else:
                tr = []
                if verbose:
                    omnipose_logger.info('p given')
                # background pixels keep their own coordinates (= p[:, ~iscell_pad] = np.nonzero(~iscell_pad)),
                # written per axis from a broadcast arange instead of materializing every background index
                _bg = ~iscell_pad
                for _d in range(p.shape[0]):
                    _ax = np.arange(_bg.shape[_d], dtype=p.dtype).reshape(
                        [-1 if _k == _d else 1 for _k in range(_bg.ndim)])
                    np.copyto(p[_d], _ax, where=_bg)

            if omni or override:
                steps, inds, idx, fact, sign = utils.kernel_setup(dim)
                labels, _ = get_masks(p, bd_pad, dt_pad, iscell_pad, None, nclasses, cluster=cluster,
                                      connectivity=connectivity,
                                      diam_threshold=diam_threshold, verbose=verbose,
                                      eps=eps)
                affinity_graph = None
            else:
                labels = get_masks_cp(p, iscell=iscell_pad,
                                      flows=dP_pad if flow_threshold > 0 else None,
                                      use_gpu=use_gpu)

        if not do_3D:
            shape0 = labels.shape
            if labels.max() > 0 and flow_threshold is not None and flow_threshold > 0:
                # Always compare flows on the original frame. With a pad (affinity path), a cell cut by the
                # image edge would get the flow of a closed shape, disagree with the network's flow for a
                # cell that continues past the edge, and be deleted.
                labels = np.ascontiguousarray(labels[unpad]) if pad else labels
                labels = remove_bad_flow_masks(labels, dP, threshold=flow_threshold,
                                               use_gpu=use_gpu, device=device, omni=omni)
                labels = np.pad(labels, pad)
                labels = _unique_inverse(labels)
                labels = np.reshape(labels, shape0).astype(np.int32)

        masks = utils.fill_holes_and_remove_small_masks(labels, min_size=min_size, max_size=max_size,
                                                  hole_size=hole_size, dim=dim) * iscell_pad
        resize_pad = np.array([r + 2 * pad for r in resize]) if resize is not None else labels.shape
        if tuple(resize_pad) != labels.shape:
            if verbose:
                omnipose_logger.info(f'resizing output with resize = {resize_pad}')
            ratio = np.array(resize_pad) / np.array(labels.shape)
            masks = zoom(masks, ratio, order=0).astype(np.int32)
            iscell_pad = masks > 0

            if verbose and affinity_seg:
                omnipose_logger.info('affinity_seg not compatible with rescaling, disabling')
            affinity_seg = False

        if not affinity_seg:
            bounds = _find_boundaries_inner(masks, dim, device if use_gpu else None)
            # todo: replace this with masks to affinity followed by affinity to boundary? 
        
        # if bounds is None:
        #     if verbose:
        #         print('Default clustering on, finding boundaries via affinity.')
        #     print('TO-DO: replace with _get_affinity_torch')
        #     affinity_graph, neighbors, neigh_inds, bounds = _get_affinity(steps, masks, dP_pad, dt_pad, p, inds, pad=pad)

        #     gone = neigh_inds[3 ** dim // 2, np.sum(affinity_graph, axis=0) == 0]
        #     crd = coords.T
        #     masks[tuple(crd[gone].T)] = 0
        #     iscell_pad[tuple(crd[gone].T)] = 0
        # else:
        #     bounds *= masks > 0

        fastremap.renumber(masks, in_place=True)

        masks_unpad = masks[unpad] if pad else masks
        bounds_unpad = bounds[unpad] if pad else bounds

        if affinity_seg and _graph_gpu:
            # the same array as below, gathered on the GPU and downloaded once
            coords_remaining = torch.nonzero(torch.from_numpy(masks != 0).to(coords_t.device)).T
            inds_remaining = ind_matrix_t[tuple(coords_remaining)]
            augmented_affinity = torch.cat((neighbors_t[..., inds_remaining] - pad,
                                            affinity_t[None][..., inds_remaining].long())).cpu().numpy()
            del neighbors_t, ind_matrix_t, neigh_inds_t, affinity_t
        elif affinity_seg:
            coords_remaining = np.nonzero(masks)
            inds_remaining = ind_matrix[coords_remaining]
            affinity_graph_unpad = affinity_graph[:, inds_remaining]
            neighbors_unpad = neighbors[..., inds_remaining] - pad

            augmented_affinity = np.vstack((neighbors_unpad, affinity_graph_unpad[np.newaxis]))

            if calc_trace:
                print('warning calc trace not cropped')

        else:
            augmented_affinity = []

        ret = [masks_unpad, p, tr, bounds_unpad, augmented_affinity]

    else:
        omnipose_logger.info('No cell pixels found.')
        # `iscell` is a torch tensor on the GPU hysteresis path. Callers index
        # and cast the returned labels as numpy (mask.astype(...)), so an
        # empty result must not leak a tensor out of this function.
        empty = iscell.detach().cpu().numpy() if isinstance(iscell, torch.Tensor) else np.asarray(iscell)
        empty = empty.astype(np.int32, copy=False)
        ret = [empty, np.zeros([2, 1, 1]), [], empty, []]

    if debug:
        ret += [labels]

    if verbose:
        executionTime0 = (time.time() - startTime0)
        omnipose_logger.info('compute_masks() execution time: {:.3g} sec'.format(executionTime0))
        if labels is not None:
            omnipose_logger.info('\texecution time per pixel: {:.6g} sec/px'.format(executionTime0 / np.prod(labels.shape)))
            omnipose_logger.info('\texecution time per cell pixel: {:.6g} sec/px'.format(np.nan if not np.count_nonzero(labels) else executionTime0 / np.count_nonzero(labels)))
        else:
            omnipose_logger.info('\tno objects found')

    return (*ret,)


def _edge_frame(shape, width):
    """Boolean array that is True within `width` pixels of any edge: what binary_dilation of an all-False
    array with border_value=1 and iterations=width (cross structuring element) produces."""
    out = np.zeros(shape, bool)
    for ax, n in enumerate(shape):
        sl = [slice(None)] * len(shape)
        sl[ax] = slice(0, min(width, n)); out[tuple(sl)] = True
        sl[ax] = slice(max(n - width, 0), n); out[tuple(sl)] = True
    return out


def _unique_inverse(labels):
    """np.unique(labels, return_inverse=True)[1] for non-negative integer labels, by a lookup table: O(N)
    instead of a sort of every pixel. Each label becomes its rank among the labels present."""
    lab = np.asarray(labels)
    if (lab.size == 0 or lab.dtype.kind not in "ui" or lab.min() < 0
            or int(lab.max()) > 4 * lab.size + 1024):
        return np.unique(lab, return_inverse=True)[1].reshape(lab.shape)
    present = np.bincount(lab.ravel()) > 0
    lut = np.cumsum(present) - 1
    return lut[lab]


def _find_boundaries_inner(masks, dim, device=None):
    """skimage.segmentation.find_boundaries(masks, mode='inner', connectivity=dim) on a torch device:
    a pixel is boundary when the max and the min label over its full 3**dim neighborhood (edge pixels
    replicated, as skimage's reflect mode does for a 3-wide footprint) differ and it is foreground.
    Integer-exact; falls back to skimage without a device, above 3D, or past 2**24 labels."""
    if (device is None or dim not in (2, 3) or masks.ndim != dim or masks.size == 0
            or int(masks.max()) >= 2 ** 24 or int(masks.min()) < 0):
        return find_boundaries(masks, mode='inner', connectivity=dim)
    F = torch.nn.functional
    pool = F.max_pool2d if dim == 2 else F.max_pool3d
    m = np.ascontiguousarray(masks)
    if m.dtype == np.uint32:   # torch has no general uint32 support; labels < 2**24 have the same bits as int32
        m = m.view(np.int32)
    x = torch.from_numpy(m).to(device).float()[None, None]
    xp = F.pad(x, (1, 1) * dim, mode='replicate')
    hi = pool(xp, 3, stride=1)
    lo = -pool(-xp, 3, stride=1)
    return ((hi != lo) & (x != 0))[0, 0].cpu().numpy()


def _hysteresis(dist, low, high):
    """skimage.filters.apply_hysteresis_threshold on a torch device: pixels above low that connect to a pixel above
    high through face neighbors. Grows four steps between checks, because every check waits for the device."""
    lo, out = dist > low, dist > high
    while True:
        old = out
        for _ in range(4):
            for ax in range(dist.ndim):
                n = dist.shape[ax] - 1
                new = out.clone()
                new.narrow(ax, 1, n).logical_or_(out.narrow(ax, 0, n) & lo.narrow(ax, 1, n))
                new.narrow(ax, 0, n).logical_or_(out.narrow(ax, 1, n) & lo.narrow(ax, 0, n))
                out = new
        if torch.equal(old, out):
            return out


def _label_sparse(mask, connectivity):
    """skimage.measure.label(mask, connectivity=connectivity) for a mask with few pixels: same labels, from a graph of
    the pixels alone."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    px = np.flatnonzero(mask)
    labels = np.zeros(mask.shape, np.int32)
    if not len(px):
        return labels
    padded = tuple(s + 2 for s in mask.shape)
    q = np.ravel_multi_index([c + 1 for c in np.unravel_index(px, mask.shape)], padded)
    node = np.full(np.prod(padded), -1, np.int32)
    node[q] = np.arange(len(q))
    steps = np.array([s for s in np.ndindex((3,) * mask.ndim)]) - 1
    steps = steps[len(steps) // 2 + 1:]                                           # one of each opposite pair
    steps = steps[np.abs(steps).sum(1) <= connectivity]
    a, b = [], []
    for s in steps @ (np.cumprod((1,) + padded[:0:-1])[::-1]):
        nb = node[q + s]
        i = np.flatnonzero(nb >= 0)
        a.append(i); b.append(nb[i])
    a, b = np.concatenate(a), np.concatenate(b)
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(px),) * 2)
    labels.ravel()[px] = connected_components(graph, directed=False)[1] + 1       # numbered by first pixel
    return labels


def get_masks(p, bd, dist, mask, inds, nclasses=2, cluster=False,
              diam_threshold=12., eps=None, min_samples=5, verbose=False, connectivity=None):
    """Omnipose mask reconstruction algorithm."""
    if nclasses > 1:
        dt = np.abs(dist[mask])
        d = dist_to_diam(dt, mask.ndim)

    else:
        d = diameters(mask, dist)

    if eps is None:
        eps = 2 ** 0.5
    if verbose:
        omnipose_logger.info('Mean diameter is %f' % d)

    if d <= diam_threshold:
        cluster = True
        if verbose and not cluster:
            omnipose_logger.info('Turning on subpixel clustering for label continuity.')

    shape = p.shape[1:]
    px = np.flatnonzero(mask) if inds is None else np.ravel_multi_index(tuple(inds), shape)
    newinds = [np.ravel(c)[px] for c in p]                       # final position of every foreground pixel
    mask = np.zeros(shape, np.uint32)

    if verbose:
        omnipose_logger.info('cluster: {}'.format(cluster))

    if cluster:
        newinds = np.stack(newinds, axis=1)
        if verbose:
            startTime = time.time()
            omnipose_logger.info('Doing DBSCAN clustering with eps={}, min_samples={}'.format(eps, min_samples))

        labels, _ = new_DBSCAN(newinds, eps=eps, min_samples=min_samples)

        if verbose:
            executionTime = (time.time() - startTime)
            omnipose_logger.info('Execution time in seconds: ' + str(executionTime))
            omnipose_logger.info('{} unique labels found'.format(len(np.unique(labels)) - 1))

        snap = 1
        if snap:
            tree = cKDTree(newinds)
            o_inds = np.where(labels == -1)[0]
            if len(o_inds):
                outliers = newinds[o_inds]
                nearest_dists, nearest_indices = tree.query(outliers, k=range(1, min(5, len(newinds)) + 1))

                nearest_labels = labels[nearest_indices]

                nearest_idx = [np.where(n != -1)[0][0] if np.any(n != -1) else 0 for n in nearest_labels]
                dist_thresh = eps
                l = [nl[i] if nd[i] < dist_thresh else -1 for i, nl, nd in zip(nearest_idx, nearest_labels, nearest_dists)]
                labels[o_inds] = l
                if verbose:
                    omnipose_logger.info(f'Outlier cleanup with dist threshold {dist_thresh:.2f}:')
                    distances = [nd[i] for i, nd in zip(nearest_idx, nearest_dists)]
                    omnipose_logger.info(f'\tmin and max distance to nearest cluster: {np.min(distances):.2f},{np.max(distances):.2f}')
                    omnipose_logger.info('\tSnapped {} of {} outliers to nearest cluster'.format(np.sum(np.array(l) != -1), len(o_inds)))

        mask.ravel()[px] = labels + 1

    else:
        new_px = np.zeros(len(px), np.int64)
        for c, n in zip(newinds, shape):
            new_px = new_px * n + np.rint(c).astype(np.int64)
        skelmask = np.zeros(shape, dtype=bool)
        skelmask.ravel()[new_px] = True

        if verbose:
            omnipose_logger.info('nclasses: {}, mask.ndim: {}'.format(nclasses, mask.ndim))
        if nclasses == mask.ndim + 2:
            skelmask[_edge_frame(shape, 5) & (bd > -1)] = False   # boundary pixels within 5 of an image edge

        # Default: full connectivity in every dimension (a diagonal skeleton is only 8-connected in 2D).
        # Face connectivity (1) in 3D helps only on perfect fields of cells pressed flat together
        # (v5 sim: JI 0.96 vs 0.92 at IoU 0.8). On real network output it splits patchy convergence
        # clouds: docs plant volume JI 0.217 vs 0.268 (plant_omni) and 0.229 vs 0.344 (plant_cp) at
        # IoU 0.8, and no change on the simulated test sets.
        if connectivity is None:
            connectivity = skelmask.ndim
        cnct = int(np.clip(connectivity, 1, skelmask.ndim))
        few = np.count_nonzero(skelmask) < 0.02 * skelmask.size
        labels = _label_sparse(skelmask, cnct) if few else measure.label(skelmask, connectivity=cnct)
        mask.ravel()[px] = labels.ravel()[new_px]

    if verbose:
        omnipose_logger.info('Done finding masks.')
    return mask, labels


# Generalizing to ND. Again, torch required but should be plenty fast on CPU too compared to jitted but non-explicitly-parallelized CPU code.
# grid_sample will only work for up to 5D tensors (3D segmentation). Will have to address this shortcoming if we ever do 4D.



def follow_flows(dP, dist, inds, niter=None, interp=True, use_gpu=True,
                 device=None, omni=True, suppress=False, calc_trace=False, verbose=False, min_depth=0):
    """Run the flow dynamics (Euler integration) for the given pixels, in any dimension.

    Returns the final pixel positions ``(dim, *spatial)``, the pixel coordinates ``inds``, and the pixel paths
    (None unless calc_trace is set).
    """
    if verbose:
        omnipose_logger.info(f'niter: {niter}, interp: {interp}, suppress: {suppress}, calc_trace: {calc_trace}')

    if niter is None:
        niter = 200

    niter = np.uint32(niter)
    cell_px = (Ellipsis,) + tuple(inds)

    flow_pred = torch.tensor(dP, device=device).unsqueeze(0)
    shape = flow_pred.shape
    B = shape[0]
    dim = shape[1]
    dims = shape[-dim:]

    coords = [torch.arange(0, l, device=device) for l in dims]
    mesh = torch.meshgrid(coords, indexing="ij")
    init_shape = [B, 1] + ([1] * len(dims))
    initial_points = torch.stack(mesh, dim=0)
    initial_points = initial_points.repeat(init_shape).float()

    final_points = initial_points.clone()

    if inds.ndim < 2 or inds.shape[0] < dim:
        omnipose_logger.warning('WARNING: no mask pixels found')
        tr = None
    else:
        final_p, tr = steps_batch(initial_points[cell_px],
                                  flow_pred,
                                  niter,
                                  omni=omni,
                                  suppress=suppress,
                                  interp=interp,
                                  calc_trace=calc_trace,
                                  verbose=verbose,
                                  dist=torch.as_tensor(dist, device=device)[None],
                                  min_depth=min_depth)

        final_points[cell_px] = final_p.reshape(1, dim, -1)      # not squeeze: there may be a single pixel

    p = final_points[0].cpu().numpy()
    if verbose:
        omnipose_logger.info('done follow_flows')
    return p, inds, tr


def remove_bad_flow_masks(masks, flows, coords=None, affinity_graph=None, threshold=0.4, use_gpu=True, device=None, omni=True):
    """Remove masks which have inconsistent flows."""
    merrors, _ = flow_error(masks, flows, coords, affinity_graph, use_gpu, device, omni)
    badi = 1 + (merrors > threshold).nonzero()[0]
    if len(badi):
        # lookup table instead of np.isin (a sort of every pixel); flow_error renumbered masks to 0..N
        bad = np.zeros(int(masks.max()) + 1, bool)
        bad[badi] = True
        masks[bad[masks]] = 0
    return masks


def _meshgrid(shape):
    ranges = [np.arange(dim) for dim in shape]
    return np.meshgrid(*ranges, indexing='ij')


def flow_error(maski, dP_net, coords=None, affinity_graph=None, use_gpu=True, device=None, omni=True):
    """Error in flows from predicted masks vs flows predicted by network run on image."""
    if dP_net.shape[1:] != maski.shape:
        omnipose_logger.info('ERROR: net flow is not same size as predicted masks')
        return

    fastremap.renumber(maski, in_place=True)

    from ..gpu import torch_GPU, torch_CPU
    _device = device if device is not None else (torch_GPU if use_gpu else torch_CPU)

    _, _, _, mu, _, _, _, _ = masks_to_flows_batch(np.array([maski]), device=_device,
                                                   omni=omni, dim=maski.ndim)
    dP_masks = mu.cpu().numpy()

    # Per-mask mean squared error: the arithmetic of scipy.ndimage.mean (float64 bincount sums / counts),
    # with the label counts computed once instead of once per axis.
    nmask = int(maski.max())
    flow_errors = np.zeros(nmask)
    lab = maski.ravel()
    counts = np.bincount(lab, minlength=nmask + 1)[1:]
    for i in range(dP_masks.shape[0]):
        err = ((dP_masks[i] - dP_net[i] / 5.) ** 2).ravel()
        flow_errors += np.bincount(lab, weights=err, minlength=nmask + 1)[1:] / counts

    return flow_errors, dP_masks



def get_masks_cp(p, iscell=None, rpad=20, flows=None, use_gpu=False, device=None):
    """Create masks using pixel convergence after running dynamics.

    Makes a histogram of final pixel locations p, initializes masks
    at peaks of histogram and extends the masks from the peaks so that
    they include all pixels with more than 2 final pixels p. Masks that
    cover more than 40% of the image are removed.

    Parameters
    ----------
    p : 3D or 4D array, float32
        final locations of each pixel after dynamics,
        size [axis x Ly x Lx] or [axis x Lz x Ly x Lx].
    iscell : 2D or 3D array, bool, optional
        if iscell is not None, set pixels that are
        iscell False to stay in their original location.
    rpad : int, default 20
        histogram edge padding
    flows : 3D or 4D array, float, optional
        not used here; masks with inconsistent flows are removed by remove_bad_flow_masks
    use_gpu : bool, default False
        not used
    device : torch.device, optional
        not used

    Returns
    -------
    M0 : 2D or 3D array, int
        masks, 0=NO masks; 1,2,...=mask labels,
        size [Ly x Lx] or [Lz x Ly x Lx]
    """
    pflows = []
    edges = []
    shape0 = p.shape[1:]
    dims = len(p)
    if iscell is not None:
        if dims==3:
            inds = np.meshgrid(np.arange(shape0[0]), np.arange(shape0[1]),
                np.arange(shape0[2]), indexing='ij')
        elif dims==2:
            inds = np.meshgrid(np.arange(shape0[0]), np.arange(shape0[1]),
                     indexing='ij')
        for i in range(dims):
            p[i, ~iscell] = inds[i][~iscell]
    
    for i in range(dims):
        pflows.append(p[i].flatten().astype('int32'))
        edges.append(np.arange(-.5-rpad, shape0[i]+.5+rpad, 1))

    h, _ = np.histogramdd(pflows, bins=edges)
    hmax = h.copy()
    for i in range(dims):
        hmax = maximum_filter1d(hmax, 5, axis=i)

    seeds = np.nonzero(np.logical_and(h-hmax>-1e-6, h>10))
    Nmax = h[seeds]
    isort = np.argsort(Nmax)[::-1]
    for s in seeds:
        s = s[isort]
    pix = list(np.array(seeds).T)

    shape = h.shape
    if dims==3:
        expand = np.nonzero(np.ones((3,3,3)))
    else:
        expand = np.nonzero(np.ones((3,3)))
    for e in expand:
        e = np.expand_dims(e,1)

    for iter in range(5):
        for k in range(len(pix)):
            if iter==0:
                pix[k] = list(pix[k])
            newpix = []
            iin = []
            for i,e in enumerate(expand):
                epix = e[:,np.newaxis] + np.expand_dims(pix[k][i], 0) - 1
                epix = epix.flatten()
                iin.append(np.logical_and(epix>=0, epix<shape[i]))
                newpix.append(epix)
            iin = np.all(tuple(iin), axis=0)
            for p in newpix:
                p = p[iin]
            newpix = tuple(newpix)
            igood = h[newpix]>2
            for i in range(dims):
                pix[k][i] = newpix[i][igood]
            if iter==4:
                pix[k] = tuple(pix[k])
    
    M = np.zeros(h.shape, np.int32)
    for k in range(len(pix)):
        M[pix[k]] = 1+k
        
    for i in range(dims):
        pflows[i] = pflows[i] + rpad
    M0 = M[tuple(pflows)]
    
    # remove big masks
    _,counts = np.unique(M0, return_counts=True)
    big = np.prod(shape0) * 0.4
    for i in np.nonzero(counts > big)[0]:
        M0[M0==i] = 0
    _,M0 = np.unique(M0, return_inverse=True)
    M0 = np.reshape(M0, shape0)

    return M0
