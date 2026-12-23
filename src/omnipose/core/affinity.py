"""Affinity graphs: pixel links from labels, boundaries from links, and masks from links."""
from __future__ import annotations
from .imports import *

import logging
import os

from .fields import divergence_torch, _pad_and_stack_neighbors, _make_seam_mask
from .njit import candidate_cleanup_idx


from .imports import _cc_union_find

omnipose_logger = logging.getLogger(__name__)



def compute_affinity_gpu(clabels: torch.Tensor, steps: np.ndarray,
                          seam_ends: Sequence[int] = (),
                          seam_starts: Sequence[int] = (),
                          links=None, return_boundary: bool = False):
    """GPU replacement for masks_to_affinity + get_neighbors.

    On NVIDIA GPUs (2D/3D, int32/int64 labels, the standard 3^D step table) this runs one Triton kernel
    (core/affinity_triton.py) that reads each pixel's neighbors directly, bit-identical to the torch code
    below (_compute_affinity_gpu_torch), which every other case uses. OMNI_AFFINITY_FAST=0 forces torch.
    With ``return_boundary=True`` it also returns ``affinity_to_boundary_gpu(affinity, clabels > 0)``,
    computed in the same kernel.
    """
    from . import affinity_triton as AT
    if os.environ.get("OMNI_AFFINITY_FAST", "1") != "0" and AT.affinity_supported(clabels, steps):
        seam = AT.seam_spec(clabels.shape[0], seam_ends, seam_starts)
        link_matrix, ok = None, seam[0] is not None
        if ok and links:
            # Same sync and the same link matrix as the torch code; the kernel's lookup needs labels in
            # [0, 2^24) (exact through float32, valid matrix indices), else torch handles it.
            lo, hi = (int(v) for v in torch.aminmax(clabels))
            ok = lo >= 0 and hi < 2 ** 24
            if ok:
                link_matrix = _link_matrix(links, hi, clabels.device)
        if ok:
            return AT.compute_affinity(clabels, seam, link_matrix, want_boundary=return_boundary)
    affinity = _compute_affinity_gpu_torch(clabels, steps, seam_ends, seam_starts, links)
    if return_boundary:
        return affinity, affinity_to_boundary_gpu(affinity, clabels > 0)
    return affinity


def _link_matrix(links, max_label, device):
    """(max_label + 1, max_label + 1) bool matrix of linked label pairs, as _compute_affinity_gpu_torch builds it."""
    link_matrix = torch.zeros(max_label + 1, max_label + 1, dtype=torch.bool, device=device)
    links_arr = torch.tensor(list(links), dtype=torch.long, device=device)  # (L, 2)
    valid = (links_arr[:, 0] <= max_label) & (links_arr[:, 1] <= max_label)
    a_idx = links_arr[valid, 0]
    b_idx = links_arr[valid, 1]
    link_matrix[a_idx, b_idx] = True
    link_matrix[b_idx, a_idx] = True
    return link_matrix


def _compute_affinity_gpu_torch(clabels: torch.Tensor, steps: np.ndarray,
                                seam_ends: Sequence[int] = (),
                                seam_starts: Sequence[int] = (),
                                links=None) -> torch.Tensor:
    """Torch implementation of compute_affinity_gpu (any device, any steps).

    Computes the ``(nsteps, *spatial)`` affinity mask entirely on-device using
    clamped torch.roll.  No CPU round-trips, no neigh_inds array.

    Boundary semantics (matching the CPU get_neighbors clamp):

    - At true grid boundaries the neighbor coordinate is clamped to the
      boundary pixel itself, so ``clabels == rolled_clabels`` is True for
      foreground, giving affinity True (identical to CPU ``is_edge`` / Neumann BC).
    - At stitching seams (rows seam_ends / seam_starts) the same clamping is
      applied so that seam pixels report affinity True (connecting to self),
      matching the CPU behaviour where ``edges`` causes is_edge=True at seams.
      Without this fix the roll crosses into the adjacent tile, finds a
      different label, and returns affinity False.

    Args:
        clabels:     ``(*spatial)`` int tensor on the target device (0 = background).
        steps:       ``(nsteps, dim)`` NumPy array of neighbor offsets.
        seam_ends:   row indices (spatial dim 0) that are the last row of a
                     tile — clamp when ``step[0] > 0``.
        seam_starts: row indices that are the first row of the next tile —
                     clamp when ``step[0] < 0``.
        links:       iterable of (a, b) label pairs to treat as connected
                     (e.g. self-contact labels). None or empty = no links.

    Returns:
        affinity: ``(nsteps, *spatial)`` bool tensor on same device as clabels.
    """
    nsteps = len(steps)
    idx_center = nsteps // 2          # the (0, …, 0) step
    foreground = clabels > 0
    device = clabels.device

    # Vectorized: extract all nsteps neighbor label maps at once.
    steps_list = [list(s) for s in steps]
    rolled_cl = _pad_and_stack_neighbors(
        clabels.float(), steps_list,
    ).long()                                          # (nsteps, *spatial)

    # Seam correction: at tile-boundary rows, steps crossing the seam would
    # read the adjacent tile's labels.  Replace with self-label so affinity
    # reports True (= connected to self) at seam rows, matching CPU is_edge BC.
    if seam_ends or seam_starts:
        seam_mask = _make_seam_mask(nsteps, clabels.shape, steps_list,
                                    seam_ends, seam_starts, device)
        rolled_cl = torch.where(seam_mask, clabels.long().unsqueeze(0), rolled_cl)

    affinity = (rolled_cl == clabels.unsqueeze(0)) & foreground.unsqueeze(0)

    # Link-based affinities: pixels of linked label pairs are also connected.
    # Build a (max_label+1, max_label+1) bool matrix on-device, then use
    # vectorized 2D fancy-indexing across all steps in one call.
    if links:
        max_label = int(clabels.max().item())   # one GPU-CPU sync, only when links exist
        link_matrix = torch.zeros(max_label + 1, max_label + 1,
                                  dtype=torch.bool, device=device)
        # Vectorized link_matrix fill: convert the set of (a,b) pairs to a
        # (L,2) int tensor and use advanced indexing — avoids a slow Python loop.
        links_arr = torch.tensor(list(links), dtype=torch.long, device=device)  # (L, 2)
        valid = (links_arr[:, 0] <= max_label) & (links_arr[:, 1] <= max_label)
        a_idx = links_arr[valid, 0]
        b_idx = links_arr[valid, 1]
        link_matrix[a_idx, b_idx] = True
        link_matrix[b_idx, a_idx] = True
        # rolled_cl: (nsteps, *spatial); clabels: (*spatial)
        # Expand clabels to match rolled_cl shape for paired indexing.
        cl_exp = clabels.unsqueeze(0).expand_as(rolled_cl)      # (nsteps, *spatial)
        linked = link_matrix[cl_exp.reshape(nsteps, -1),
                             rolled_cl.reshape(nsteps, -1)      # (nsteps, npix)
                            ].view(nsteps, *clabels.shape)
        affinity |= linked & foreground.unsqueeze(0)

    affinity[idx_center] = False                      # center step: no self-connection
    return affinity


def affinity_to_boundary_gpu(affinity: torch.Tensor,
                              foreground: torch.Tensor) -> torch.Tensor:
    """GPU version of affinity_to_boundary.

    A pixel is a boundary pixel if it has at least one active connection and
    fewer than ``nsteps - 1`` active connections (not fully internal).

    Parameters
    ----------
    affinity : torch.Tensor
        ``(nsteps, *spatial)`` bool tensor.
    foreground : torch.Tensor
        ``(*spatial)`` bool tensor, True where clabels > 0.

    Returns
    -------
    boundary : torch.Tensor
        ``(*spatial)`` bool tensor on the same device.
    """
    from . import affinity_triton as AT
    if os.environ.get("OMNI_AFFINITY_FAST", "1") != "0" and AT.boundary_supported(affinity, foreground):
        return AT.affinity_to_boundary(affinity, foreground)   # one Triton kernel, bit-identical
    nsteps = affinity.shape[0]
    csum = affinity.sum(0)
    return (csum < (nsteps - 1)) & (csum > 0) & foreground



# @njit() error 

def affinity_to_boundary(masks,affinity_graph,coords, dim=None):
    """Convert affinity graph to boundary map.

    Internal hypervoxels are those that are fully connected to all their 3^D-1 neighbors,
    where D is the dimension. Boundary hypervoxels are those that are connected to fewer
    than this number and at least 1 other hypervoxel. Correct boundaries should have >=D connections,
    but the lower bound here is set to 1.

    Parameters
    ----------
    masks : ND array, int or bool
        label matrix or binary foreground mask
    affinity_graph : ND array, bool
        hypervoxel affinity array, ``(3^D, number of foreground hypervoxels)`` or ``(3^D, *masks.shape)``
    coords : tuple or ND array
        coordinates of foreground hypervoxels, ``(D, number of foreground hypervoxels)``
    dim : int, optional
        number of spatial dimensions, ``masks.ndim`` if None

    Returns
    -------
    boundary : ND array
        boundary map with the shape of ``masks``
    """
    if dim is None:
        dim = masks.ndim       
    csum = np.sum(affinity_graph,axis=0)
    boundary = np.logical_and(csum<(3**dim-1),csum>0) # check this latter condition
    
    # check if spatial or npix
    # if spatial, no need to convert to mask coordinates 
    if boundary.shape == masks.shape:
        return boundary
    else:
        bd_matrix = np.zeros(masks.shape,int)
        bd_matrix[tuple(coords)] = boundary 
        return bd_matrix
    

def spatial_affinity(affinity_graph, coords, shape):
    """Convert affinity graph in ``(S, N)`` format to ``(S, *DIMS)`` format.
    """
    nsteps,npix = affinity_graph.shape
    affinity = np.zeros((nsteps,)+shape)
    affinity[(Ellipsis,)+tuple(coords)] = affinity_graph
    return affinity


def given_affinity_to_grid(affinity_graph, foreground, steps, coords=None, pad=0):
    """Bring an affinity graph supplied by a caller into the layout that ``_get_affinity_torch`` returns.

    Links from or to the background, and links of a pixel to itself, are removed. The input is not changed.

    Parameters
    ----------
    affinity_graph : array or tensor
        the 3^D links of each pixel, as one of

        - ``(3^D, number of foreground pixels)``, in the order of ``coords`` if given, else in row-major
          order (the order of ``np.nonzero``)
        - ``(3^D, *image shape)`` or ``(3^D, *padded image shape)``
    foreground : ND array, bool
        cell pixels of the padded image
    steps : 2D array, int
        the 3^D neighbor steps, in the order of ``affinity_graph``
    coords : tuple or 2D array, int, optional
        image coordinates of the foreground pixels, ``(D, number of foreground pixels)``
    pad : int, default 0
        width of the padding around the image

    Returns
    -------
    graph : ND array, bool
        the links as ``(3^D, *padded image shape)``
    """
    if isinstance(affinity_graph, torch.Tensor):
        affinity_graph = affinity_graph.detach().cpu().numpy()
    graph = np.asarray(affinity_graph).astype(bool)
    shape = foreground.shape
    image = tuple(n - 2 * pad for n in shape)
    steps = np.asarray(steps)
    npix = int(np.count_nonzero(foreground))
    if graph.shape == (len(steps), *shape):
        pass
    elif graph.shape == (len(steps), *image):
        graph = np.pad(graph, [(0, 0)] + [(pad, pad)] * len(shape))
    elif graph.shape == (len(steps), npix):
        order = np.array(np.nonzero(foreground)) if coords is None else np.asarray(coords) + pad
        listed = np.zeros(shape, bool)
        listed[tuple(order)] = True
        if order.shape[1] != npix or not np.array_equal(listed, foreground):
            raise ValueError('coords must list every foreground pixel once, in the order of the columns of '
                             'affinity_graph')
        graph = spatial_affinity(graph, order, shape).astype(bool)
    else:
        raise ValueError(f'affinity_graph has shape {graph.shape}; expected {(len(steps), npix)} (one column per '
                         f'foreground pixel) or {(len(steps), *image)} (one map per neighbor step)')
    out = np.zeros_like(graph)
    for i, step in enumerate(steps):
        if np.any(step):
            neighbor = np.roll(foreground, tuple(-step), tuple(range(len(shape))))
            out[i] = graph[i] & foreground & neighbor
    return out


def _get_affinity_torch(initial, final, flow, dist, iscell, steps, fact, inds, supporting_inds,
                        niter, euler_offset=None,
                        device=torch_GPU,
                        angle_cutoff=np.pi/3,
                        support_passes=50,
                        sink_guard=True):
    initial, final, flow, dist, iscell = ensure_torch(initial, final, flow, dist, iscell, device=device)

    mu = final - initial
    B, D, *DIMS = mu.shape
    S = len(steps)
    spatial_dims = tuple(range(-D, 0))

    div = divergence_torch(flow)
    mag = torch_norm(mu, dim=1, keepdim=True)
    mu_norm = torch.where(mag > 0, mu / mag, mu)

    sink = div < 0  # (B, *DIMS)
    valid_mask = utils.precompute_valid_mask(DIMS, steps, device=device)  # (S, 1, *DIMS)
    cutoff = 3 ** (D - 1)

    # Phase 1: pairwise cosines + sink via torch.roll -- works for any D
    cos = torch.stack([
        (mu_norm * torch.roll(mu_norm,
                              shifts=tuple(-int(s[j]) for j in range(D)),
                              dims=spatial_dims)).sum(dim=1)
        for s in steps])  # (S, B, *DIMS)
    is_sink = torch.stack([
        sink | torch.roll(sink,
                          shifts=tuple(-int(s[j]) for j in range(D)),
                          dims=spatial_dims)
        for s in steps])  # (S, B, *DIMS)

    if sink_guard:
        # The sink rule joins a pair when either voxel has div < 0, whatever their displacements.
        # In 3D that joins touching cells: where two small cells meet, the two transverse
        # curvature terms of the divergence outweigh the jump in the normal flow, so div < 0 at
        # about a third of the contact voxels even with perfect flows. A pair straddling such an
        # interface is a flow discontinuity: neither voxel's flow points toward the other, the
        # flows diverge along the pair, and the pair moves apart during integration. Pairs the
        # sink rule exists for (across a skeleton) flow toward each other, so the sink rule may
        # not join a diverging pair. Measured on perfect fields: cross-cell edges in a dense 3D
        # volume drop from 15,450 to 52, and 2D reconstructions are unchanged.
        apart = []
        for s in steps:
            sh = tuple(-int(s[j]) for j in range(D))
            st = torch.as_tensor(np.asarray(s), dtype=mu.dtype, device=mu.device).view(1, D, *([1] * D))
            f0 = (flow * st).sum(dim=1)
            f1 = (torch.roll(flow, shifts=sh, dims=spatial_dims) * st).sum(dim=1)
            away = (f0 <= 0) & (f1 >= 0) & (f1 > f0)
            d_final = st + torch.roll(mu, shifts=sh, dims=spatial_dims) - mu
            apart.append(away & ((d_final * d_final).sum(dim=1) > (st * st).sum()))
        is_sink = is_sink & ~torch.stack(apart)

    # Fix OOB: cos -> self-dot, is_sink -> False
    self_cos = (mu_norm * mu_norm).sum(dim=1)  # (B, *DIMS)
    cos = torch.where(valid_mask, cos, self_cos.unsqueeze(0))
    is_sink = is_sink & valid_mask

    connectivity = (cos >= np.cos(angle_cutoff)) | is_sink
    connectivity[S // 2] = False
    csum = connectivity.sum(0)  # (B, *DIMS)
    keep = csum >= cutoff

    # Phases 4-6: support filtering + interior connectivity restoration
    # iscell_bool, keep_bool, conn_sq keep the full batch dim (B, *DIMS) / (S, B, *DIMS)
    iscell_bool = iscell.bool()   # (B, *DIMS)
    keep_bool   = keep            # (B, *DIMS)

    pairs_per_dir = []
    for i in range(S // 2):
        tuples = supporting_inds[i]
        all_f, all_b = [], []
        for j in range(len(tuples)):
            f_inds = tuples[j]
            b_inds = (S - 1 - np.array(tuples[-(j + 1)])).tolist()
            for f, b in zip(f_inds, b_inds):
                all_f.append(f)
                all_b.append(b)
        pairs_per_dir.append((all_f, all_b))

    # Every phase below reads one graph and writes another, so the result does not depend
    # on the order in which the direction pairs are visited (each pair only ever writes its
    # own two directions). The earlier in-place loop let pair i read the already-filtered
    # edges of pairs < i, which made the graph depend on the visiting order and broke
    # equivariance under flips and axis permutations.
    shifts = [(tuple(-int(steps[i][j]) for j in range(D)),
               tuple( int(steps[i][j]) for j in range(D))) for i in range(S // 2)]

    def support_count(graph, i):
        # number of two-hop paths that close edge i — (B, *DIMS)
        all_f, all_b = pairs_per_dir[i]
        cb = torch.roll(graph[all_b], shifts=shifts[i][0], dims=spatial_dims)
        return (graph[all_f] & cb & valid_mask[all_f]).sum(0, dtype=torch.int32)

    # Phase 5: interior connectivity restoration
    # Nearly fully connected: all neighbors minus one (generalizes 2D's >= 7).
    # An edge is restored when EITHER of its two pixels is nearly fully connected. Testing
    # only the pixel at the first-half end of the pair, as before, made the result depend
    # on where a direction sits in the step table (not equivariant under flips).
    restore_all = csum >= S - 2   # (B, *DIMS)
    restored = connectivity.clone()
    for i in range(S // 2):
        shifts_neg, shifts_fwd = shifts[i]
        vm_i   = valid_mask[i,      0]   # (*DIMS) — broadcasts over B
        vm_opp = valid_mask[-(i+1), 0]
        restore_at_tgt = torch.roll(restore_all, shifts=shifts_neg, dims=spatial_dims)
        restore = (restore_all | restore_at_tgt) & vm_i
        restored[i]      |= restore
        restored[-(i+1)] |= torch.roll(restore, shifts=shifts_fwd, dims=spatial_dims) & vm_opp

    # Phases 4 and 6: final mask, with support counted on the restored graph
    graph = restored.clone()
    for i in range(S // 2):
        shifts_neg, shifts_fwd = shifts[i]
        vm_i   = valid_mask[i,      0]
        vm_opp = valid_mask[-(i+1), 0]
        opp_at_tgt    = torch.roll(restored[-(i+1)], shifts=shifts_neg, dims=spatial_dims)
        iscell_at_tgt = torch.roll(iscell_bool,      shifts=shifts_neg, dims=spatial_dims)
        keep_at_tgt   = torch.roll(keep_bool,        shifts=shifts_neg, dims=spatial_dims)
        _c = (restored[i] & opp_at_tgt & iscell_bool & iscell_at_tgt
              & keep_bool & keep_at_tgt & (support_count(restored, i) > 2))
        graph[i]      = torch.where(vm_i,   _c, restored[i])
        graph[-(i+1)] = torch.where(vm_opp, torch.roll(_c, shifts=shifts_fwd, dims=spatial_dims),
                                    restored[-(i+1)])

    # Removing an edge lowers the support of its neighbors, so repeat the support filter
    # on its own output until nothing changes: every surviving edge is then supported in
    # the final graph. Typically 2 to 3 passes.
    for _ in range(support_passes):
        new = graph.clone()
        for i in range(S // 2):
            shifts_neg, shifts_fwd = shifts[i]
            vm_i   = valid_mask[i,      0]
            vm_opp = valid_mask[-(i+1), 0]
            _c = graph[i] & (support_count(graph, i) > 2)
            new[i]      = torch.where(vm_i,   _c, graph[i])
            new[-(i+1)] = torch.where(vm_opp, torch.roll(_c, shifts=shifts_fwd, dims=spatial_dims),
                                      graph[-(i+1)])
        if torch.equal(new, graph):
            break
        graph = new

    return graph



# numba will require getting rid of stacking, summation, etc., super annoying... the number of pixels to fix is quite
# small in practice, so may not be worth it 
# @njit('(bool_[:,:], int64[:,:], int64[:], int64[:], int64[:],  int64[:], int64, bool_)')

def affinity_to_edges(affinity_graph, neigh_inds, step_inds, px_inds):
    """Convert symmetric affinity graph to edge list (vectorized)."""
    rows_list = []
    cols_list = []
    for s in step_inds:
        ni = neigh_inds[s][px_inds]
        valid = (px_inds <= ni) & affinity_graph[s, px_inds].astype(bool)
        rows_list.append(px_inds[valid])
        cols_list.append(ni[valid])
    if not rows_list:
        return np.empty((0, 2), dtype=np.int64)
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    return np.stack([rows, cols], axis=1)


def affinity_to_masks(affinity_graph,neigh_inds,iscell, coords,
                      cardinal=True,
                      exclude_interior=False,
                      return_edges=False, 
                      verbose=False):
    """ Convert affinity graph to label matrix using connected components."""
    
    if verbose:
        startTime = time.time()
    
    nstep,npix = affinity_graph.shape 
   
    # just run on the edges 
    csum = np.sum(affinity_graph,axis=0)
    dim = iscell.ndim
    boundary = np.logical_and(csum<(3**dim-1),csum>=dim)
    
    if exclude_interior:
        px_inds = np.nonzero(boundary)[0]
    else:
        px_inds = np.arange(npix)
    
    if cardinal and not exclude_interior:
        step_inds = utils.kernel_setup(dim)[1][1] # get the cardinal indices 
    else:
        print('yo')
        # step_inds = np.concatenate(utils.kernel_setup(dim)[1])
        step_inds = np.arange(nstep)
        
    edge_list = affinity_to_edges(affinity_graph,neigh_inds,step_inds,px_inds)
    # print(edge_list[0].shape,edge_list[1].shape)
    # Connected components via numba union-find
    rows = edge_list[:, 0]
    cols = edge_list[:, 1]
    raw_labels = _cc_union_find(rows, cols, npix)
    # Zero out singletons (isolated foreground pixels with no edges)
    has_edge = np.zeros(npix, dtype=bool)
    has_edge[rows] = True
    has_edge[cols] = True
    comp_id = np.where(has_edge, raw_labels, 0).astype(np.int32)

    labels = np.zeros(iscell.shape, dtype=int)
    labels[tuple(coords)] = comp_id

    if exclude_interior:
        labels = ncolor.expand_labels(labels)*iscell
    
    coords = np.stack(coords).T
    gone = neigh_inds[(3**dim)//2,csum<dim]
    labels[tuple(coords[gone].T)] = 0 

    if verbose:
        executionTime = (time.time() - startTime)
        omnipose_logger.info('affinity_to_masks(cardinal={}) execution time: {:.3g} sec'.format(cardinal,executionTime))
        
    if return_edges:
        return labels, edge_list, coords, px_inds
    else:
        return labels
        


def get_neighbors_torch(coords, steps, shape, pad=0):
    """Neighbor coordinates of the foreground pixels, computed on the device.

    Integer-exact version of utils.get_neighbors: returns the ``(dim, nsteps, npix)`` neighbor coordinates of
    ``coords`` ``(dim, npix)``, clamped like the CPU version (a step that would leave the unpadded grid through
    its edge row stays on the pixel).
    """
    st = torch.as_tensor(np.asarray(steps), dtype=torch.long, device=coords.device)   # (nsteps, dim)
    out = []
    for d, size in enumerate(shape):
        edge = torch.zeros(size, dtype=torch.bool, device=coords.device)
        e = torch.tensor([-1 + pad, size - pad])
        edge[e[(e >= 0) & (e < size)].to(coords.device)] = True
        X = coords[d][None] + st[:, d, None]                        # (nsteps, npix)
        Xc = X.clamp(0, size - 1)
        Xs = (X + st[:, d, None]).clamp(0, size - 1)
        oob = edge[Xc] & ~edge[Xs]
        out.append(torch.where(oob, coords[d][None], Xc))
    return torch.stack(out)


def affinity_to_masks_torch(affinity_graph, neigh_inds, coords, shape):
    """affinity_to_masks (cardinal edges, all pixels) on the device, label for label.

    affinity_graph (nsteps, npix) bool and neigh_inds (nsteps, npix) long are the sparse graph on the
    device; coords (dim, npix). The CPU version joins pixels with a numba union-find whose roots are
    component minima and numbers components by their smallest pixel index. Here every pixel takes the
    minimum index over its component by min-propagation along the edges plus pointer jumping, which
    converges to the same minima whatever the order of the scatter, so the numbering (including the
    gaps left by singletons) is identical."""
    dim = len(shape)
    nstep, npix = affinity_graph.shape
    dev = affinity_graph.device
    px = torch.arange(npix, device=dev)
    rows, cols = [], []
    for s in utils.kernel_setup(dim)[1][1]:
        ni = neigh_inds[s]
        valid = (px <= ni) & affinity_graph[s]
        rows.append(px[valid])
        cols.append(ni[valid])
    rows, cols = torch.cat(rows), torch.cat(cols)

    lab = px.clone()
    while True:
        m = torch.minimum(lab[rows], lab[cols])
        new = lab.clone()
        new.scatter_reduce_(0, rows, m, reduce='amin')
        new.scatter_reduce_(0, cols, m, reduce='amin')
        new = new[new]                       # pointer jumping: a label is a pixel of the same component
        new = new[new]
        if torch.equal(new, lab):
            break
        lab = new
    raw = torch.unique(lab, return_inverse=True)[1] + 1      # rank of the component minimum, from 1
    has_edge = torch.zeros(npix, dtype=torch.bool, device=dev)
    has_edge[rows] = True
    has_edge[cols] = True
    comp_id = torch.where(has_edge, raw, 0)
    comp_id[affinity_graph.sum(0) < dim] = 0                 # the CPU version's `gone`
    labels = torch.zeros(shape, dtype=torch.long, device=dev)
    labels[tuple(coords)] = comp_id
    return labels


def boundary_to_affinity(masks,boundaries):  # pragma: no cover
    """Convert boundary+interior labels to an affinity graph.

    Boundaries are taken to have label 1,2,...,N and interior pixels have
    some value M>N. This format is the best way I have found to annotate 
    self-contact cells. 
    
    """
    d = masks.ndim
    steps, inds, idx, fact, sign = utils.kernel_setup(d)
    coords = np.nonzero(masks)
    neighbors = utils.get_neighbors(coords,steps,d,masks.shape)


#     # get indices of the hupercubes sharing m-faces on the central n-cube
#     sign = np.sum(np.abs(steps),axis=1) # signature distinguishing each kind of m-face via the number of steps 
#     uniq = fastremap.unique(sign)
#     inds = [np.where(sign==i)[0] for i in uniq] # 2D: [4], [1,3,5,7], [0,2,6,8]. 1-7 are y axis, 3-5 are x, etc. 
#     fact = np.sqrt(uniq) # weighting factor for each hypercube group 

    # Determine Neighbors 
    # We need to construct an "affinity graph", a matrix if N pixels by M neighbors defined by `steps` above.
    # Pixels fall into three categories: interior, exterior, and boundary. Boundary points need need to be
    # connected to interior points, but also be connected to each other along a contour. This code assumes that
    # a correct boundary has been generated.

    neighbor_masks = masks[tuple(neighbors)] #extract list of label values, 

    coords = np.nonzero(masks)
    neighbor_bd = boundaries[tuple(neighbors)] #extract list of boundary values 
    neighbor_int = np.logical_xor(neighbor_masks,neighbor_bd) #internal pixels 
    isneighbor = np.stack([neighbor_int[idx]]*len(steps)) # initialize with all internal pixels connected 

    subinds = np.concatenate(inds[1:])
    mags = np.array([np.linalg.norm(s) for s in steps])
    
    for i,step,sgn in zip(subinds,steps[subinds],sign[subinds]):
        # I basically do a bindary hit-miss operator here, defining a set of internal pixels relative to each step.
        # At least one of these pixels needs to be present in order for the connection in that step to be True.
        # This allows pixels on one side of a 2-px boundary to be connected while not connecting to pixels on the other side. 
        # I should do a bit more testing to see if the additonal ORs are necessary. 
        sm = mags[i]
        dot = np.array([np.dot(step,s)/(m*sm) if m>0 else 0 for s,m in zip(steps,mags)]) #dot of normalized vectors 

        u = np.sqrt(d)
        dot_cutoff = sm / np.sqrt( sm**2 + u**2 ) 
        dottest = np.logical_and(dot-dot_cutoff>=-1e-4,dot<=1)
        indices =  np.argwhere(np.logical_or(dottest, # either inside the forward cone 
                                     np.logical_and(sign==1,dot>=0) # or perpendicular in cardinal direction 
                                    )).flatten()
        
        isneighbor[i] = np.logical_or.reduce((np.any(neighbor_int[indices],axis=0), # if a qualifying adjacent pixel is internal
                                              neighbor_int[i], # target is internal
                                              isneighbor[i] # or the source is internal
                                             ))
    
    return isneighbor


def _despur(connect, neigh_inds, indexes, steps, non_self,
            cardinal, ordinal, dim, clean_bd_connections=True,
            iter_cutoff=100, skeletonize=False):
    """
    Critical cleanup function to get rid of spurious affinities.

    This drop-in replacement has the same header.

    It uses vectorized operations for most of the bulk updates and calls a njit-accelerated helper
    (candidate_cleanup_idx) for the per-candidate boundary cleanup.
    """
    count = 0
    delta = True
    s0 = len(non_self) // 2

    valid_neighs = (neigh_inds > -1)

    while delta and count < iter_cutoff:
        count += 1
        before = connect.copy()

        csum = np.sum(connect, axis=0)
        internal = (csum == (3 ** dim - 1))
        csum_cardinal = np.sum(connect[cardinal], axis=0)
        is_external_spur = csum_cardinal < dim

        internal_neighbors = np.stack([internal[neigh_inds[s]] for s in cardinal])
        is_surround = np.sum(internal_neighbors, axis=0) > 1
        is_sandwiched = np.any(np.logical_and(internal_neighbors, internal_neighbors[::-1]), axis=0)
        is_internal_spur = np.logical_and(is_surround, is_sandwiched)

        for i in non_self:
            target = neigh_inds[i]
            valid_target = valid_neighs[i]
            for connection, spur in enumerate([is_external_spur, is_internal_spur]):
                sel = spur & valid_target
                sel_indexes = indexes[sel]
                connect[i, sel_indexes] = connection
                connect[-(i + 1), target[sel]] = connection

        csum = np.sum(connect, axis=0)
        internal = (csum == (3 ** dim - 1))
        csum_cardinal = np.sum(connect[cardinal], axis=0)
        boundary = (csum < (3 ** dim - 1)) & (csum >= dim)

        internal_ish = csum >= (((3 ** dim - 1) // 2) + 1)
        internal_ish_cardinal = csum_cardinal >= (dim + 1)

        connect_boundary_cardinal = np.stack([connect[s] & boundary[neigh_inds[s]] for s in cardinal])
        csum_boundary_cardinal = np.sum(connect_boundary_cardinal, axis=0)
        bad = boundary & (csum_boundary_cardinal < dim)
        if not skeletonize:
            internal_ordinal = np.stack([internal[neigh_inds[s]] for s in ordinal])
            is_internal_spur_ordinal = np.any(np.logical_and(internal_ordinal, internal_ordinal[::-1]), axis=0)
            bad = bad | (boundary & is_internal_spur_ordinal)
        else: # pragma: no cover
            bad = np.zeros_like(bad, dtype=bool)

        candidate_indexes = indexes[bad]

        if clean_bd_connections:
            for candidate in candidate_indexes:
                candidate_cleanup_idx(candidate, connect, neigh_inds, cardinal, ordinal, dim, boundary, internal)

        after = connect.copy()
        delta = np.any(before != after)
        if count >= iter_cutoff - 1:
            print('run over iterations', count)
    return connect


