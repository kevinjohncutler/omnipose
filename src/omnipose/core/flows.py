"""Training targets: flow fields and distance fields computed from label masks."""
from __future__ import annotations

from .imports import *
from ocdkit.array.convert import native_byte_order

from .affinity import masks_to_affinity, affinity_to_boundary, compute_affinity_gpu, affinity_to_boundary_gpu
from .fields import _gradient, _iterate, _iterate_grid, _gradient_grid
from .niter import get_niter

# Cache kernel setup tensors keyed by (ndim, device_str) to avoid recreating
# them on every call to _extend_centers_torch_grid.
_kernel_cache: dict = {}


def _extend_centers_torch_grid(clabels_gpu: torch.Tensor,
                               affinity: torch.Tensor,
                               n_iter: int = 50,
                               omni: bool = True,
                               return_flows: bool = True,
                               verbose: bool = False,
                               seam_ends: Sequence[int] = (),
                               seam_starts: Sequence[int] = ()):
    """Full-grid Eikonal solve entirely on GPU.

    Replaces the old sparse eikonal (_extend_centers_torch) which gathered
    neighbor values via T[neigh_inds] — a variable-sized scatter-gather of
    shape (3^D, npix) created every iteration. On MPS, these transient
    allocations with unpredictable lifetimes caused memory leaks.

    This implementation uses fixed-shape full-grid operations instead:
    one F.pad + stack producing (nsteps, *spatial) per iteration. Constant
    tensor shapes let MPS reuse memory predictably, eliminating the leak.

    Args:
        clabels_gpu: (*spatial) int tensor on GPU (0 = background).
        affinity:    (nsteps, *spatial) bool tensor from compute_affinity_gpu.
        n_iter:      iteration budget.
        omni:        True = Eikonal (Omnipose), False = not supported here.
        return_flows: if True, also compute and return the flow field.
        seam_ends:   rows (spatial dim 0) that are the last row of a tile.
        seam_starts: rows that are the first row of the next tile.

    Returns:
        (T, mu) if return_flows else (T,)
        T:  (*spatial) float tensor — solved distance field.
        mu: (ndim, *spatial) float tensor — flow field.
    """
    device = clabels_gpu.device
    shape = clabels_gpu.shape
    ndim = len(shape)

    cache_key = (ndim, str(device))
    if cache_key not in _kernel_cache:
        steps_np, inds, idx_center, fact, sign = utils.kernel_setup(ndim)
        steps_list = [tuple(int(s) for s in row) for row in steps_np]
        _kernel_cache[cache_key] = (
            steps_list,
            idx_center,
            torch.tensor(steps_np, device=device),
            torch.tensor(fact, device=device, dtype=torch.float32),
            tuple(torch.tensor(i, device=device) for i in inds),
            torch.tensor(ndim),
        )
    steps_list, idx_center, steps_t, fact_t, inds_t, d_scalar = _kernel_cache[cache_key]

    # Initial field: 1 inside masks, 0 outside.
    T = (clabels_gpu > 0).float()

    T = _iterate_grid(T, affinity, steps_list, idx_center,
                      d_scalar, inds_t, fact_t,
                      n_iter, omni,
                      seam_ends=seam_ends, seam_starts=seam_starts,
                      verbose=verbose)

    if return_flows:
        mu = _gradient_grid(T, affinity, steps_t, fact_t, inds_t,
                            seam_ends=seam_ends, seam_starts=seam_starts,
                            steps_list=steps_list)
        return T, mu
    return (T,)


def labels_to_flows(labels, links=None, use_gpu=False, device=None,
                    omni=True, dim=2):
    """Convert labels (list of masks or flows) to flows for training model.

    Parameters
    ----------
    labels : list of ND arrays
        labels[k] must be 2D or 3D masks. Precomputed flows are not supported.
    links : list, optional
        links between label pairs, one entry per image (None for an image without links).
        These lists of label pairs define which labels are "linked",
        i.e. should be treated as part of the same object. This is how
        Omnipose handles internal/self-contact boundaries during training.
    use_gpu : bool, default False
        flag to use GPU for speedup. Note that Omnipose fixes some bugs that caused the Cellpose GPU
        implementation to have different behavior compared to the Cellpose CPU implementation.
    device : torch.device, optional
        what compute hardware to use to run the code (GPU VS CPU)
    omni : bool, default True
        flag to generate Omnipose flows instead of Cellpose flows
    dim : int, default 2
        integer representing the intrinsic dimensionality of the data. This allows users to generate 3D flows
        for volumes. Some dependencies will need to be extended to allow for 4D, but the image and label
        loading is generalized to ND.

    Returns
    -------
    flows : list of ND arrays
        one ``(3 + dim, *spatial)`` array per image: flows[k][0] is labels[k], flows[k][1] is cell distance
        transform, flows[k][2:2+dim] are the (T)YX flow components, and flows[k][-1] is heat distribution /
        distance field. With omni=False, ``(2 + dim, *spatial)``: labels, foreground, and flow components.
    """
    
    nimg = len(labels)
    if links is None:
        links = [None]*nimg # just for entering below 
    if labels[0].ndim == 3 + dim:
        raise ValueError("Precomputed flows are not supported; provide mask labels instead.")

    # compute flows; labels are fixed in masks_to_flows, so they need to be passed back
    labels, dist, bd, heat, veci = map(list,zip(*[masks_to_flows(labels[n], links=links[n], use_gpu=use_gpu, 
                                                             device=device, omni=omni, dim=dim) 
                                              for n in trange(nimg)])) 
    
    # concatenate labels, distance transform, vector flows, heat (boundary and mask are computed in augmentations)
    if omni:
        flows = [np.concatenate((labels[n][np.newaxis,:,:], 
                                 dist[n][np.newaxis,:,:], 
                                 veci[n], 
                                 heat[n][np.newaxis,:,:]), axis=0).astype(np.float32)
                    for n in range(nimg)] 
        # clean this up to swap heat and flows and simplify code? would have to rerun all flow generation 
    else:
        flows = [np.concatenate((labels[n][np.newaxis,:,:], 
                                 labels[n][np.newaxis,:,:]>0.5, 
                                 veci[n]), axis=0).astype(np.float32)
                for n in range(nimg)]

    return flows

# @torch.no_grad() 

def masks_to_flows(masks, affinity_graph=None, dists=None, coords=None, links=None, use_gpu=True, device=None, 
                   omni=True, dim=2, normalize=False, n_iter=None, verbose=False):
    """Convert masks to flows.

    First, we find the scalar field. In Omnipose, this is the distance field. In Cellpose,
    this is diffusion from center pixel.
    Center of masks where diffusion starts is defined to be the
    closest pixel to the median of all pixels that is inside the
    mask.

    The flow components are then found as the gradient of the scalar field.

    Parameters
    ----------
    masks : ND array, int
        labeled masks, 0 = background, 1,2,...,N = mask labels
    affinity_graph : ND array, bool, optional
        hypervoxel affinity array, alternative to providing overseg labels and links
        the most general way to compute flows, and can represent internal boundaries
    dists : ND array, float, optional
        array of (nonnegative) distance field values
    coords : tuple of arrays, optional
        coordinates of the foreground pixels; ``np.nonzero(masks)`` when None
    links : list, optional
        list of label pairs to treat as the same label
    use_gpu : bool, default True
        flag to use GPU for speedup. Note that Omnipose fixes some bugs that caused the Cellpose GPU
        implementation to have different behavior compared to the Cellpose CPU implementation.
    device : torch.device, optional
        what compute hardware to use to run the code (GPU VS CPU)
    omni : bool, default True
        flag to generate Omnipose flows instead of Cellpose flows
    dim : int, default 2
        dimensionality of image data
    normalize : bool, default False
        normalize the flow vectors
    n_iter : int, optional
        number of solver iterations; set from the distance field when None
    verbose : bool, default False
        print extra information

    Returns
    -------
    result : Result
        Named result that also unpacks as five values, in this order:

        - ``masks``: the label matrix (reformatted with ``ncolor.format_labels`` when no dists and no links are given)
        - ``dists``: distance field, same shape as masks
        - ``boundaries``: boundary map, same shape as masks
        - ``T``: the scalar field whose gradient gives the flow
        - ``mu``: the flow, one component per axis: flows in Y = mu[-2], flows in X = mu[-1], and for 3D
          masks flows in Z = mu[0]
    """
    masks = native_byte_order(masks)     # labels read from an ImageJ file can carry its byte order
    if links is not None and dists is not None: # pragma: no cover
        core_logger.warning("Your dists are probably wrong...")
        
    if coords is None:
        coords = np.nonzero(masks) 
    # Generalize method of computing affinity graph for flow
    # as well as boundary, even with self-contact. Self-contact
    # requires mutilabel masks and link files. 
    
    steps, inds, idx, fact, sign = utils.kernel_setup(dim)
    
    case = [affinity_graph is None, 
             affinity_graph is not None and affinity_graph.shape[1] != len(coords[0])]
    
    if np.any(case):
        affinity_graph = masks_to_affinity(masks, coords, steps, inds, 
                                           idx, fact, sign, dim, links=links)
        if case[1]: # pragma: no cover
            core_logger.warning("Passed affinity does not match mask coordinates. Recomputing.")

    boundaries = affinity_to_boundary(masks,affinity_graph,coords)
    
    if dists is None:
        # formatting reshuffles indices, so only do this
        # when no links are present 
        if (links is None or len(links)==0):# and (affinity_graph is None):
            masks = ncolor.format_labels(masks)
            dists = edt.edt(masks,parallel=-1)
        else:
            # this distance field is not completely accurate, but the point of it
            # is to estimate the number of iterations needed only, so close enough
            # better this than have self-contact boundaries mess up the distance field
            # and therefore completely overestimate the number of iterations required 
            # (Need to test to see if checking for convergence is faster...)
            dists = edt.edt(masks-boundaries,parallel=-1)+(masks>0)

    if device is None:
        if use_gpu:
            device = torch_GPU
        else:
            device = torch_CPU

    # MPS kernel-launch overhead dominates _iterate for small masks
    # (npix < ~300k); routing through CPU is faster and avoids warm
    # MPS state.  Doesn't apply to CUDA (cheaper launches).
    if device.type == 'mps' and affinity_graph.shape[-1] < 300_000:
        device = torch_CPU

    if masks.ndim==3 and dim==2:
        # this branch preserves original 3D approach 
        print('Sorry, this branch has not yet been updated - do not use omnipiose for this')
        Lz, Ly, Lx = masks.shape
        mu = np.zeros((3, Lz, Ly, Lx), np.float32)
        for z in range(Lz):
            mu0 = masks_to_flows_torch(masks[z], dists[z], boundaries[z], 
                                        device=device, omni=omni)[0]
            mu[[1,2], z] += mu0
        for y in range(Ly):
            mu0 = masks_to_flows_torch(masks[:,y], dists[:,y], boundaries[:,y], 
                                        device=device, omni=omni)[0]
            mu[[0,2], :, y] += mu0
        for x in range(Lx):
            mu0 = masks_to_flows_torch(masks[:,:,x], dists[:,:,x], boundaries[:,:,x], #<<< will want to fix this 
                                        device=device, omni=omni)[0]
            mu[[0,1], :, :, x] += mu0
        return Result(masks=masks, dists=dists, boundaries=None, T=None, mu=mu)

    else:
        T, mu = masks_to_flows_torch(masks, affinity_graph, coords, dists, device=device,
                                     omni=omni, normalize=normalize, n_iter=n_iter,
                                     verbose=verbose)
        return Result(masks=masks, dists=dists, boundaries=boundaries, T=T, mu=mu)


# @torch.no_grad() 

def flows_from_concatenated_gpu(clabels_gpu, nsample, dL, dim, links=None, n_iter=None, verbose=False):
    """The GPU part of masks_to_flows_batch: affinity, boundaries, distance (eikonal), and flows.

    Takes the batch's crops stacked along the first axis (concatenate_labels), all on the GPU. Fixed shapes and no
    host syncs, so it can be captured in a CUDA graph (data.train._GraphedFlows). Returns (boundaries, T, mu).
    """
    # Bypasses masks_to_affinity (~50 ms) + get_neighbors (~32 ms) via clamped torch.roll.
    steps_np, _, _, _, _ = utils.kernel_setup(dim)
    # Seam rows between concatenated tiles: CPU get_neighbors applies
    # Neumann BC here (is_edge=True); replicate by clamping at these rows.
    seam_ends = [i * dL - 1 for i in range(1, nsample)]
    seam_starts = [i * dL for i in range(1, nsample)]
    affinity_gpu = compute_affinity_gpu(clabels_gpu, steps_np, seam_ends=seam_ends, seam_starts=seam_starts,
                                        links=links)
    boundaries_gpu = affinity_to_boundary_gpu(affinity_gpu, clabels_gpu > 0)
    # 50 iterations: the cap Omnipose's sparse solver used (it stopped early at MSE < 1e-3; this one
    # always runs the full count, see fields._iterate_grid).
    n_iter_eff = 50 if n_iter is None else n_iter
    T, mu = _extend_centers_torch_grid(clabels_gpu, affinity_gpu, n_iter=int(n_iter_eff), omni=True,
                                       return_flows=True, verbose=verbose,
                                       seam_ends=seam_ends, seam_starts=seam_starts)
    return boundaries_gpu, T, mu


def masks_to_flows_batch(batch, links=None, device=torch.device('cpu'),
                         omni=True, dim=2, normalize=False,
                         affinity_field=False, initialize=False, n_iter=None,
                         verbose=False, use_grid=True):
    """Batch process flows, with the images of the batch concatenated along the first axis.

    Parameters
    ----------
    batch : ND array, int
        masks, ``(nsample, *tyx)``
    links : list, optional
        list of label pairs per image, or None for an image without links
    device : torch.device, default torch.device('cpu')
        device to compute on
    omni : bool, default True
        flag to generate Omnipose flows instead of Cellpose flows
    dim : int, default 2
        number of spatial dimensions
    normalize : bool, default False
        normalize the flow vectors (not applied by the full-grid GPU solver)
    affinity_field : bool, default False
        experimental: use the number of links of each pixel as the scalar field
    initialize : bool, default False
        start the solver from the distance transform of the masks (not applied by the full-grid GPU solver)
    n_iter : int, optional
        number of solver iterations; 50 when None
    verbose : bool, default False
        print extra information
    use_grid : bool, default True
        use the full-grid GPU solver where it applies (GPU, omni, and no affinity_field)

    Returns
    -------
    result : Result
        Named result with the fields

        - ``labels``, ``boundaries``, ``T``, and ``mu``: concatenated labels, boundaries, scalar field, and flow
        - ``slices``: one tuple of slices per image, to extract it from the concatenated arrays
        - ``links``: the links of all images, shifted to the concatenated labels
        - ``coords`` and ``affinity_graph``: foreground coordinates and links (None from the full-grid GPU solver)
    """   
    
    # add an if statement to catch the case where all labels are empty 
    
    nsample = len(batch)
    if links is None:
        links = [None] * nsample
    elif len(links) != nsample:
        raise ValueError(
            f"links length ({len(links)}) must match batch size ({nsample})"
        )
    # GPU fast path: labels concatenated on the device, no CPU affinity or coordinates.
    will_use_gpu = device.type != 'cpu' and omni and not affinity_field and use_grid
    if will_use_gpu:
        # ── GPU fast path: full-grid roll-based solve, no CPU affinity ──────
        # labels relabeled on the device (same result as concatenate_labels + astype(int32) + upload)
        clabels_gpu, clinks, _, dL = concatenate_labels_to_device(batch, links, device)
        slices = [tuple([slice(i*dL,(i+1)*dL)]+[slice(None,None)]*(dim-1)) for i in range(nsample)]
        boundaries_gpu, T, mu = flows_from_concatenated_gpu(clabels_gpu, nsample, dL, dim, links=clinks,
                                                            n_iter=n_iter, verbose=verbose)
        return Result(labels=clabels_gpu, boundaries=boundaries_gpu,
                      T=T, mu=mu, slices=slices, links=clinks,
                      coords=None, affinity_graph=None)

    # ── CPU / links path (original) ──────────────────────────────────────────
    final_flat, clinks, indices, final_shape, dL = concatenate_labels(
        batch, links=links, nsample=nsample, compute_indices=True)
    clabels = final_flat.reshape(final_shape)
    slices = [tuple([slice(i*dL,(i+1)*dL)]+[slice(None,None)]*(dim-1)) for i in range(nsample)]
    ccoords = np.unravel_index(indices, final_shape)
    steps, inds, idx, fact, sign = utils.kernel_setup(dim)
    shape = batch[0].shape
    edges = [np.concatenate([[i*dL-1,i*dL] for i in range(0,nsample+1)])]+[np.array([-1,s]) for s in shape[1:]]

    affinity_graph = masks_to_affinity(clabels, ccoords, steps, inds, idx, fact, sign, dim,
                                       links=clinks, edges=edges)

    boundaries = affinity_to_boundary(clabels,affinity_graph,ccoords)

    T, mu = masks_to_flows_torch(clabels, affinity_graph, ccoords,
                                 device=device, omni=omni,
                                 normalize=normalize, initialize=initialize,
                                 affinity_field=affinity_field, n_iter=n_iter,
                                 edges=edges, verbose=verbose)

    return Result(labels=torch.tensor(clabels.astype(int), device=device),
                  boundaries=torch.tensor(boundaries, device=device),
                  T=T, mu=mu, slices=slices, links=clinks,
                  coords=ccoords, affinity_graph=affinity_graph)

# from numba import jit
# def concatenate_labels(masks,links,nsample):
# @njit #due to unravel_index

def concatenate_labels(masks: np.ndarray, links: list, nsample: int,
                       compute_indices: bool = True):
    # concatenate and increment both the masks and links
    # astype(int64) always creates a new array (copy=True by default), so no .copy() needed
    masks = masks.astype(np.int64)  # casting to int64 sped things up 10x
    if len(masks) != nsample:
        raise ValueError(
            f"masks length ({len(masks)}) must match nsample ({nsample})"
        )
    if len(links) != nsample:
        raise ValueError(
            f"links length ({len(links)}) must match nsample ({nsample})"
        )
    dtype = masks[0].dtype
    shape = masks[0].shape
    dL = shape[0]
    dim = len(shape)

    clinks = set()
    final_shape = (shape[0]*nsample,)+shape[1:]
    stride = np.prod(shape)
    length = np.prod(final_shape)

    # Preallocate flattened final array (fully overwritten by the loop below).
    final_flat = np.empty(length, dtype=dtype)

    if compute_indices:
        npix = np.array([np.count_nonzero(m>0) for m in masks], dtype)
        tpix = np.cumsum(np.hstack((0, npix)))
        indices = np.zeros((tpix[-1],), dtype=np.int64)
    else:
        indices = None

    label_shift = 0  # shift labels of each tile outside the range of the last
    for i, (mask, lnks) in enumerate(zip(masks, links)):
        mask_temp = np.ravel(mask)
        crop_max = mask_temp.max()  # before shifting: the offset grows by each crop's own label range
        sel = np.nonzero(mask_temp)
        mask_temp[sel] = mask_temp[sel] + label_shift
        final_flat[(i*stride): (i+1)*stride] = mask_temp
        if compute_indices:
            indices[tpix[i]:tpix[i]+npix[i]] = sel[0] + (i*stride)
        if lnks is not None:
            if len(lnks):
                for l in lnks:
                    clinks.add((l[0]+label_shift, l[1]+label_shift))
        # was `label_shift += mask_temp.max() + 1` on the SHIFTED crop, which doubled the offset every crop (max label about
        # 2^nsample x a crop's; the dense (max_label+1)^2 link matrix then ran out of memory from batch size ~12)
        label_shift += int(crop_max)

    return Result(flat=final_flat, links=clinks, indices=indices,
                  shape=final_shape, dL=dL)


def concatenate_labels_to_device(masks, links=None, device=torch.device('cpu')):
    """``concatenate_labels`` and the upload, with the relabeling done on ``device``.

    Replaces ``concatenate_labels``, ``astype(np.int32)``, and the upload: the raw crops go up in their own dtype (pinned, non_blocking on CUDA), then each crop's
    nonzero labels are shifted by the summed label maxima of the crops before it (background stays 0).
    Labels and links are identical to the CPU route, including the int64 cast (float labels truncate
    toward zero) and the int32 wrap. No host sync unless some crop has links (the shifts are then read
    back once to shift the links on the CPU).

    masks: ``(nsample, *tyx)`` array (any int, float or bool dtype) or tensor; links: per-crop link lists or None.
    Returns (clabels ``(nsample*dL, *tyx[1:])`` int32 on device, clinks set, nsample, dL)."""
    if isinstance(masks, torch.Tensor):
        m = masks.to(device, non_blocking=True)
    else:
        t = torch.from_numpy(np.ascontiguousarray(masks))
        if device.type == 'cuda':      # pageable copies stage synchronously; pinned ones overlap
            t = t.pin_memory()         # caching host allocator: the block is kept until the copy is done
        m = t.to(device, non_blocking=True)
    nsample = m.shape[0]
    if links is None:
        links = [None] * nsample
    elif len(links) != nsample:
        raise ValueError(f"links length ({len(links)}) must match nsample ({nsample})")
    shape = tuple(m.shape[1:])
    dL = shape[0]
    flat = m.reshape(nsample, -1).to(torch.int64)          # the same cast concatenate_labels makes
    crop_max = flat.amax(1)
    shift = torch.cumsum(crop_max, 0) - crop_max           # exclusive running sum of the crop maxima
    clabels = torch.where(flat != 0, flat + shift[:, None], 0).to(torch.int32)
    clabels = clabels.reshape((nsample * dL,) + shape[1:])
    clinks = set()
    if any(l is not None and len(l) for l in links):
        for s, lnks in zip(shift.tolist(), links):
            if lnks is not None and len(lnks):
                for l in lnks:
                    clinks.add((l[0] + s, l[1] + s))
    return clabels, clinks, nsample, dL


# LABELS ARE NOW (masks,mask) for semantic seg with additional (bd,dist,weight,flows) for instance seg
# semantic seg label transformations taken care of above, those are simple enough. Others
# must be computed after mask transformations are made. Note that some of the labels are NOT used in training. Masks
# are never used, and boundary field is conditionally used. 

def batch_labels(masks,bd,T,mu,tyx,dim,nclasses,device,dist_bg=5):
    nimg = len(masks)
   
    nt = 2 # instance seg (labels), semantic seg (cellprob)
    if nclasses>1:
        nt += 3+dim # add boundary, distance, weight, flow components
    
    # preallocate 
    lbl = torch.zeros((nimg,nt,)+tyx, dtype=torch.float, device=device)
    
    lbl[:,0] = masks # probably do not need to store this here, but will keep it for now 
    lbl[:,1] = lbl[:,0]>0 # used to interpolate the mask, now thinking it is better to stay perfectly consistent 
    
    if nt>2:
        lbl[:,2] = bd # posisiton 2 store boundary, now returned as part of linked flow computation  
        lbl[:,3] = T # position 3 stores the distance field
        # lbl[:,3] = torch.log(lbl[:,3]+5) # try to reduce impact of large values 
        lbl[:,3][lbl[:,3]<=0] = -dist_bg # balance with boundary logits 
        
        lbl[:,-dim:] = mu*5.0 # *5 puts this in the same range as boundary logits
        lbl[:,4] = (1+lbl[:,1])/2 # position 4 stores the weighting image for weighted MSE 
        # lbl[:,4] = (1.+lbl[:,1]+lbl[:,2])/3. # position 4 stores the weighting image for weighted MSE 
        # uniform weight across cell appears to be best 
    return lbl

#Now fully converted to work for ND.
# @torch.no_grad() 

def masks_to_flows_torch(masks, affinity_graph, coords=None, dists=None, device=torch.device('cpu'), omni=True,
                         affinity_field=False, normalize=False, n_iter=None, weight=1,
                         return_flows=True, edges=None, initialize=False, verbose=False):
    """Convert ND masks to flows.

    Omnipose uses the distance field, Cellpose uses diffusion from center of mass.

    Parameters
    ----------
    masks : ND array, int
        labeled masks, 0 = background, 1,2,...,N = mask labels
    affinity_graph : ND array, bool
        links between neighboring pixels, ``(3^D, number of foreground pixels)``
    coords : tuple of arrays, optional
        coordinates of the foreground pixels, in the order of ``affinity_graph``
    dists : ND array, float, optional
        array of (nonnegative) distance field values, used to set the number of iterations
    device : torch.device, default torch.device('cpu')
        what compute hardware to use to run the code (GPU VS CPU)
    omni : bool, default True
        flag to generate Omnipose flows instead of Cellpose flows
    affinity_field : bool, default False
        experimental: use the number of links of each pixel as the scalar field
    normalize : bool, default False
        normalize the flow vectors
    n_iter : int, optional
        override number of iterations
    weight : float, default 1
        not used
    return_flows : bool, default True
        if False, return only the scalar field, as a tuple of one tensor
    edges : list of arrays, optional
        positions along each axis that links cannot cross, such as seams between concatenated images
    initialize : bool, default False
        start the solver from the distance transform of the masks
    verbose : bool, default False
        print extra information

    Returns
    -------
    T : torch.Tensor
        scalar field representing temperature distribution (Cellpose)
        or the distance field (Omnipose)
    mu : torch.Tensor
        flows in Y = mu[-2], flows in X = mu[-1].
        if masks are 3D, flows in Z or T = mu[0].
    """
    if np.any(masks):
        # the padding here is different than the padding added in masks_to_flows(); 
        # for omni, I used to reflect across the edge like a barbarian to simulate the mask extending past the edge, then crop
        # now I just use the affinity graph and force connections to the boundary!

        centers = np.array([])  
        if not omni: #do original centroid projection algrorithm
            unique_labels = fastremap.unique(masks)[1:]
            # get mask centers - replace with medoids for testing 
            centers = np.array(scipy.ndimage.center_of_mass(masks, 
                                                            labels=masks, 
                                                            index=unique_labels)).astype(int).T
                        
            # check mask center inside mask
            valid = masks[tuple(centers)] == unique_labels
            for i in np.nonzero(~valid)[0]:
                crds = np.array(np.nonzero(masks==unique_labels[i]))
                meds = np.median(crds,axis=0)
                imin = np.argmin(np.sum((crds-meds)**2,axis=0))
                centers[:,i]=crds[:,imin]
                
        # set number of iterations
        if n_iter is None:
            if omni:
                if dists is not None:
                    # omni version requires fewer iterations
                    n_iter = get_niter(dists) ##### omnipose.core.get_niter
            else:
                slices = scipy.ndimage.find_objects(masks)
                ext = np.array([[s.stop - s.start + 1 for s in slices[i-1]] for i in unique_labels])
                n_iter = 2 * (ext.sum(axis=1)).max()
            

        out = _extend_centers_torch(masks, centers, affinity_graph, coords,
                                    n_iter=n_iter, device=device, omni=omni,
                                    weight=weight, return_flows=return_flows, affinity_field=affinity_field,
                                    edges=edges, initialize=initialize, verbose=verbose)

        if return_flows:
            T, mu = out
            if normalize:
                mu = normalize_field(mu, use_torch=True, cutoff=0)
                if verbose:
                    print('normalizing field')
            return T, mu
        else:
            return out
    else:
        return torch.zeros(masks.shape), torch.zeros((masks.ndim,)+masks.shape)

    

def get_links(masks,labels,bd,connectivity=1):   # pragma: no cover
    """Generate label links based on oversegmented masks and boundary field."""
    # Helper function. Might be unecessary now with the boundary_to_affinity function, which should be better. 
    # No, I still use it for multilabel data. 
    d = labels.ndim
    coords = np.nonzero(labels)

    steps, inds, idx, fact, sign = utils.kernel_setup(d)
    neighbors = utils.get_neighbors(coords,steps,d,labels.shape)

    # determine which pixels are neighbors. Pixels that are within reach (from step list) and the same label
    # are considered neighbors. However, boundaries should not consider other boundaries neighbors. 
    # this means that the central pixel is not a boundary at the same time as the other. 

    neighbor_masks = masks[tuple(neighbors)] #extract list of label values, here mmasks are the original, non-oversegged
    neighbor_bd = bd[tuple(neighbors)] #extract list of boundary values, here the original ones 
    isneighbor = np.logical_and(neighbor_masks == neighbor_masks[idx], # must have the same label 
                                np.logical_or.reduce((
                                    # neighbor_bd != neighbor_bd[idx], # neighbor not the same as central 
                                    np.logical_and(neighbor_bd==0,neighbor_bd[idx]==0), # or the neighbor is not a boundary
                                    np.logical_and(neighbor_bd==1,neighbor_bd[idx]==0), #
                                    np.logical_and(neighbor_bd==0,neighbor_bd[idx]==1), #                                    
                                ))
                               )

    piece_masks = labels[tuple(neighbors)] #extract list of label values from overseg 
    target = np.stack([piece_masks[idx]]*9)
    
    if connectivity==2:
        links = set([(a,b) for a,b in zip(target[isneighbor],piece_masks[isneighbor])]) #2-connected by default 
    else:
        #1-connected helps to avoid links I don't want
        sub_inds = np.concatenate(inds[:2])
        links = set([(a,b) for a,b in zip(target[sub_inds][isneighbor[sub_inds]],piece_masks[sub_inds][isneighbor[sub_inds]])]) 

    return links



    
def _extend_centers_torch(masks, centers, affinity_graph, coords=None, n_iter=200,
                          device=torch.device('cpu'), omni=True,
                          weight=1, return_flows=True, affinity_field=False,
                          edges=None, initialize=False, verbose=False):
    """ runs diffusion on GPU to generate flows for training images or quality control
    PyTorch implementation is faster than jitted CPU implementation, therefore only the
    GPU optimized code is being used moving forward.

    Parameters
    -------------

    masks: int, 2D or 3D array
        labeled masks 0=NO masks; 1,2,...=mask labels
    centers: int, 2D or 3D array
        array of center coordinates [[y0,x0],[x1,y1],...] or [[t0,y0,x0],...]
    n_iter: int
        number of iterations
    device: torch device
        what compute hardware to use to run the code (GPU VS CPU)
    omni: bool
        whether to generate Omnipose field (solve Eikonal equation)
        or the Cellpose field (solve heat equation from "center")

    Returns
    -------------
    mu: float, 3D or 4D array
        flows in Y = mu[-2], flows in X = mu[-1].
        if masks are 3D, flows in Z (or T) = mu[0].
    dist: float, 2D or 3D array
        the distance field (Omnipose)
        or temperature distribution (Cellpose)
    boundaries: bool, 2D or 3D array
        binary field representing 1-connected boundary

    """
    d = masks.ndim
    shape = masks.shape
    npix = affinity_graph.shape[-1]
    steps, inds, idx, fact, sign = utils.kernel_setup(d)

    if coords is None:
        coords = np.nonzero(masks>0) # >0 to handle -1 labels at edge; do I use that anymore? check...
    else:
        coords = tuple(coords)
    # we want to index the flatened pixel list T will of shape (npix,)
    neighbors = utils.get_neighbors(coords,steps,d,shape,edges) # shape (d,3**d,npix)   
    indexes, neigh_inds, ind_matrix = utils.get_neigh_inds(tuple(neighbors),coords,shape)

    central_inds = ind_matrix[tuple(neighbors[:,idx])]
    centroid_inds = ind_matrix[tuple(centers)] if len(centers) else np.zeros(0)

    if verbose:
        print('affinity_graph',affinity_graph.shape,affinity_graph.dtype)
        print('index shape',indexes.shape)
        print('neighbors shape',neighbors.shape)
        print('neigh_inds shape',neigh_inds.shape)
        print('central_inds shape',central_inds.shape)
        print('centroid_inds shape',centroid_inds.shape)

    # previous neighbor-finding code has been replaced with affinity_graph code 
    # this is always precomputed by this stage 

    dtype = torch.float
    # T = torch.zeros(npix, dtype=dtype, device=device)
    T =  torch.ones(npix, dtype=dtype, device=device)

    d = torch.tensor(d)
    idx = torch.tensor(idx)
    fact = torch.tensor(fact, device=device, dtype=torch.float32)
    steps = torch.tensor(steps, device=device, dtype=torch.float32)
    inds = tuple([torch.tensor(i, device=device) for i in inds])
    isneigh = torch.tensor(affinity_graph,device=device,dtype=torch.bool) # isneigh shape (3**d,npix)
    neigh_inds = torch.tensor(neigh_inds,device=device)
    central_inds = torch.tensor(central_inds,device=device,dtype=torch.long)
    centroid_inds = torch.tensor(centroid_inds,device=device,dtype=torch.long)

    if affinity_field: # pragma: no cover
        # experimenting with using the connectivity graph to define the scalar field precition class
        T = torch.tensor(affinity_graph,device=device,dtype=dtype).sum(axis=0)
    else:
        if initialize and d<=3:
            T = torch.tensor(edt.edt(masks)[coords],device=device)

        if n_iter is None:
            n_iter = 50
        else:
            n_iter = int(n_iter)

    T = _iterate(T,neigh_inds,central_inds,centroid_inds,
                     idx,d,inds,fact,isneigh,n_iter,bool(omni),bool(verbose))

    ret = []
    
    if return_flows:
        # calculate gradient with contributions along cardinal, ordinal, etc. 
        # new implementation is 30x faster than an earlier version 
        n_axes = len(fact)-1
        s = [n_axes,d,isneigh.shape[-1]]
        mu_ = torch.zeros((d,)+shape,device=device,dtype=dtype)
        mu_[(Ellipsis,)+coords] = _gradient(T,d,steps,fact,inds,isneigh,neigh_inds,central_inds,s)
        if verbose:
            print('mu',mu_.shape)
        ret += [mu_] # .detach() adds a lot of time? 
    
    # put back into ND
    T_ = torch.zeros(shape,device=device,dtype=dtype)
    T_[coords] = T
    
    # put it first 
    ret = [T_]+ret
    
    return (*ret,)
