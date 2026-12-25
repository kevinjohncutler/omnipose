"""Per-crop training augmentation: random rotation, scaling, flips, and gamma changes."""
from __future__ import annotations

import mgen
from scipy.ndimage import affine_transform, gaussian_filter
import torch.nn.functional as _F

from .imports import *


# scipy boundary mode → torch grid_sample padding_mode
_SCIPY_TO_TORCH_PAD = {'constant': 'zeros', 'nearest': 'reflection', 'mirror': 'reflection'}
# Padding modes training crops are drawn from, one per crop with equal odds, used by the CPU path, the per-crop GPU
# path, and transforms/augment_gpu.py. Mirror only: cells continue across the image edge as reflections. From v1.1.0
# (2024-01-18) to 2026-12-19 this was a random choice of 'constant', 'nearest', and 'mirror'; scipy's 'nearest'
# repeats the edge pixel outward, which turns cells cut by the edge into long bars with labels
# (figures/padding_modes). Before v1.1.0 it was 'reflect' only. Add 'constant' here to also pad with zeros.
PAD_MODES = ('mirror',)


# ── Torch random helpers (hardware-agnostic; use global torch RNG) ─────────────

def _trand(*size):
    """Uniform [0, 1) scalar or array — replaces np.random.rand."""
    t = torch.rand(size if size else (1,))
    return t.item() if not size else t.numpy()


def _trandint(low, high):
    """Integer in [low, high) — replaces np.random.randint."""
    return torch.randint(low, high, (1,)).item()


def _tchoice2():
    """Binary choice {0, 1} — replaces np.random.choice([0, 1])."""
    return torch.randint(0, 2, (1,)).item()


def _tchoice2_vec(n):
    """n independent binary choices — replaces np.random.choice([0, 1], n)."""
    return torch.randint(0, 2, (n,)).numpy()


def _tbeta(alpha, beta, size):
    """Beta distribution sample — replaces np.random.beta(alpha, beta, size=dim)."""
    a = torch.full((size,), float(alpha))
    b = torch.full((size,), float(beta))
    return torch.distributions.Beta(a, b).sample().numpy()


def _ttriangular(low, mode, high, size=None):
    """Triangular distribution via inverse CDF — replaces np.random.triangular.

    Works for scalars (size=None → returns float) and arrays (size=int → returns ndarray).
    """
    n = 1 if size is None else (size if isinstance(size, int) else size[0])
    u = torch.rand(n)
    fc = (mode - low) / (high - low)
    left  = low  + torch.sqrt(torch.clamp(u          * (high - low) * (mode - low), min=0.0))
    right = high - torch.sqrt(torch.clamp((1.0 - u)  * (high - low) * (high - mode), min=0.0))
    result = torch.where(u < fc, left, right)
    if size is None:
        return result.item()
    return result.numpy()


def _tnormal(sigma, size):
    """Gaussian noise array — replaces np.random.normal(0, sigma, size)."""
    return (torch.randn(size) * sigma).numpy()


def _tuniform(low, high):
    """Uniform [low, high) scalar — replaces np.random.uniform(low, high)."""
    return (low + (high - low) * torch.rand(1)).item()



# Cache for _build_grid_nd: (tyx, device_str) → out_coords (dim, npix)
_grid_coords_cache: dict = {}
# Cache for _mode_filter_gpu: conv kernel keyed by (ndim, device_str)
_mode_kernel_cache: dict = {}
# Cache for border indices GPU tensors: (tyx, device_str) → LongTensor
_border_inds_cache: dict = {}
# Cache for border bool mask tensors: (tyx, device_str) → (*tyx) bool
_border_mask_cache: dict = {}
# Cache for Gaussian blur kernels: (rounded_sigma, ndim, device_str) → kernel
_blur_kernel_cache: dict = {}

from ocdkit.utils.gpu import supports_grid3d as _supports_grid3d
from ..core import affinity_warp as _aw      # graph route (reach= arguments below); see that module


def _build_grid_nd(M_inv, offset, s_in, tyx, device, origin=None):
    """Build a (1, *tyx, dim) sampling grid for F.grid_sample (2D or 3D).

    Converts scipy affine_transform params (M_inv dim×dim, offset dim-vec) to
    PyTorch normalized coords in [-1, 1].

    scipy: in_coords = M_inv @ out_coords + offset
    PyTorch convention: last dim lists normalized coords in reverse spatial order
    (x_W, x_H) for 2D or (x_W, x_H, x_D) for 3D.

    ``origin`` (optional, one integer per axis) is the corner of a sub-window of
    the source array: coordinates are computed in full-array pixels and then
    shifted into the window, whose shape is ``s_in``. See ``_crop_window``.

    The output-pixel coordinate grid is cached per (tyx, device).
    """
    dim = len(tyx)

    key = (tyx, str(device))
    if key not in _grid_coords_cache:
        ranges = [torch.arange(int(t), dtype=torch.float32, device=device) for t in tyx]
        grids = torch.meshgrid(*ranges, indexing='ij')          # each (*tyx)
        _grid_coords_cache[key] = torch.stack([g.reshape(-1) for g in grids])  # (dim, npix)
    out_coords = _grid_coords_cache[key]                        # (dim, npix)

    # One host-to-device copy for all the small per-sample parameters.
    origin = np.zeros(dim) if origin is None else np.asarray(origin, dtype=np.float64)
    norms = [max(int(s_in[i]) - 1, 1) for i in range(-dim, 0)]
    params = _to_dev(np.concatenate([np.asarray(M_inv, dtype=np.float64).ravel(),
                                     np.asarray(offset, dtype=np.float64).ravel(),
                                     origin, norms]).astype(np.float32), device)
    M_t = params[:dim * dim].view(dim, dim)                                 # (dim, dim)
    off_t = params[dim * dim:dim * dim + dim]                               # (dim,)
    org_t = params[dim * dim + dim:dim * dim + 2 * dim]
    norms = params[dim * dim + 2 * dim:]

    # element by element, not a matrix product: TF32 (matmul precision "high") would cost up to 0.06 px
    in_coords = sum(M_t[:, k:k + 1] * out_coords[k:k + 1] for k in range(M_t.shape[1])) + off_t.unsqueeze(1)   # (dim, npix)
    in_coords = in_coords - org_t.unsqueeze(1)                         # into the window

    # Normalize each spatial dim to [-1, 1]
    norm_coords = 2.0 * in_coords / norms.unsqueeze(1) - 1.0          # (dim, npix)

    # PyTorch grid_sample wants last dim in reverse spatial order: (x_last, ..., x_first)
    norm_coords_rev = norm_coords.flip(0).T.reshape(*tyx, dim)         # (*tyx, dim)
    return norm_coords_rev.unsqueeze(0)                                 # (1, *tyx, dim)


# PyTorch conv dispatch — only 2D and 3D are supported by the framework.
_CONV_ND = {2: _F.conv2d, 3: _F.conv3d}


def _nd_kernel(k1d, ndim):
    """Outer-product of a 1D kernel into an ND kernel with (1, 1, *spatial) shape."""
    k = k1d
    for _ in range(ndim - 1):
        k = k.unsqueeze(-1) * k1d
    return k.view(1, 1, *k.shape)


def _mode_filter_gpu(lbl_t, uniq=None, inv=None):
    """GPU mode filter for ND label tensors (2D or 3D).

    Replaces each foreground pixel with the modal label in its 3^ndim
    neighborhood via per-label convolution voting. Cached per (ndim, device).

    Votes are taken only over the labels present (``uniq``, sorted, with
    ``inv`` the index of each pixel's label in it), not over every integer up
    to the largest label: same result, including ties (lowest label wins in
    both), with far less memory and compute when label numbers are sparse.
    Pass ``uniq``/``inv`` from an earlier ``torch.unique`` to reuse it.
    """
    device = lbl_t.device
    ndim = lbl_t.ndim
    conv = _CONV_ND[ndim]

    key = (ndim, str(device))
    if key not in _mode_kernel_cache:
        _mode_kernel_cache[key] = torch.ones(1, 1, *([3] * ndim), dtype=torch.float32, device=device)
    kernel = _mode_kernel_cache[key]

    if uniq is None:
        uniq, inv = torch.unique(lbl_t.long(), sorted=True, return_inverse=True)
    nlab = uniq.numel()
    if nlab <= 1:   # all one value: the filter cannot change anything
        return lbl_t

    slots = torch.arange(nlab, device=device, dtype=inv.dtype)
    masks = (inv.unsqueeze(0) == slots.view(-1, *([1] * ndim))).float()
    counts = conv(masks.unsqueeze(1), kernel, padding=1).squeeze(1)
    mode_map = uniq[counts.argmax(dim=0)].float()

    # Match CPU mode_filter: if mode vote is background but pixel was
    # foreground, keep the original label (prevents corner erosion).
    fg = lbl_t > 0
    mode_or_orig = torch.where(mode_map > 0, mode_map, lbl_t)
    return torch.where(fg, mode_or_orig, lbl_t)


def _mode_filter_batched(lbl):
    """``_mode_filter_gpu`` for a batch of label images ``(B, *spatial)``, in one pass.

    Same result as filtering each image separately: each pixel votes over its
    3^ndim neighborhood (out-of-bounds neighbors do not vote), the most frequent
    label wins, ties go to the lowest label, and a background win keeps the
    original label. Computed from the sorted neighborhood (run lengths) instead
    of a one-hot convolution, so it needs no ``unique`` and no host sync.
    """
    import itertools
    B, *sp = lbl.shape
    d = len(sp)
    L = lbl.to(torch.int32)
    P = _F.pad(L, [1, 1] * d, value=-1)                                   # -1 = outside
    neigh = torch.stack([P[(slice(None),) + tuple(slice(o, o + s) for o, s in zip(off, sp))]
                         for off in itertools.product(range(3), repeat=d)], 1)    # (B, K, *sp)
    s = neigh.sort(dim=1).values
    del neigh
    K = s.shape[1]
    kidx = torch.arange(K, device=s.device, dtype=torch.int32).view(1, K, *([1] * d))
    diff = s[:, 1:] != s[:, :-1]
    ones = torch.ones_like(s[:, :1], dtype=torch.bool)
    first = torch.where(torch.cat([ones, diff], 1), kidx, torch.zeros_like(kidx)).cummax(1).values
    last = torch.where(torch.cat([diff, ones], 1), kidx, torch.full_like(kidx, K)).flip(1).cummin(1).values.flip(1)
    count = torch.where(s >= 0, last - first + 1, torch.full_like(s, -1))
    mode = s.gather(1, count.argmax(1, keepdim=True)).squeeze(1)          # first max = lowest label
    mode_or_orig = torch.where(mode > 0, mode, L)
    return torch.where(L > 0, mode_or_orig, L).to(lbl.dtype)


def _gaussian_blur_gpu(img_t, sigma):
    """ND Gaussian blur matching ``scipy.ndimage.gaussian_filter(truncate=4)``.

    Kernel is cached by (quantized sigma, ndim, device).
    """
    if sigma <= 0:
        return img_t
    device = img_t.device
    ndim = img_t.ndim
    conv = _CONV_ND[ndim]

    sigma_q = round(float(sigma), 2)
    if sigma_q <= 0:
        return img_t
    key = (sigma_q, ndim, str(device))
    if key not in _blur_kernel_cache:
        radius = int(4.0 * sigma_q + 0.5)
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        k1d = torch.exp(-0.5 * (x / sigma_q) ** 2)
        k1d /= k1d.sum()
        _blur_kernel_cache[key] = _nd_kernel(k1d, ndim)
    kernel = _blur_kernel_cache[key]

    pad = kernel.shape[-1] // 2
    inp = img_t.unsqueeze(0).unsqueeze(0)
    # Mirror-pad boundaries (torch 'reflect' = scipy 'mirror' = whole-sample symmetric).
    # scipy's default gaussian_filter uses 'reflect' (half-sample symmetric) which has no
    # torch equivalent, but the difference is negligible for augmentation purposes.
    pad_sizes = [pad, pad] * ndim
    inp = _F.pad(inp, pad_sizes, mode='reflect')
    return conv(inp, kernel, padding=0).squeeze(0).squeeze(0)

def _to_dev(a, device):
    """numpy -> device tensor. On CUDA the copy goes through pinned memory and is
    asynchronous, so it does not stall the host until the GPU catches up (a
    pageable copy does). The caching host allocator keeps the staging block
    alive until the copy completes."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    if getattr(device, 'type', str(device)) == 'cuda':
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def _labels_to_dev(lbl, device):
    """Upload an integer label array in its own dtype and convert to float32 on
    the device (exact for labels below 2^24, as ``astype(np.float32)`` is)."""
    if lbl.dtype == np.uint16:       # limited uint16 support in torch: send the bits as int16
        return (_to_dev(lbl.view(np.int16), device).to(torch.int32) & 0xFFFF).float()
    if lbl.dtype in (np.uint32, np.uint64):
        lbl = lbl.astype(np.int64)
    return _to_dev(lbl, device).float()


def augment_stats(img, Y=None):
    """Per-image constants used by every crop of ``img``: computed once, then reused.

    ``img`` is ``(nchan, *spatial)``. The values are exactly what the augmentation
    would otherwise recompute from the full image for every sample: per-channel
    min and max (for the [0, 1] rescale), whether the label image has any
    foreground, and (lazily, see ``_stat_nv``) the number of distinct intensity
    values per channel.
    """
    nch = img.shape[0]
    return {
        'fg': bool(np.any(Y)) if Y is not None else False,
        'mn': [np.amin(img[k]) for k in range(nch)],
        'mx': [np.amax(img[k]) for k in range(nch)],
        'nv': [None] * nch,
    }


def _graph_diam(st, Y, scale):
    """Mean object diameter for the illumination noise scale on the graph route, where no warped labels exist: the whole
    image's diameter (computed once, kept in the per-image stats) times the crop's mean scale."""
    if st.get('diam') is None:
        st['diam'] = float(diameters(Y)) if np.any(Y) else 0.5
    return 2 * st['diam'] * float(np.mean(scale))


def _stat_nv(img, k, st):
    """Number of distinct values in channel ``k`` (cached in ``st``)."""
    if st['nv'][k] is None:
        if np.issubdtype(img[k].dtype, np.integer):
            st['nv'][k] = len(fastremap.unique(img[k]))
        else:
            st['nv'][k] = len(np.unique(img[k]))
    return st['nv'][k]


# Set False to sample the full source array (as before the window was added).
# The only effect is float32 rounding in the interpolation coordinates: with the
# window they are relative to a smaller array, so slightly more precise.
USE_CROP_WINDOW = True

# Batches at least this large test blank crops optimistically (one sync per batch,
# RNG rewind on a blank); smaller ones test each crop as it is drawn.
OPTIMISTIC_MIN_BATCH = 8


def _crop_window(M_inv, offset, s_in, tyx, mode):
    """Smallest sub-window of the source that a crop's sampling grid can touch.

    Returns ``(slices, origin, shape)``. Sampling the window (with coordinates
    shifted by ``origin``) gives the same result as sampling the full array:
    the window covers every pixel bilinear or nearest interpolation reads, it
    keeps the array edge wherever the grid leaves the array (so zero padding is
    unchanged), and for reflection padding it also covers the reflected
    coordinates. Axes where that cannot be guaranteed use the full extent.
    """
    dim = len(tyx)
    if not USE_CROP_WINDOW:
        return tuple(slice(0, int(s)) for s in s_in[-dim:]), [0] * dim, tuple(int(s) for s in s_in[-dim:])
    corners = np.stack(np.meshgrid(*[[0.0, t - 1.0] for t in tyx], indexing='ij'), -1).reshape(-1, dim)
    pts = corners @ np.asarray(M_inv, dtype=np.float64).T + np.asarray(offset, dtype=np.float64)
    lo, hi = pts.min(0), pts.max(0)
    reflect = _SCIPY_TO_TORCH_PAD[mode] == 'reflection'
    slices, origin, shape = [], [], []
    for i in range(dim):
        S = int(s_in[i])
        a, b = int(np.floor(lo[i])) - 1, int(np.ceil(hi[i])) + 1      # 1 px margin each side
        if reflect:
            if lo[i] < -(S - 1) + 2 or hi[i] > 2 * (S - 1) - 2:          # would reflect twice
                a, b = 0, S - 1
            else:
                if lo[i] < 0:
                    b = max(b, int(np.ceil(-lo[i])) + 1)
                if hi[i] > S - 1:
                    a = min(a, int(np.floor(2 * (S - 1) - hi[i])) - 1)
        a, b = max(a, 0), min(b, S - 1)
        if b < a:                                   # grid entirely outside the array
            a, b = 0, S - 1
        if b - a < 1 and S > 1:                     # keep at least 2 px (normalization)
            a, b = (b - 1, b) if b > 0 else (0, 1)
        slices.append(slice(a, b + 1))
        origin.append(a)
        shape.append(b - a + 1)
    return tuple(slices), origin, tuple(shape)


def _normalize99_tails(Y, lower, upper):
    """``normalize99(Y, lower=lower, upper=upper)`` for a torch tensor, bit for bit,
    without sorting the whole tensor.

    ``torch.quantile`` sorts all N values; the augmentation only asks for
    percentiles within 0.1 of each end, so the needed order statistics come
    from two small ``topk`` calls. Ranks, weights, and the final lerp follow
    ``torch.quantile``'s linear interpolation exactly.
    """
    flat = Y.reshape(-1)
    n = flat.numel()
    q = torch.tensor(np.array([lower, upper]) / 100, dtype=Y.dtype)     # as normalize99 builds it
    ranks = q.double() * (n - 1)            # torch.quantile forms ranks in double precision
    below = ranks.long()
    above = torch.ceil(ranks).long()
    weights = _to_dev((ranks - below).to(Y.dtype).numpy(), Y.device)   # async, no host stall
    bl, ba = int(below[0]), int(above[0])
    ub, ua = int(below[1]), int(above[1])
    small = torch.topk(flat, ba + 1, largest=False, sorted=True).values      # ascending
    large = torch.topk(flat, n - ub, largest=True, sorted=True).values       # descending
    v_below = torch.stack([small[bl], large[n - 1 - ub]])
    v_above = torch.stack([small[ba], large[n - 1 - ua]])
    lower_val, upper_val = torch.lerp(v_below, v_above, weights)
    return torch.clip(safe_divide(Y - lower_val, upper_val - lower_val), 0, 1)


from opensimplex import OpenSimplex

# opensimplex supports 2D-4D; map dim → method name
_SIMPLEX_NOISE = {2: 'noise2array', 3: 'noise3array', 4: 'noise4array'}


def rotate(V, theta, order=1, output_shape=None, center=None):
    dim = V.ndim
    v1 = np.array([0] * (dim - 1) + [1])
    v2 = np.array([0] * (dim - 2) + [1, 0])

    s_in = V.shape
    s_out = s_in if output_shape is None else output_shape
    M = mgen.rotation_from_angle_and_plane(np.pi / 2 - theta, v2, v1)
    if center is None:
        c_in = 0.5 * np.array(s_in)
    else:
        c_in = center
    c_out = 0.5 * np.array(s_out)
    offset = c_in - np.dot(np.linalg.inv(M), c_out)
    V_rot = affine_transform(V, np.linalg.inv(M), offset=offset, order=order, output_shape=output_shape)
    return V_rot


from .imports import mode_filter


# Omnipose has special training settings. Loss function and augmentation.
# Spacetime segmentation: augmentations need to treat time differently
# Need to assume a particular axis is the temporal axis; most convenient is tyx.
def random_rotate_and_resize(X, Y=None, scale_range=1., gamma_range=[.75, 2.5], tyx=(224, 224),
                             do_flip=True, rescale_factor=None, inds=None, nchan=1, allow_blank_masks=False,
                             return_meta=False, device=None, stats=None, reach=None, reach_K=3, reach_interp="vote"):

    """Augmentation by random rotation and resizing.

    Graph route: with ``reach`` (one reach-word array per image, ``affinity_warp.build_reach``; 2D), the labels are not
    warped. ``labels`` in the result is then an ``affinity_warp.GraphSources`` batch instead of a label array.

    X and Y are lists or arrays of length nimg.

    Parameters
    ----------
    X : list of ND arrays, float
        list of image arrays of size [nchan x Ly x Lx] or [nchan x Lt x Ly x Lx]
    Y : list of ND arrays, optional
        list of label arrays of size [Ly x Lx] or [Lt x Ly x Lx], always nearest-neighbor interpolated.
    scale_range : float, default 1.
        Range of resizing of images for augmentation. Each axis is resized by
        a beta-distributed factor between 1/scale_range and scale_range with mean 1
    gamma_range : list of float, default [.75, 2.5]
        images are gamma-adjusted im**gamma for gamma in [low,high]
    tyx : tuple of int, default (224, 224)
        size of transformed images to return, e.g. (Ly,Lx) or (Lt,Ly,Lx)
    do_flip : bool, default True
        whether or not to flip images at random
    rescale_factor : float, array, or list, optional
        how much to resize images by before performing augmentations
    inds : list of int, optional
        image indices (for debugging)
    nchan : int, default 1
        number of channels the images have
    allow_blank_masks : bool, default False
        if False, a crop whose labels are all one value is drawn again
    return_meta : bool, default False
        also return the parameters drawn for each image
    device : torch.device, optional
        run the augmentation on this device and return tensors; NumPy arrays on the CPU when None
    stats : list of dict, optional
        per-image constants from ``augment_stats(X[n], Y[n])``, one per image.
        Pass them (e.g. cached by the dataset) so whole-image reductions are
        not repeated for every crop; computed on the fly when omitted.
    reach : list of ND arrays, optional
        graph route: one ``affinity_warp.build_reach`` array per image
    reach_K : int, default 3
        graph route: the reach window that ``reach`` was made with
    reach_interp : str, default "vote"
        graph route: how the graph is resampled, ``"vote"`` or ``"nearest"``

    Returns
    -------
    result : Result
        Named result that also unpacks as four values:

        - ``images``: the transformed images, [nimg x nchan x tyx]
        - ``labels``: the transformed labels, [nimg x tyx] (graph route: an ``affinity_warp.GraphSources`` batch)
        - ``scale``: float, the mean factor by which the images were resized
        - ``meta``: None, or with return_meta=True a list with one entry per image
    """
    dist_bg = 5
    dim = len(tyx)

    nimg = len(X)
    scale = np.zeros((nimg, dim), np.float32)

    # Fall back to CPU if the device doesn't support 3D grid_sample.
    use_torch = (device is not None) and (dim <= 2 or _supports_grid3d(device))

    if not use_torch:
        imgi = np.zeros((nimg, nchan) + tyx, np.float32)
        lbl  = np.zeros((nimg,) + tyx, np.float32)

    v1 = [0] * (dim - 1) + [1]
    v2 = [0] * (dim - 2) + [1, 0]

    if rescale_factor is None:
        rescale = np.ones(nimg, np.float32)
    elif np.isscalar(rescale_factor):
        rescale = np.ones(nimg, np.float32) * rescale_factor
    else:
        rescale = np.array(rescale_factor)

    meta_list = [] if return_meta else None
    imgi_list = [] if use_torch else None
    lbl_list  = [] if use_torch else None
    src_list = []      # graph route, host path: per-crop (Rp, yp, xp)

    def _one(n, check_blank=True):
        # Neither path writes into the source arrays, so no defensive copy.
        return random_crop_warp(
            X[n], None if Y is None else Y[n], tyx, v1, v2, nchan, rescale[n],
            scale_range, gamma_range, do_flip, None if inds is None else inds[n],
            allow_blank_masks=allow_blank_masks, device=device,
            _defer_batch_aug=use_torch, stats=None if stats is None else stats[n],
            _check_blank=check_blank, reach=None if reach is None else reach[n], reach_K=reach_K, reach_interp=reach_interp,
        )

    if return_meta:
        for n in range(nimg):
            imgi_n, lbl_n, scale[n], meta = random_crop_warp(
                X[n], None if Y is None else Y[n], tyx, v1, v2, nchan, rescale[n],
                scale_range, gamma_range, do_flip, None if inds is None else inds[n],
                allow_blank_masks=allow_blank_masks,
                return_meta=True, device=device, stats=None if stats is None else stats[n],
                reach=None if reach is None else reach[n], reach_K=reach_K, reach_interp=reach_interp,
            )
            meta_list.append(meta)
            if use_torch:
                imgi_list.append(imgi_n)
                lbl_list.append(lbl_n)
            else:
                imgi[n] = imgi_n
                if reach is None: lbl[n] = lbl_n        # LABEL-ROUTE
                else: src_list.append(lbl_n)
    else:
        # A blank crop is redrawn, which consumes random numbers, so normally every
        # crop's blank test must finish (a host sync) before the next crop's draws.
        # For larger batches the test is optimistic instead: all crops are drawn,
        # tested together with one sync, and if crop j was blank the CPU RNG is
        # rewound to just before crop j, which is then redone the ordinary way.
        # The random stream, and so every crop, is the same as the sequential path.
        optimistic = (use_torch and Y is not None and not allow_blank_masks
                      and nimg >= OPTIMISTIC_MIN_BATCH)
        outs = [None] * nimg
        n = 0
        while n < nimg:
            if not optimistic:
                outs[n] = _one(n)
                n += 1
                continue
            states, pend = [], []
            for m in range(n, nimg):
                states.append(torch.random.get_rng_state())
                pend.append(_one(m, check_blank=False))
            blank = torch.stack([p[1][2] for p in pend]).cpu().tolist()
            nok = blank.index(True) if any(blank) else len(pend)
            outs[n:n + nok] = pend[:nok]
            if nok == len(pend):
                break
            j = n + nok
            torch.random.set_rng_state(states[nok])
            outs[j] = _one(j)          # sequential path handles the redraws
            n = j + 1
        for n, (imgi_n, lbl_n, sc) in enumerate(outs):
            scale[n] = sc
            if use_torch:
                imgi_list.append(imgi_n)
                lbl_list.append(lbl_n[:2])
            else:
                imgi[n] = imgi_n
                if reach is None: lbl[n] = lbl_n        # LABEL-ROUTE
                else: src_list.append(lbl_n)

    if use_torch:
        imgi_t = torch.stack(imgi_list)   # (N, C, H, W)
        if reach is not None:
            # graph route: per-crop sources, nothing to filter. (The deferred path wraps each as (sources, done, blank).)
            lbl_t = _aw.GraphSources.stack([t[0] if isinstance(t[1], bool) else t for t in lbl_list], reach_K)
        elif lbl_list and isinstance(lbl_list[0], tuple):      # LABEL-ROUTE (this branch and the else below)
            # Deferred path: run the mode filter once for every crop not yet filtered.
            done = [f for _, f in lbl_list]
            lbl_t = torch.stack([t for t, _ in lbl_list])    # (N, H, W)
            todo = [n for n, f in enumerate(done) if not f]
            if todo:
                lbl_t[todo] = _mode_filter_batched(lbl_t[todo])
        else:
            lbl_t = torch.stack(lbl_list)    # (N, H, W)

        # ── Batch-level augmentations (only for non-meta deferred path) ─────────
        if not return_meta:
            N, C = imgi_t.shape[:2]
            nc = N * C
            trailing = [1] * dim   # (1,) × dim for broadcasting over spatial dims

            # Gamma — drawn FIRST to maintain the same CPU-RNG position as before
            # (extra noise/S&P draws below must not shift the gamma sequence).
            gammas_flat = _ttriangular(gamma_range[0], 1, gamma_range[1], size=nc)
            gammas_NC = torch.tensor(
                gammas_flat, dtype=torch.float32, device=device
            ).view(N, C, *trailing)
            imgi_t = imgi_t.clamp(min=0).pow(gammas_NC)

            # [3] Noise — one batched draw beats N*C per-channel draws.
            noise_aug = torch.from_numpy(_tchoice2_vec(nc).reshape(N, C)).to(device)
            noise_vars = torch.tensor(
                _ttriangular(1e-8, 1e-8, 1e-2, size=nc), dtype=torch.float32
            ).view(N, C, *trailing).to(device).sqrt()
            noise = torch.randn(*imgi_t.shape, device=device) * noise_vars
            imgi_t = torch.where(noise_aug.view(N, C, *trailing).bool(),
                                 (imgi_t + imgi_t * noise).clamp(0, 1), imgi_t)

            # [6] S&P — one batched draw beats N*C per-channel draws.
            sp_aug = torch.from_numpy(_tchoice2_vec(nc).reshape(N, C)).to(device)
            sp_mask = (torch.rand(*imgi_t.shape, device=device) < 0.001) & sp_aug.view(N, C, *trailing).bool()
            sp_vals = torch.randint(0, 2, imgi_t.shape, device=device).float()
            imgi_t = torch.where(sp_mask, sp_vals, imgi_t)

        imgi = imgi_t
        lbl  = lbl_t
    elif reach is not None:
        lbl = _aw.GraphSources.stack(src_list, reach_K)

    return Result(images=imgi, labels=lbl, scale=np.mean(scale),
                  meta=meta_list)


def random_crop_warp(img, Y, tyx, v1, v2, nchan, rescale_factor, scale_range, gamma_range, do_flip, ind,
                     do_labels=True, depth=0, augment=True, allow_blank_masks=False, return_meta=False,
                     device=None, _defer_batch_aug=False, stats=None, _check_blank=True, reach=None, reach_K=3, reach_interp="vote"):
    """Sub-function of `random_rotate_and_resize()` for one image.

    Crops again until the crop is not blank, then applies augmentations.

    Graph route: with ``reach`` (this image's reach words, ``affinity_warp.build_reach``) the labels are not warped. The crop's
    graph sources ``(Rp, yp, xp)`` are returned in the label slot, read with the same grid, padding mode, and flips.

    When ``device`` is a GPU torch.device, all heavy compute (affine warp, mode filter,
    intensity ops, flips) runs on the GPU for both 2D and 3D data.  All numpy.random draws
    are preserved in identical order regardless of which path is used, so results are
    reproducible when seeded.

    Returns numpy arrays when device is None/CPU, torch tensors on ``device`` otherwise.

    On the GPU path only the sub-window of the source that the crop can touch is
    rescaled and uploaded (``_crop_window``), and whole-image constants come from
    ``stats`` (``augment_stats``) instead of being recomputed per crop. The random
    draws, their order, and the resulting crops are unchanged.
    """
    dim = len(tyx)
    # Fall back to CPU if the device doesn't support 3D grid_sample.
    use_torch = (device is not None) and (dim <= 2 or _supports_grid3d(device))
    st = stats if stats is not None else augment_stats(img, Y)

    if depth > 100:
        raise ValueError(
            f"Sparse or over-dense image detected: {depth} random crops of {tyx} pixels had no cells, or nothing but one "
            f"cell. Training image (counted from 0): {ind}, shape {img.shape}, rescale_factor {rescale_factor}. Check its "
            "labels, use larger crops (tyx), or train on such crops too with allow_blank_masks=True (--allow_blank_masks)."
        )
    if depth > 200:
        raise ValueError(
            "Recursion depth exceeded. Check that your images contain cells and "
            f"background within a typical crop. Failed index is: {ind}."
        )

    numpx = np.prod(tyx)
    if Y is not None:
        labels = Y if use_torch else Y.copy()   # GPU path only reads a window of it

        eps = 1e-8
        mean_target = 1.0
        a = 1.0 / (scale_range + eps)
        b = scale_range + eps

        alpha = 1
        m = (mean_target - a) / (b - a)
        beta = alpha * (1.0 - m) / m
        if use_torch:
            scale = a + (b - a) * _tbeta(alpha, beta, size=dim)
        else:
            scale = a + (b - a) * np.random.beta(alpha, beta, size=dim)

        if rescale_factor is not None:
            scale *= 1. / rescale_factor
    else:
        scale = 1

    s = img.shape[-dim:]

    if use_torch:
        theta = _trand() * np.pi * 2
    else:
        theta = np.random.rand() * np.pi * 2

    rot = mgen.rotation_from_angle_and_plane(-theta, v2, v1)
    M_inv = np.diag(1. / scale).dot(rot.T)

    axes = range(dim)
    s = img.shape[-dim:]
    if use_torch:
        rt = _trand(dim) - 0.5
    else:
        rt = np.random.rand(dim,) - .5
    dxy = [rt[a] * (np.maximum(0, s[a] - tyx[a])) for a in axes]

    c_in = 0.5 * np.array(s) + dxy
    c_out = 0.5 * np.array(tyx)
    offset = c_in - np.dot(M_inv, c_out)

    if use_torch:
        mode = PAD_MODES[torch.randint(0, len(PAD_MODES), (1,)).item()]
    else:
        mode = str(np.random.choice(PAD_MODES))

    # ── Warp label ────────────────────────────────────────────────────────
    if use_torch:
        # Only the part of the source this crop can read is uploaded.
        win, origin, s_win = _crop_window(M_inv, offset, s, tyx, mode)
        grid = _build_grid_nd(M_inv, offset, s_win, tyx, device, origin=origin)
        padding_mode = _SCIPY_TO_TORCH_PAD[mode]
        src_t = None
        if reach is not None:
            # graph route: which source pixel each output pixel samples, and that pixel's reach word
            src_t = _aw.crop_sources_torch(_to_dev(reach[(slice(None),) + win], device), grid, padding_mode, K=reach_K, interp=reach_interp)
            lbl_t = _aw.blank_proxy(src_t)                         # stands in for the labels in the blank test only
        else:   # LABEL-ROUTE
            lbl_t = _labels_to_dev(labels[win], device).unsqueeze(0).unsqueeze(0)
            # Use nearest for label warp; fall back to bilinear+round if nearest is unsupported.
            lbl_interp = 'nearest' if (dim <= 2 or _supports_grid3d(device, mode='nearest')) else 'bilinear'
            lbl_t = _F.grid_sample(lbl_t, grid, mode=lbl_interp,
                                   padding_mode=padding_mode, align_corners=True)
            lbl_t = lbl_t.squeeze(0).squeeze(0)                    # (*tyx) float
            if lbl_interp == 'bilinear':
                lbl_t = lbl_t.round()  # restore integer label values
        # Blank-mask check via GPU scalar compare (avoids full H×W CPU transfer).
        # With _check_blank=False the caller tests many crops with one sync.
        blank_t = None
        if not _check_blank:
            blank_t = lbl_t.max() == lbl_t.min()
        elif not allow_blank_masks and (lbl_t.max() == lbl_t.min()).item():
            return random_crop_warp(
                img, Y, tyx, v1, v2, nchan, rescale_factor, scale_range,
                gamma_range, do_flip, ind, do_labels, depth=depth + 1,
                augment=augment, allow_blank_masks=allow_blank_masks,
                return_meta=return_meta, device=device, _defer_batch_aug=_defer_batch_aug,
                stats=st, reach=reach, reach_K=reach_K, reach_interp=reach_interp,
            )
        # When called from random_rotate_and_resize the mode filter runs once for the
        # whole batch at the end (it commutes with the flips below); it is applied
        # here only if something needs the filtered labels first.
        lbl_filtered = [(not _defer_batch_aug) or src_t is not None]
        if lbl_filtered[0] and src_t is None:      # LABEL-ROUTE: the graph route has no mode filter
            lbl_t = _mode_filter_gpu(lbl_t)
        # numpy lbl is only needed for diameters() in OpenSimplex illumination; compute lazily.
        _lbl_np = [None]

        def _get_lbl_np():
            nonlocal lbl_t
            if not lbl_filtered[0]:
                lbl_t = _mode_filter_batched(lbl_t[None])[0]
                lbl_filtered[0] = True
            if _lbl_np[0] is None:
                _lbl_np[0] = lbl_t.cpu().numpy().astype(np.int32)
            return _lbl_np[0]

    else:
        grid = None
        src_np = None
        if reach is not None:      # graph route, host path
            src_np = _aw.crop_sources_numpy(reach, M_inv, tyx, offset, mode, K=reach_K, interp=reach_interp)
            lbl = _aw.blank_proxy(src_np)                          # stands in for the labels in the blank test only
        else:   # LABEL-ROUTE
            lbl = do_warp(labels, M_inv, tyx, offset=offset, order=0, mode=mode)
        # ── Blank-mask retry ─────────────────────────────────────────────
        if len(fastremap.unique(lbl)) < 2 and not allow_blank_masks:
            return random_crop_warp(
                img, Y, tyx, v1, v2, nchan, rescale_factor, scale_range,
                gamma_range, do_flip, ind, do_labels, depth=depth + 1,
                augment=augment, allow_blank_masks=allow_blank_masks,
                return_meta=return_meta, device=device, _defer_batch_aug=_defer_batch_aug,
                stats=st, reach=reach, reach_K=reach_K, reach_interp=reach_interp,
            )
        if src_np is None:      # LABEL-ROUTE: the graph route has no mode filter
            lbl = mode_filter(lbl)

    # ── Warp + augment each channel ────────────────────────────────────────
    if use_torch:
        # Use original label to determine foreground — avoids GPU sync.
        # (Equivalent for typical crops; blank warps handled by the retry above.)
        has_foreground = st['fg'] if Y is not None else False

        # Draw aug choices BEFORE arr_stack so we can skip nv when not needed.
        all_aug = _tchoice2_vec(8 * nchan).reshape(nchan, 8)  # (C, 8)

        # Rescale the window of every channel on CPU (with the whole-image min/max,
        # so values are identical to rescaling the full image), then warp all
        # channels with one grid_sample call.
        if has_foreground and img.dtype == np.float32:
            # float32 rescale on the device: the same IEEE float32 operations as
            # ocdkit.rescale / safe_divide on the CPU, so the values are identical.
            raw = _to_dev(img[(slice(None),) + win], device)                              # (C,*s_win)
            mnmx = _to_dev(np.array([st['mn'], st['mx']], dtype=np.float32), device)
            mn = mnmx[0].view(-1, *([1] * dim))
            mx = mnmx[1].view(-1, *([1] * dim))
            den = mx - mn
            ok = (den > 0) & torch.isfinite(den)
            arr_t = torch.where(ok, (raw - mn) / torch.where(ok, den, torch.ones_like(den)),
                                torch.zeros_like(raw)).unsqueeze(1)                       # (C,1,*s_win)
        else:
            arr_stack = np.empty((nchan,) + tuple(s_win), dtype=np.float32)
            for k in range(nchan):
                src = img[k][win]
                if has_foreground:
                    arr_stack[k] = rescale(src, floor=st['mn'][k], ceiling=st['mx'][k])
                else:
                    # Rare path: no foreground — need nv for special low-bit scaling.
                    nv = _stat_nv(img, k, st)
                    maxv = np.iinfo(img[k].dtype).max if np.issubdtype(img[k].dtype, np.integer) else 1.0
                    a = src.astype(np.float32) / maxv
                    if nv < maxv // 100 and np.float32(st['mx'][k]) / maxv == 1.0:
                        a = a * ((nv / maxv) * 10)
                    arr_stack[k] = a
            arr_t = _to_dev(arr_stack, device).unsqueeze(1)                                  # (C,1,*s_win)

        # One batched grid_sample for all channels — replaces C separate calls.
        grid_C = grid.expand(nchan, *grid.shape[1:])                                      # (C,*tyx,dim)
        imgi_t = _F.grid_sample(arr_t, grid_C, mode='bilinear',
                                padding_mode=padding_mode, align_corners=True).squeeze(1)  # (C,*tyx)

        # Collect per-channel gammas; apply vectorised after the loop.
        gammas = []

        # Pre-compute border index tensor (cached).
        _border_inds_np = None

        for k in range(nchan):
            aug_choices = all_aug[k]

            if augment:
                # [1] Gaussian blur
                if aug_choices[1]:
                    sigma = _tuniform(0, np.sqrt(2))
                    imgi_t[k] = _gaussian_blur_gpu(imgi_t[k], sigma)

                # [2] Contrast clipping
                if aug_choices[2] and has_foreground:
                    dp = .1
                    dpct = _ttriangular(0, 0, dp, size=2)
                    imgi_t[k] = _normalize99_tails(imgi_t[k], upper=100 - dpct[0], lower=dpct[1])

                # [0] Illumination field (OpenSimplex supports 2D-4D)
                if aug_choices[0] and has_foreground:
                    use_simplex = not aug_choices[7] and dim in _SIMPLEX_NOISE
                    if not use_simplex:
                        axis = _trandint(0, dim)
                        axis_size = tyx[axis]
                        illum_1d = np.linspace(0, 1, axis_size, dtype=np.float32)
                        shape_nd = [1] * dim
                        shape_nd[axis] = axis_size
                        illum_field = illum_1d.reshape(shape_nd)  # broadcasts along correct axis
                    else:
                        simplex_seed = _trandint(0, 2 ** 31)
                        simplex = OpenSimplex(seed=simplex_seed)
                        if reach is not None:      # no warped labels: the image's own diameter, scaled like the crop
                            mean_obj_diam = _graph_diam(st, Y, scale)
                        else:   # LABEL-ROUTE
                            lbl_np = _get_lbl_np()
                            mean_obj_diam = 2 * diameters(lbl_np) if np.any(lbl_np) else 1.0
                        freq_jitter = _ttriangular(1, 1.0, 10.0)
                        fs = mean_obj_diam * freq_jitter
                        coords = [np.arange(0, _s, dtype=np.float32) / fs for _s in tyx[::-1]]
                        noise_fn = getattr(simplex, _SIMPLEX_NOISE[dim])
                        illum_field = rescale(noise_fn(*coords))
                        if dim > 2:
                            # Simplex noise variance scales as 1/D; correct to match 2D contrast.
                            illum_field = np.clip(0.5 + (illum_field - 0.5) * np.sqrt(dim / 2), 0, 1)

                    min_factor = _ttriangular(0, 0, 1) ** .5
                    mult_t = _to_dev(
                        (min_factor + (1.0 - min_factor) * illum_field).astype(np.float32), device)
                    # Keep denom as GPU tensor — no .item() sync needed.
                    denom = imgi_t[k].max() + min_factor
                    imgi_t[k] = (imgi_t[k] + min_factor) / denom.clamp(min=1e-8) * mult_t

                # [3] Gaussian noise — deferred to batch level when _defer_batch_aug.
                if aug_choices[3] and not _defer_batch_aug:
                    var_range = 1e-2
                    var = _ttriangular(1e-8, 1e-8, var_range, size=1)
                    sigma_n = float(np.sqrt(var[0]))
                    noise_t = torch.randn(tyx, device=device, dtype=torch.float32) * sigma_n
                    imgi_t[k] = (imgi_t[k] + imgi_t[k] * noise_t).clamp(0, 1)

                # [4] Bit shifting — nv computed once per image (cached in stats).
                if aug_choices[4] and has_foreground:
                    nv = _stat_nv(img, k, st)
                    raw_bits = int(np.ceil(np.log2(max(nv, 1))))
                    min_bits = 3
                    max_shift = max(0, min(14, raw_bits - min_bits))
                    bit_shift = int(_ttriangular(0, max_shift // 2, max_shift)) if max_shift else 0
                    if bit_shift:
                        im_int = (imgi_t[k] * 65535).clamp(0, 65535).to(torch.int32)
                        shifted = torch.div(im_int, 2 ** bit_shift, rounding_mode='floor').float()
                        mn, mx = shifted.min(), shifted.max()
                        imgi_t[k] = ((shifted - mn) / (mx - mn + 1e-8)).clamp(0, 1)

                # [5] Border darkening — precomputed bool mask avoids index_put_ scatter.
                if aug_choices[5]:
                    factor = _tuniform(0, 1)
                    bkey = (tyx, str(device))
                    if bkey not in _border_mask_cache:
                        if _border_inds_np is None:
                            _border_inds_np = border_indices(tyx)
                        mask_flat = torch.zeros(int(np.prod(tyx)), dtype=torch.bool, device=device)
                        mask_flat[torch.tensor(_border_inds_np, dtype=torch.long, device=device)] = True
                        _border_mask_cache[bkey] = mask_flat.view(tyx)
                    border_mask = _border_mask_cache[bkey]
                    imgi_t[k] = torch.where(border_mask, imgi_t[k] * factor, imgi_t[k])

                # [6] S&P — deferred to batch level when _defer_batch_aug.
                if aug_choices[6] and not _defer_batch_aug:
                    sp_mask_t = torch.rand(tyx, device=device) < 0.001
                    sp_vals_t = torch.randint(0, 2, tyx, device=device).float()
                    imgi_t[k] = torch.where(sp_mask_t, sp_vals_t, imgi_t[k])

            # Gamma — deferred to batch level when _defer_batch_aug
            if not _defer_batch_aug:
                gammas.append(_ttriangular(gamma_range[0], 1, gamma_range[1]))

        # Gamma correction for ALL channels in one op (skipped when deferred).
        if not _defer_batch_aug:
            gammas_t = torch.tensor(gammas, dtype=torch.float32, device=device).view(nchan, *([1]*dim))
            imgi_t = imgi_t.clamp(min=0).pow(gammas_t)

    else:
        has_foreground = bool(np.any(lbl)) if Y is not None else False
        imgi = np.zeros((nchan,) + tyx, np.float32)
        _border_inds_np = None

        for k in range(img.shape[0]):
            has_foreground = bool(np.any(lbl))
            nvals = _stat_nv(img, k, st)
            raw_bits = int(np.ceil(np.log2(max(nvals, 1))))

            if has_foreground:
                arr = rescale(img[k], floor=st['mn'][k], ceiling=st['mx'][k])
            else:
                maxv = np.iinfo(img[k].dtype).max if np.issubdtype(img[k].dtype, np.integer) else 1.0
                arr = img[k].astype(np.float32) / maxv
                if nvals < maxv // 100 and arr.max() == 1.0:
                    arr *= (nvals / maxv) * 10

            imgi[k] = do_warp(arr, M_inv, tyx, order=1, offset=offset, mode=mode)
            aug_choices = np.random.choice([0, 1], 8)

            if augment:
                if aug_choices[1]:
                    sigma = np.random.uniform(0, np.sqrt(2))
                    imgi[k] = gaussian_filter(imgi[k], sigma)
                if aug_choices[2] and has_foreground:
                    dp = .1
                    dpct = np.random.triangular(left=0, mode=0, right=dp, size=2)
                    imgi[k] = normalize99(imgi[k], upper=100 - dpct[0], lower=dpct[1])
                if aug_choices[0] and has_foreground:
                    use_simplex = not aug_choices[7] and dim in _SIMPLEX_NOISE
                    if not use_simplex:
                        axis = np.random.randint(0, dim)
                        axis_size = tyx[axis]
                        illum_1d = np.linspace(0, 1, axis_size, dtype=np.float32)
                        shape_nd = [1] * dim
                        shape_nd[axis] = axis_size
                        illum_field = illum_1d.reshape(shape_nd)  # broadcasts along correct axis
                    else:
                        simplex_seed = np.random.randint(0, 2 ** 31)
                        simplex = OpenSimplex(seed=simplex_seed)
                        if reach is not None: mean_obj_diam = _graph_diam(st, Y, scale)
                        else: mean_obj_diam = 2 * diameters(lbl) if np.any(lbl) else 1.0      # LABEL-ROUTE
                        freq_jitter = np.random.triangular(left=1, mode=1.0, right=10.0)
                        fs = mean_obj_diam * freq_jitter
                        coords = [np.arange(0, _s, dtype=np.float32) / fs for _s in tyx[::-1]]
                        noise_fn = getattr(simplex, _SIMPLEX_NOISE[dim])
                        illum_field = rescale(noise_fn(*coords))
                        if dim > 2:
                            # Simplex noise variance scales as 1/D; correct to match 2D contrast.
                            illum_field = np.clip(0.5 + (illum_field - 0.5) * np.sqrt(dim / 2), 0, 1)
                    min_factor = np.random.triangular(left=0, mode=0, right=1) ** .5
                    multiplier = (min_factor + (1.0 - min_factor) * illum_field).astype(np.float32)
                    imgi[k] = (imgi[k] + min_factor) / (imgi[k].max() + min_factor) * multiplier
                if aug_choices[3]:
                    var = np.random.triangular(left=1e-8, mode=1e-8, right=1e-2, size=1)
                    sigma_n = float(np.sqrt(var).item())
                    noise_np = np.random.normal(0.0, sigma_n, size=tyx).astype(np.float32)
                    imgi[k] = np.clip(imgi[k] + imgi[k] * noise_np, 0, 1)
                if aug_choices[4] and has_foreground:
                    min_bits = 3
                    max_shift = max(0, min(14, raw_bits - min_bits))
                    bit_shift = int(np.random.triangular(0, max_shift // 2, max_shift)) if max_shift else 0
                    if bit_shift:
                        im = to_16_bit(imgi[k])
                        imgi[k] = rescale(im >> bit_shift)
                if aug_choices[5]:
                    factor = np.random.uniform(0, 1)
                    if _border_inds_np is None:
                        _border_inds_np = border_indices(tyx)
                    imgi[k].flat[_border_inds_np] *= factor
                if aug_choices[6]:
                    sp_mask_np = np.random.rand(*tyx) < 0.001
                    n_sp = int(sp_mask_np.sum())
                    imgi[k][sp_mask_np] = np.random.choice([0, 1], size=n_sp).astype(np.float32)

            gamma = np.random.triangular(left=gamma_range[0], mode=1, right=gamma_range[1])
            imgi[k] = imgi[k] ** gamma

    # ── Flips ──────────────────────────────────────────────────────────────
    if do_flip:
        for d in range(1, dim + 1):
            flip = bool(_tchoice2()) if use_torch else bool(np.random.choice([0, 1]))
            if flip:
                if use_torch:
                    imgi_t = torch.flip(imgi_t, dims=[-d])
                    if src_t is not None:
                        src_t = _aw.flip_sources(src_t, d)
                    elif Y is not None:      # LABEL-ROUTE
                        lbl_t = torch.flip(lbl_t, dims=[-d])
                else:
                    imgi = np.flip(imgi, axis=-d)
                    if src_np is not None:
                        src_np = _aw.flip_sources(src_np, d)
                    elif Y is not None:      # LABEL-ROUTE
                        lbl = np.flip(lbl, axis=-d)

    if reach is not None:      # graph route: the sources go where the labels went
        if use_torch: lbl_t = src_t
        else: lbl = src_np

    if return_meta:
        meta = {"shape_in": s, "offset": offset, "M_inv": M_inv}
        if dim == 2:
            corners_out = np.array(
                [[0, 0], [0, tyx[1] - 1], [tyx[0] - 1, 0], [tyx[0] - 1, tyx[1] - 1]],
                dtype=np.float32,
            )
            corners_in = np.stack([M_inv.dot(c) + offset for c in corners_out], axis=0)
            ymin, xmin = corners_in.min(axis=0)
            ymax, xmax = corners_in.max(axis=0)
            meta["corners_in"] = corners_in
            meta["bbox_in"] = (float(ymin), float(xmin), float(ymax), float(xmax))
        if use_torch:
            return imgi_t, lbl_t, scale, meta
        return imgi, lbl, scale, meta

    if use_torch:
        if _defer_batch_aug:
            # caller finishes the mode filter (and the blank test, if deferred)
            return imgi_t, (lbl_t, lbl_filtered[0], blank_t), scale
        return imgi_t, lbl_t, scale
    return imgi, lbl, scale


from .imports import do_warp
