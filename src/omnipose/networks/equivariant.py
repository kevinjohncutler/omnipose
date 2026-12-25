"""Symmetry-equivariant U-Net: predictions transform exactly with the image.

The symmetries are a finite group of axis flips and axis permutations (90-degree rotations and transposes in 2D; in 3D the in-plane ones plus a depth flip, or
all 48 symmetries of the cube).

Every hidden feature is a "regular" feature: one channel per group element (its orientations), ordered
(feature, orientation) with the orientation fastest, so a layer with F features has F * |G| channels. Each
convolution is an ordinary convolution whose weight is assembled from a smaller set of free parameters by
transforming the kernel and permuting the orientation channels (a group convolution, Cohen and Welling 2016),
so the forward pass is plain conv2d/conv3d and every speed path (cuDNN, torch.compile, CUDA graphs, MPS) applies.

Equivariance is exact (to floating-point rounding) when every spatial size is a multiple of 2 ** (levels - 1),
the same condition UnetND's skip connections already need. Outputs keep UnetND's layout: the first ``dim``
channels are the flow (a vector field, transformed as one), the rest are invariant scalars (distance, boundary).
Network input channels are scalars.
"""
import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .network import fix_input_scale

GROUPS = ('d4', 'd4z2', 'oh', 'flips', 'trivial')
WIDTHS = {'same-channels': 1.0, 'between': 2.0}


# ----------------------------------------------------------------------------------------------------------------
# groups: finite sets of signed permutation matrices acting on array-axis coordinates
# ----------------------------------------------------------------------------------------------------------------

def _signed_permutations(d):
    for perm in itertools.permutations(range(d)):
        for signs in itertools.product((1, -1), repeat=d):
            M = np.zeros((d, d), dtype=np.int64)
            for i in range(d):
                M[i, perm[i]] = signs[i]
            yield M


def group_matrices(name, dim, fixed_axes=()):
    """``(|G|, dim, dim)`` integer matrices M acting on coordinates in array-axis order; identity first. Any dim.

    - ``d4``: the 8 symmetries of the square on the last two axes (rotations by 90 degrees, transposes, flips); every
      earlier axis is left alone. 2D: the square's group. 3D: in-plane only (depth fixed). 4D (t, z, y, x): in-plane.
    - ``d4z2``: d4 on the last two axes times a flip of the third-from-last (depth); earlier axes (time) left alone.
      3D: 16 elements, right for anisotropic voxels. 4D (t, z, y, x): the same 16 with time fixed.
    - ``oh``: all signed permutations of the axes not in ``fixed_axes`` (8 in 2D, 48 in 3D, 384 in 4D); isotropic only.
    - ``flips``: flips of the axes not in ``fixed_axes``.
    - ``trivial``: identity only (an ordinary U-Net built from these layers).

    ``fixed_axes`` (oh and flips) lists axes kept in place and unflipped, e.g. (0,) for a leading time axis.
    The element order is fixed, so saved 2D and 3D models load unchanged.
    """
    if name not in GROUPS:
        raise ValueError(f'unknown group {name!r}; choose from {GROUPS}')
    if name == 'd4z2' and dim < 3:
        raise ValueError('d4z2 needs a depth axis (3 or more dims); use d4 in 2D')
    eye = np.eye(dim, dtype=np.int64)
    fixed = {a % dim for a in fixed_axes}
    if name == 'd4':
        fixed |= set(range(dim - 2))
    elif name == 'd4z2':
        fixed |= set(range(dim - 3))
    elif name == 'trivial':
        fixed = set(range(dim))

    def keep(M):
        if any((M[a] != eye[a]).any() for a in fixed):
            return False
        if name == 'd4z2' and abs(M[dim - 3, dim - 3]) != 1:
            return False                         # depth may flip but not swap with an in-plane axis
        if name == 'flips' and not (np.abs(M) == eye).all():
            return False
        return True
    mats = [M for M in _signed_permutations(dim) if keep(M)]
    mats.sort(key=lambda M: (not (M == np.eye(dim, dtype=np.int64)).all()))
    return np.stack(mats)


def cayley(mats):
    """mult[a, b] = index of mats[a] @ mats[b]; inv[a] = index of mats[a]^-1."""
    key = {M.tobytes(): i for i, M in enumerate(mats)}
    G = len(mats)
    mult = np.array([[key[(mats[a] @ mats[b]).tobytes()] for b in range(G)] for a in range(G)])
    inv = np.array([int(np.where(mult[a] == 0)[0][0]) for a in range(G)])
    return mult, inv


def transform_field(t, M):
    """Act on the trailing len(M) spatial axes of t: out[y] = t[M^-1 y] (coordinates about the array center)."""
    d = M.shape[0]
    off = t.ndim - d
    perm = [int(np.flatnonzero(M[i])[0]) for i in range(d)]
    t = t.permute(*range(off), *[off + p for p in perm])
    flips = [off + i for i in range(d) if M[i, perm[i]] < 0]
    return t.flip(flips) if flips else t


def transform_vector_field(v, M, axis=1):
    """A vector field (components along ``axis``, in array-axis order) under M: out(x) = M v(M^-1 x)."""
    v = transform_field(v, M)
    Mt = torch.as_tensor(M, dtype=v.dtype, device=v.device)
    return torch.movedim(torch.tensordot(Mt, torch.movedim(v, axis, 0), dims=([1], [0])), 0, axis)


def transform_regular(x, M_index, mats, mult, axis=1):
    """A regular feature map (channels (feature, orientation)) under group element g: (g f)(h, x) = f(g^-1 h, g^-1 x)."""
    G = len(mats)
    inv = cayley(mats)[1]
    x = transform_field(x, mats[M_index])
    shape = x.shape
    x = x.unflatten(axis, (shape[axis] // G, G))
    src = torch.as_tensor(mult[inv[M_index]], device=x.device)   # new orientation h reads old g^-1 h
    x = x.index_select(axis + 1, src)
    return x.flatten(axis, axis + 1)


# ----------------------------------------------------------------------------------------------------------------
# backend: PyTorch's 2D/3D ops, or ndtorch's N-dimensional ones (1 to 4 spatial dims, measured kernel plans)
# ----------------------------------------------------------------------------------------------------------------

BACKENDS = ('auto', 'torch', 'ndtorch')


def _resolve_backend(backend, dim):
    if backend not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}')
    if backend == 'auto':
        # ndtorch when installed: under CUDA graphs it was faster in every case measured (RTX 4090: 2D AMP 1.45x,
        # 2D fp32 1.14x, 3D AMP 1.38x, 3D fp32 1.67x), keeps channels-last through reflect padding, and has an
        # atomic-free padding backward (bit-reproducible training). PyTorch's ops only up to 3D otherwise.
        try:
            import ndtorch  # noqa: F401
            backend = 'ndtorch'
        except ImportError:
            backend = 'torch'
    if backend == 'torch' and dim > 3:
        raise ValueError("PyTorch's convolutions stop at 3D; use backend='ndtorch' for more dims")
    if backend == 'ndtorch':
        import ndtorch  # noqa: F401  (fail early with a clear ImportError)
    return backend


class _PermGather(torch.autograd.Function):
    """out[..., h, n] = P[..., idx[h, n]] where every row idx[h] is a permutation of range(N). The backward gathers
    through the inverse permutations and sums over h: deterministic and atomic-free. Plain advanced indexing would
    scatter-add with atomics on CUDA, which made the weight gradients differ in their last bits from run to run."""

    @staticmethod
    def forward(ctx, P, idx, inv):
        ctx.save_for_backward(inv)
        return P[..., idx]

    @staticmethod
    def backward(ctx, g):
        inv, = ctx.saved_tensors
        H = inv.shape[0]
        rows = torch.arange(H, device=inv.device)[:, None]
        return g[..., rows, inv].sum(-2), None, None


def _rep(t, G, dim=-1):
    """repeat_interleave(t, G, dim) as expand + reshape: a plain-sum backward (repeat_interleave backs through
    index_select, whose backward is an atomic index_add on CUDA)."""
    dim = dim % t.ndim
    t = t.unsqueeze(dim + 1)
    shape = list(t.shape); shape[dim + 1] = G
    return t.expand(shape).flatten(dim, dim + 1)


def _explicit_cl(x):
    """x with explicit channels-last strides; free when it already has them. A one-channel tensor is dense in both
    orders, and ops then hand back channels-first strides, which made the lifting layer run channels-first."""
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    if x.is_contiguous(memory_format=fmt) and (not x.is_contiguous() or x.stride(1) == 1):
        return x
    return torch.empty_like(x, memory_format=fmt).copy_(x)


def _weight_dtype(t):
    """The dtype a convolution will run in: autocast's, if on (cast the small free parameters, not the filter)."""
    dev = t.device.type
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else t.dtype


def _finish_filter(w, rows, cols, ks, channels_last):
    """w: (rows, cols-major..., ks...) gathered values laid out as (rows, *ks, cols) when channels_last, else
    (rows, cols, *ks), contiguous: one copy, already in the order the convolution runs (ndtorch and cuDNN run a
    convolution in its filter's order, so a channels-first filter made every layer transpose its activations)."""
    if channels_last:
        # Copy into a fresh (rows, *ks, cols) buffer, then view it channels-last: explicit strides even with one input
        # channel or a 1x1 kernel. reshape alone may return a view whose size-1 dims keep arbitrary strides (PyTorch
        # ignores them for contiguity), and the convolution then reads the filter as channels-first.
        out = torch.empty((rows, *ks, cols), dtype=w.dtype, device=w.device)
        return out.copy_(w.reshape(rows, *ks, cols)).movedim(-1, 1)
    return w.reshape(rows, cols, *ks)


def _conv(x, w, b, dilation, backend, channels_last=False):
    if backend == 'ndtorch':
        import ndtorch
        return ndtorch.conv_nd(x, w, b, dilation=dilation)
    return (F.conv2d if x.ndim == 4 else F.conv3d)(x, w, b, dilation=dilation)


def _pad_reflect(x, pad, dim, backend):
    if backend == 'ndtorch':
        import ndtorch
        return ndtorch.pad_nd(x, pad, mode='reflect')
    return F.pad(x, (pad,) * (2 * dim), mode='reflect')


def _max_pool(x, k, backend):
    if backend == 'ndtorch':
        import ndtorch
        return ndtorch.max_pool_nd(x, k)
    return (F.max_pool2d if x.ndim == 4 else F.max_pool3d)(x, k, k)


def _upsample(x, f, backend):
    # Autocast lists nearest upsampling as fp32, so under AMP every upsample cast fp16 activations to fp32 and the
    # residual add and batch norm after it ran in fp32 too (then the next convolution cast back). Nearest upsampling
    # only copies values, so it is exact in the input's dtype: run it with autocast off.
    with torch.autocast(x.device.type, enabled=False):
        if backend == 'ndtorch':
            import ndtorch
            return ndtorch.upsample_nearest_nd(x, f)
        return F.interpolate(x, scale_factor=f, mode='nearest')


# ----------------------------------------------------------------------------------------------------------------
# layers
# ----------------------------------------------------------------------------------------------------------------

class _GroupBuffers(nn.Module):
    """Index tables shared by every layer of one network (registered once, moved with the network)."""

    def __init__(self, group, dim, ksizes, fixed_axes=(), backend='torch'):
        super().__init__()
        self.backend = backend
        self.channels_last = False       # set by EquivariantUnetND.to(memory_format=...)
        # bumped whenever the network enters training mode: inference caches (filters, batch-norm scale and shift)
        # are keyed on it. Parameter version counters are not enough: an optimizer step replayed inside a CUDA
        # graph changes the parameters without bumping them, so evaluation reused filters from an earlier epoch.
        self.generation = 0
        mats = group_matrices(group, dim, fixed_axes)
        mult, inv = cayley(mats)
        self.mats, self.mult, self.inv = mats, mult, inv
        self.G = len(mats)
        # orientation index for the group conv: output orientation h reads free-parameter orientation h^-1 k
        self.register_buffer('gidx', torch.as_tensor(mult[inv], dtype=torch.long), persistent=False)
        for k in ksizes:
            # spatial index: the kernel seen by orientation h is psi(h^-1 y)
            ar = torch.arange(k ** dim).reshape((k,) * dim)
            sp = torch.stack([transform_field(ar, M).reshape(-1) for M in mats])
            self.register_buffer(f'sidx{k}', sp, persistent=False)
            self.register_buffer(f'sinv{k}', torch.argsort(sp, dim=1), persistent=False)
            # combined (orientation, position) index into the flattened (G, k^dim) free kernel; each row is a
            # permutation (a row of the Cayley table times a spatial permutation), so its inverse exists
            comb = (self.gidx[:, :, None] * k ** dim + sp[:, None, :]).reshape(self.G, -1)  # (G_h, G_k * k^dim)
            self.register_buffer(f'cidx{k}', comb, persistent=False)
            self.register_buffer(f'cinv{k}', torch.argsort(comb, dim=1), persistent=False)


class EqConv(nn.Module):
    """Equivariant convolution, scalar to regular (lifting) or regular to regular, with reflect padding."""

    def __init__(self, gb, in_feat, out_feat, k, dim, in_regular, dilation=1, bias=True):
        super().__init__()
        object.__setattr__(self, 'gb', gb)     # shared tables, not a submodule (registered on the network)
        self.in_feat, self.out_feat, self.k, self.dim, self.dilation = in_feat, out_feat, k, dim, dilation
        self.in_regular = in_regular
        G, kk = gb.G, k ** dim
        gin = G if in_regular else 1
        self.weight = nn.Parameter(torch.empty(out_feat, in_feat, gin * kk))
        self.bias = nn.Parameter(torch.empty(out_feat)) if bias else None
        bound = 1 / math.sqrt(in_feat * gin * kk)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)
        self.pad = ((k - 1) * dilation) // 2

    def full_weight(self, dtype=None, channels_last=False):
        """The assembled ``(O*G, I*G or I, k, ...)`` filter, built in one copy in `dtype` and memory order."""
        gb, G, k, d = self.gb, self.gb.G, self.k, self.dim
        P = self.weight if dtype is None or dtype == self.weight.dtype else self.weight.to(dtype)
        rows, ks = self.out_feat * G, (k,) * d
        if self.in_regular:
            w = _PermGather.apply(P, getattr(gb, f'cidx{k}'), getattr(gb, f'cinv{k}'))
            w = w.unflatten(-1, (G, k ** d))                                           # (O, I, G_h, G_k, k^d)
            w = w.permute(0, 2, 4, 1, 3) if channels_last else w.permute(0, 2, 1, 3, 4)
            return _finish_filter(w, rows, self.in_feat * G, ks, channels_last)
        w = _PermGather.apply(P, getattr(gb, f'sidx{k}'), getattr(gb, f'sinv{k}'))  # (O, I, G_h, k^d)
        w = w.permute(0, 2, 3, 1) if channels_last else w.permute(0, 2, 1, 3)
        return _finish_filter(w, rows, self.in_feat, ks, channels_last)

    def full_bias(self, dtype=None):
        if self.bias is None:
            return None
        b = self.bias if dtype is None or dtype == self.bias.dtype else self.bias.to(dtype)
        return _rep(b, self.gb.G)

    def _filters(self, dtype, cl):
        """Weight and bias for this call. Without gradients (inference) they are cached until the parameters change
        (their version counters), so tiled evaluation does not rebuild every filter for every tile."""
        if torch.is_grad_enabled() and (self.weight.requires_grad or (self.bias is not None and self.bias.requires_grad)):
            return self.full_weight(dtype, cl), self.full_bias(dtype)
        key = (self.gb.generation, dtype, cl, self.weight.device, self.weight._version, self.weight.data_ptr(),
               None if self.bias is None else (self.bias._version, self.bias.data_ptr()))
        c = self.__dict__.get('_cache')
        if c is None or c[0] != key:
            with torch.no_grad():
                c = (key, self.full_weight(dtype, cl), self.full_bias(dtype))
            self.__dict__['_cache'] = c
        return c[1], c[2]

    def forward(self, x):
        cl = self.gb.channels_last and x.ndim in (4, 5)
        if cl:
            x = _explicit_cl(x)
        if self.pad:
            x = _pad_reflect(x, self.pad, self.dim, self.gb.backend)
        w, b = self._filters(_weight_dtype(x), cl)
        return _conv(x, w, b, self.dilation, self.gb.backend)


class _TiedBatchNormCUDA(torch.autograd.Function):
    """Training-mode batch norm whose statistics are shared by the G orientation channels of each feature.

    Same kernels as torch.nn.SyncBatchNorm, with the G orientations in the role of the GPUs: per-channel stats
    over C * G channels, combined per feature, then the fused normalize; the backward combines its per-channel
    reductions the same way."""

    @staticmethod
    def forward(ctx, x, weight, bias, running_mean, running_var, eps, momentum, C, G):
        fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
        if not (x.ndim in (4, 5) and x.is_contiguous(memory_format=fmt)):
            x = x.contiguous()
        mean, invstd = torch.batch_norm_stats(x, eps)                               # (C * G,)
        count = x.numel() // x.size(1)
        counts = torch.full((G,), count, dtype=mean.dtype, device=x.device)
        mean_t, invstd_t = torch.batch_norm_gather_stats_with_counts(
            x, mean.view(C, G).t(), invstd.view(C, G).t(), running_mean, running_var, momentum, eps, counts)
        # nothing is tracked inside a Function's forward: one repeat_interleave for all four per-feature vectors
        mean_r, invstd_r, w_r, b_r = torch.stack(
            (mean_t, invstd_t, weight.to(mean_t.dtype), bias.to(mean_t.dtype))).repeat_interleave(G, dim=1).unbind(0)
        out = torch.batch_norm_elemt(x, w_r, b_r, mean_r, invstd_r, eps)
        ctx.save_for_backward(x, w_r, mean_r, invstd_r, counts.to(torch.int32))
        ctx.CG, ctx.wdtype = (C, G), weight.dtype
        return out

    @staticmethod
    def backward(ctx, g):
        x, w_r, mean_r, invstd_r, counts = ctx.saved_tensors
        C, G = ctx.CG
        fmt = torch.channels_last if g.ndim == 4 else torch.channels_last_3d
        if not (g.ndim in (4, 5) and g.is_contiguous(memory_format=fmt) and x.is_contiguous(memory_format=fmt)):
            g = g.contiguous()
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        sum_dy, sum_dy_xmu, gw, gb = torch.batch_norm_backward_reduce(g, x, mean_r, invstd_r, w_r, need_x,
                                                                      need_w, need_b)
        gx = None
        if need_x:
            tied = torch.stack((sum_dy, sum_dy_xmu)).view(2, C, G).sum(2).repeat_interleave(G, dim=1)
            gx = torch.batch_norm_backward_elemt(g, x, mean_r, invstd_r, w_r, tied[0], tied[1], counts)
        gw = gw.view(C, G).sum(1).to(ctx.wdtype) if need_w else None
        gb = gb.view(C, G).sum(1).to(ctx.wdtype) if need_b else None
        return gx, gw, gb, None, None, None, None, None, None


class EqBatchNorm(nn.BatchNorm1d):
    """Batch norm with one mean, variance, scale, and shift per feature, shared across its orientations."""

    def __init__(self, num_features, G, eps=1e-5, momentum=0.05):
        super().__init__(num_features, eps=eps, momentum=momentum)
        self.G = G

    def train(self, mode=True):
        if mode:   # the eval-mode scale/shift cache: running stats updated inside a CUDA graph bump no versions
            self.__dict__.pop('_ss', None)
        return super().train(mode)

    def forward(self, x):
        if self.training and self.track_running_stats:
            self.num_batches_tracked.add_(1)
        if self.G == 1:
            # cuDNN batch norm takes at most 5D: merge trailing spatial axes (statistics are over all of them)
            y = x if x.ndim <= 5 else x.reshape(*x.shape[:4], -1)
            y = F.batch_norm(y, self.running_mean, self.running_var, self.weight, self.bias,
                             self.training or not self.track_running_stats, self.momentum, self.eps)
            return y if x.ndim <= 5 else y.reshape(x.shape)
        # Tied statistics. Folding the orientations into a spatial axis left cuDNN's batch norm only C channels
        # and made it 6x slower; instead reduce over the C * G channels and combine the G orientations the way
        # SyncBatchNorm combines GPUs (CUDA), or with plain reductions elsewhere.
        C, G = self.num_features, self.G
        use_stats = self.training or not self.track_running_stats
        if x.is_cuda and use_stats and self.track_running_stats:
            return _TiedBatchNormCUDA.apply(x, self.weight, self.bias, self.running_mean, self.running_var,
                                            self.eps, self.momentum, C, G)
        dims = [0] + list(range(2, x.ndim))
        if use_stats:
            n = x.numel() // (C * G) * G
            acc = torch.float64 if x.dtype == torch.float64 else torch.float32
            s1 = x.sum(dims, dtype=acc).view(C, G).sum(1)
            s2 = torch.linalg.vector_norm(x, 2, dim=dims, dtype=acc).square().view(C, G).sum(1)
            mean = s1 / n
            var = (s2 / n - mean.square()).clamp_min(0)
            if self.training and self.track_running_stats:
                with torch.no_grad():
                    self.running_mean.lerp_(mean, self.momentum)
                    self.running_var.lerp_(var * (n / max(n - 1, 1)), self.momentum)
        else:
            if not (torch.is_grad_enabled() and (self.weight.requires_grad or self.bias.requires_grad)):
                # inference: scale and shift depend only on parameters and running statistics; cache them until any
                # of those change (version counters), so evaluation does one fused multiply-add per layer
                key = (x.dtype, x.ndim, x.device, self.weight._version, self.bias._version, self.running_mean._version,
                       self.running_var._version, self.weight.data_ptr(), self.running_mean.data_ptr())
                c = self.__dict__.get('_ss')
                if c is None or c[0] != key:
                    with torch.no_grad():
                        sc = self.weight * torch.rsqrt(self.running_var + self.eps)
                        sh = self.bias - self.running_mean * sc
                        shape = (1, C * G) + (1,) * (x.ndim - 2)
                        c = (key, sc.repeat_interleave(G).view(shape).to(x.dtype),
                             sh.repeat_interleave(G).view(shape).to(x.dtype))
                    self.__dict__['_ss'] = c
                return torch.addcmul(c[2], x, c[1])
            mean, var = self.running_mean, self.running_var
        scale = self.weight * torch.rsqrt(var + self.eps)
        shift = self.bias - mean * scale
        shape = (1, C * G) + (1,) * (x.ndim - 2)
        scale = _rep(scale, G).view(shape).to(x.dtype)
        shift = _rep(shift, G).view(shape).to(x.dtype)
        return torch.addcmul(shift, x, scale)


class EqBatchConv(nn.Module):
    """BN, optional ReLU, equivariant conv (the counterpart of network.batchconv)."""

    def __init__(self, gb, in_feat, out_feat, k, dim, in_regular, dilation=1, relu=True):
        super().__init__()
        self.norm = EqBatchNorm(in_feat, gb.G if in_regular else 1)
        self.relu = relu
        self.conv = EqConv(gb, in_feat, out_feat, k, dim, in_regular, dilation)

    def forward(self, x):
        x = self.norm(x)
        if self.relu:
            x = F.relu(x)
        return self.conv(x)


class EqBatchConvStyle(nn.Module):
    def __init__(self, gb, in_feat, out_feat, style_ch, k, dim, dilation):
        super().__init__()
        self.G = gb.G
        self.dim = dim
        self.conv = EqBatchConv(gb, in_feat, out_feat, k, dim, True, dilation)
        self.full = nn.Linear(style_ch, in_feat)

    def forward(self, style, x):
        feat = _rep(self.full(style), self.G, dim=1)
        return self.conv(x + feat.reshape(*feat.shape, *(1,) * self.dim))


class EqResDown(nn.Module):
    def __init__(self, gb, in_feat, out_feat, k, dim, in_regular, dilation):
        super().__init__()
        self.proj = EqBatchConv(gb, in_feat, out_feat, 1, dim, in_regular, 1, relu=False)
        self.conv = nn.ModuleList([EqBatchConv(gb, in_feat if t == 0 else out_feat, out_feat, k, dim,
                                               in_regular if t == 0 else True, dilation) for t in range(4)])
        if not in_regular:
            fix_input_scale(self.conv[0].norm, in_feat)

    def forward(self, x):
        x = self.proj(x) + self.conv[1](self.conv[0](x))
        return x + self.conv[3](self.conv[2](x))


class EqResUp(nn.Module):
    def __init__(self, gb, in_feat, out_feat, style_ch, k, dim, dilation):
        super().__init__()
        self.conv0 = EqBatchConv(gb, in_feat, out_feat, k, dim, True, dilation)
        self.conv = nn.ModuleList([EqBatchConvStyle(gb, out_feat, out_feat, style_ch, k, dim, dilation)
                                   for _ in range(3)])
        self.proj = EqBatchConv(gb, in_feat, out_feat, 1, dim, True, 1, relu=False)

    def forward(self, x, y, style):
        x = self.proj(x) + self.conv[0](style, self.conv0(x) + y)
        return x + self.conv[2](style, self.conv[1](style, x))


class EqOutput(nn.Module):
    """BN, ReLU, then a 1x1 map from regular features to ``dim`` flow components (an exact vector field:
    v = sum_k f_k M_k u) followed by invariant scalars (the sum over orientations with shared weights)."""

    def __init__(self, gb, in_feat, nout, dim):
        super().__init__()
        object.__setattr__(self, 'gb', gb)
        self.dim, self.nscalar = dim, nout - dim
        self.norm = EqBatchNorm(in_feat, gb.G)
        bound = 1 / math.sqrt(in_feat * gb.G)
        self.u = nn.Parameter(torch.empty(in_feat, dim).uniform_(-bound, bound))
        self.ws = nn.Parameter(torch.empty(self.nscalar, in_feat).uniform_(-bound, bound))
        self.bs = nn.Parameter(torch.empty(self.nscalar).uniform_(-bound, bound))
        self.register_buffer('M', torch.as_tensor(gb.mats, dtype=torch.float32), persistent=False)

    def full_weight(self, dtype=None, channels_last=False):
        G = self.gb.G
        wv = torch.einsum('kij,cj->ick', self.M.to(self.u.dtype), self.u)                  # (dim, C, G)
        ws = self.ws[:, :, None].expand(-1, -1, G)                                          # (S, C, G)
        w = torch.cat([wv, ws], 0).reshape(self.dim + self.nscalar, -1)
        if dtype is not None and dtype != w.dtype:
            w = w.to(dtype)
        return _finish_filter(w, w.shape[0], w.shape[1], (1,) * self.dim, channels_last)

    def forward(self, x):
        x = F.relu(self.norm(x))
        b = torch.cat([self.bs.new_zeros(self.dim), self.bs])
        dt, cl = _weight_dtype(x), self.gb.channels_last and x.ndim in (4, 5)
        return _conv(x, self.full_weight(dt, cl), b.to(dt), 1, self.gb.backend)


# ----------------------------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------------------------

def eq_features(nbase, G, eq_width='same-channels'):
    """Features per level: about ``nbase[i] * width / |G|``, so 'same-channels' keeps UnetND's channel counts."""
    mult = WIDTHS.get(eq_width, None) if isinstance(eq_width, str) else float(eq_width)
    if mult is None:
        if eq_width == 'same-params':
            mult = math.sqrt(G)
        else:
            raise ValueError(f"eq_width must be 'same-channels', 'between', 'same-params', or a number")
    return [max(1, int(round(n * mult / G))) for n in nbase[1:]]


class EquivariantUnetND(nn.Module):
    """Drop-in counterpart of UnetND that is equivariant under a symmetry group.

    Same constructor arguments plus ``group`` and ``eq_width``, same ``forward(x) -> (y, style)``. Residual blocks with style, as in Omnipose's default UnetND."""

    def __init__(self, nbase, nout, sz, residual_on=True, style_on=True, concatenation=False, mkldnn=False, dim=2,
                 checkpoint=False, dropout=False, kernel_size=2, scale_factor=2, dilation=1, norm_type='batch',
                 group=None, eq_width='same-channels', fixed_axes=(), backend='auto', lr_compensation=True):
        super().__init__()
        if not residual_on or concatenation or dropout:
            raise ValueError('EquivariantUnetND supports residual_on=True, concatenation=False, dropout=False')
        if nout < dim:
            raise ValueError(f'nout ({nout}) must include the {dim} flow components')
        group = group or ('d4' if dim == 2 else 'd4z2')
        self.nbase, self.nout, self.sz, self.dim = list(nbase), nout, sz, dim
        self.residual_on, self.style_on, self.concatenation = True, style_on, False
        self.mkldnn, self.checkpoint, self.do_dropout = False, checkpoint, False
        self.kernel_size, self.scale_factor, self.dilation, self.norm_type = kernel_size, scale_factor, dilation, norm_type
        self.group, self.eq_width = group, eq_width
        self.fixed_axes = tuple(int(a) for a in fixed_axes)
        self.backend = _resolve_backend(backend, dim)
        self.gb = _GroupBuffers(group, dim, sorted({sz, 1}), self.fixed_axes, self.backend)
        G = self.gb.G
        feats = eq_features(nbase, G, eq_width)
        self.features = feats
        N = len(feats)
        self.down = nn.ModuleList([EqResDown(self.gb, nbase[0] if n == 0 else feats[n - 1], feats[n], sz, dim,
                                             n > 0, dilation) for n in range(N)])
        featsup = feats + [feats[-1]]
        self.up = nn.ModuleList([EqResUp(self.gb, featsup[n + 1], featsup[n], feats[-1], sz, dim, dilation)
                                 for n in range(N)])
        self.output = EqOutput(self.gb, featsup[0], nout, dim)
        if kernel_size != scale_factor:
            raise ValueError('EquivariantUnetND pools with kernel_size == scale_factor')
        # Training learning-rate factor (omnipose's trainer multiplies its schedule by it). Each parameter is shared
        # by the G orientation copies of what it builds, so its gradient is a sum of G terms: at UnetND's learning
        # rate the effective step was up to G times larger and training spiked (57 to 75 loss spikes per 4000-epoch
        # run at lr 0.2, none for UnetND; seed results 0.81 to 0.86 JI at IoU 0.8). lr / G measured: no spikes,
        # 0.862 / 0.748 JI at IoU 0.8 / 0.9 vs UnetND's 0.867 / 0.750 (same seed). It must be the learning rate,
        # not a gradient hook: the trainer clips gradients by global norm, and pre-divided gradients made the clip
        # 8x looser exactly during the spikes (one seed: 114 spikes, peak loss 3.9).
        self.lr_scale = 1.0 / G if (lr_compensation and G > 1) else 1.0

    def untied_parameters(self):
        """The trained parameters no orientation copies share.

        Their gradients are not sums of G terms, so lr_scale
        does not apply. With it, the output bias, which sets the background distance, trained G times too slowly, and
        2 of 9 small 3D runs never left the starting plateau."""
        norms = [m for m in self.modules() if isinstance(m, EqBatchNorm) and m.G == 1]
        return [p for p in (self.output.bs, *(q for m in norms for q in (m.weight, m.bias))) if p.requires_grad]

    def train(self, mode=True):
        if mode:
            self.gb.generation += 1      # invalidates every inference cache (see _GroupBuffers.generation)
        return super().train(mode)

    def to(self, *args, **kwargs):
        """Module.to that also records memory_format.

        The assembled filters follow it (their free parameters are not 4D/5D, so
        Module.to would otherwise leave the network channels-first)."""
        fmt = kwargs.get('memory_format')
        if fmt is not None:
            self.gb.channels_last = fmt in (torch.channels_last, torch.channels_last_3d)
        return super().to(*args, **kwargs)

    def arch(self):
        """Constructor arguments that rebuild this network (saved with the weights)."""
        return dict(arch='eq-unet', group=self.group, eq_width=self.eq_width, fixed_axes=list(self.fixed_axes),
                    lr_compensation=self.lr_scale != 1.0,
                    nbase=self.nbase, nout=self.nout,
                    sz=self.sz, dim=self.dim, style_on=self.style_on, kernel_size=self.kernel_size,
                    scale_factor=self.scale_factor, dilation=self.dilation)

    def make_style(self, x):
        s = x.unflatten(1, (self.features[-1], self.gb.G)).flatten(2).mean(-1)     # invariant: space and orientations
        return s / torch.sum(s ** 2, dim=1, keepdim=True) ** .5

    def forward(self, data):
        xd = []
        for n, block in enumerate(self.down):
            xd.append(block(data if n == 0 else _max_pool(xd[-1], self.kernel_size, self.backend)))
        style = self.make_style(xd[-1])
        style0 = style
        if not self.style_on:
            style = style * 0
        x = xd[-1]
        for n in range(len(self.up)):
            idx = -(n + 1)
            if n > 0:
                x = _upsample(x, self.scale_factor, self.backend)
            x = self.up[idx](x, xd[idx], style)
        return self.output(x), style0

    def save_model(self, filename):
        torch.save({'__omnipose_arch__': self.arch(), **self.state_dict()}, filename)

    def load_model(self, filename, cpu=False):
        from ..gpu import torch_CPU, get_device
        dev = torch_CPU if cpu else get_device()[0]
        try:
            sd = torch.load(filename, map_location=dev, weights_only=True)
        except RuntimeError:
            sd = torch.load(filename, map_location=torch_CPU, weights_only=True)
        sd = dict(sd)
        sd.pop('__omnipose_arch__', None)
        self.load_state_dict(sd)


def read_arch(filename):
    """The architecture header of a saved model, or None for a plain UnetND state dict."""
    try:
        sd = torch.load(filename, map_location='cpu', weights_only=True)
    except Exception:  # noqa: BLE001
        return None
    return sd.get('__omnipose_arch__') if isinstance(sd, dict) else None


def read_model_shape(filename):
    """What a saved model says about its own network, so that nobody has to remember how it was trained.

    Returns ``(shape, header)``. ``shape`` is a dict with ``nchan`` (image channels), ``nout`` (output channels), ``dim``, and
    ``nsample`` (resolution levels); ``header`` is what :func:`read_arch` returns. Both are None if the file is not an Omnipose
    or Cellpose network."""
    try:
        sd = torch.load(filename, map_location='cpu', weights_only=True)
    except Exception:  # noqa: BLE001 - load_model reports what is wrong with the file
        return None, None
    if not isinstance(sd, dict):
        return None, None
    header = sd.get('__omnipose_arch__')
    if header is not None:
        nbase = list(header['nbase'])
        return dict(nchan=nbase[0], nout=header['nout'], dim=header['dim'], nsample=len(nbase) - 1), header
    first, last = (sd.get(k) for k in ('downsample.down.res_down_0.conv.conv_0.2.weight', 'output.2.weight'))
    if first is None or last is None:
        return None, None
    levels = {k.split('.')[2] for k in sd if k.startswith('downsample.down.res_down_')}
    return dict(nchan=first.shape[1], nout=last.shape[0], dim=last.ndim - 2, nsample=len(levels)), None
