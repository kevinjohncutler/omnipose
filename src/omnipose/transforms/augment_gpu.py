"""Batched GPU training augmentation (graph route in 2D, label route in any dimension).

``random_rotate_and_resize_batched`` does for a whole batch, in a handful of
batched GPU kernels, what ``augment.random_rotate_and_resize`` does crop by
crop on its GPU path: the same augmentation families with the same parameter
distributions, but every random parameter of the batch is drawn at once with
the torch RNG (the crop geometry, a few numbers per crop, on the host, so each
crop's source window is known without a sync; everything else on the device),
there is no per-crop Python loop or per-crop upload of cached images, and there
is one host sync per batch (the blank-crop test, plus one per redraw round).

What is the same as the per-crop GPU path
    Beta-distributed per-axis scale (``scale_range``, ``rescale_factor``),
    a uniform rotation in the plane of the last two axes, a random translation
    within the source, a random padding mode per crop (``augment.PAD_MODES``, mirror
    only), nearest-neighbor label warp followed by the mode filter, blank-crop
    redraw, the per-channel intensity augmentations (each with probability 0.5),
    gamma, random flips of every axis, and the image rescale with whole-image
    min and max from ``augment_stats``.

Differences (distributions match; the random stream does not)
    * The random stream is not the one of the old path, so a fixed seed gives
      different (but deterministic) crops.
    * Padding modes come from ``augment.PAD_MODES`` (mirror only by default), shared with the CPU and per-crop
      GPU paths. Mirror reflects about the edge pixels (scipy 'mirror', torch reflection with
      align_corners=True); "constant" would pad with zeros.
    * Flips are folded into the sampling coordinates instead of flipping the
      arrays afterward. The result is identical; the linear illumination ramp
      is reversed along a flipped axis so that it, too, is identical.
    * Mean object diameter for the illumination noise scale ``fs`` (2 x mean object diameter x triangular(1, 1, 10)
      jitter) comes from the warped labels as ``2 * dim * area / boundary`` pooled over the crop (exact for an
      N-sphere in the continuum, like ``ocdkit.measure.diameters``), times ``DIAM_GAIN`` to match ``diameters``
      on pixel masks, instead of a distance transform. The noise itself is the CPU path's: OpenSimplex at the same
      ``fs`` with a seed in [0, 2^31) per channel (``ocdkit.noise``, the same values as the ``opensimplex``
      package), min/max rescaled, with the same dim > 2 contrast correction.
    * Gaussian blur uses a separable per-crop kernel (sigma is not quantized to
      0.01). Gaussian noise and salt and pepper use the per-channel choices
      [3] and [6] directly instead of a second draw.

Training images and labels are uploaded once per process and kept on the GPU
(``GpuSourceCache``, within a memory budget, ``CACHE_FRACTION``; for images
beyond it each batch uploads only the window of the source its crops read). The warp computes the source coordinate of
every output pixel for the whole batch, applies each crop's padding mode by
mapping coordinates (clamp, reflect, or a validity mask), and gathers from the
cache with per-crop base offsets (bilinear for images, nearest for labels,
``align_corners=True`` semantics). The mode filter is one Triton kernel when
Triton is available (same result as ``augment._mode_filter_batched``, which is
the fallback).

Graph route (2D, ``reach_K=``): the affinity graph is warped instead of the labels, exactly as on the host path
(``core.affinity_warp``). Each image's reach words stay on the GPU next to its labels; the coverage vote runs once per
batch on the sampling points the images use, together with the cleanup (``affinity_warp.resample_graph``), so the sampler
hands on only the original graphs and those points (``affinity_warp.SourceBatch``). Labels serve only
the blank-crop test, so the crops drawn for a seed are the label route's. The illumination noise scale is the host
graph route's (whole-image mean diameter times the crop's scale).
"""
from __future__ import annotations

import itertools
import functools
import math

import numpy as np
import torch
import torch.nn.functional as _F

from ..utils import Result
from .augment import (augment_stats, _graph_diam, _mode_filter_batched, _to_dev, _CONV_ND, _crop_window, _stat_nv,
                      PAD_MODES)
from ..core import affinity_warp as _aw
from ocdkit.array import border_indices

# Dimensions with OpenSimplex noise (augment._SIMPLEX_NOISE); other dimensions get the linear ramp.
SIMPLEX_DIMS = (2, 3, 4)

# 2 * dim * area / boundary-pixel count, times this, matches ocdkit.measure.diameters on warped crops
# (median ratio 0.905 on the 2D phase set, 1.01 on the 3D light-sheet set).
DIAM_GAIN = {2: 0.9, 3: 1.0}

# Share of the GPU memory the source cache may use (GpuSourceCache default budget). Images beyond it are not
# cached; each batch uploads only the window its crops read, which costs host time (about 3 ms per 64^3 crop).
CACHE_FRACTION = 0.25
# Redraw rounds of the last call (diagnostics).
LAST_REDRAW_ROUNDS = 0

_out_coords_cache: dict = {}
_border_cache: dict = {}
_corner_cache: dict = {}


def _out_coords(tyx, device):
    """(P, dim) float32 output pixel coordinates, cached per (tyx, device)."""
    key = (tuple(tyx), str(device))
    if key not in _out_coords_cache:
        r = [torch.arange(int(t), dtype=torch.float32, device=device) for t in tyx]
        g = torch.meshgrid(*r, indexing='ij')
        _out_coords_cache[key] = torch.stack([x.reshape(-1) for x in g], -1)
    return _out_coords_cache[key]


def _border_mask(tyx, device):
    key = (tuple(tyx), str(device))
    if key not in _border_cache:
        m = torch.zeros(int(np.prod(tyx)), dtype=torch.bool, device=device)
        m[torch.as_tensor(border_indices(tuple(tyx)), dtype=torch.long, device=device)] = True
        _border_cache[key] = m
    return _border_cache[key]


def _corners(dim, device):
    key = (dim, str(device))
    if key not in _corner_cache:
        _corner_cache[key] = torch.tensor(list(itertools.product((0, 1), repeat=dim)), device=device)
    return _corner_cache[key]


def _tri(low, mode, high, shape, device):
    """Triangular samples by inverse CDF; ``low``, ``mode``, ``high`` may be tensors broadcastable to ``shape``."""
    u = torch.rand(shape, device=device)
    low, mode, high = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in (low, mode, high))
    span = high - low
    fc = torch.where(span > 0, (mode - low) / torch.where(span > 0, span, torch.ones_like(span)), torch.zeros_like(span))
    left = low + torch.sqrt(torch.clamp(u * span * (mode - low), min=0.0))
    right = high - torch.sqrt(torch.clamp((1.0 - u) * span * (high - mode), min=0.0))
    return torch.where(u < fc, left, right)


class GpuSourceCache:
    """Training images and labels, kept on the GPU.

    Images are rescaled to [0, 1] with the whole-image min and max. Labels are
    stored as int16 (exact while every label is below 32768, which covers typical datasets; the buffer switches to
    int32 the first time a larger label arrives), so about a third more images fit the budget: 133 instead of 100 of
    144 simulated training volumes on a 24 GB card. Gathers return int32 either way.

    Everything lives in two flat buffers that grow by doubling, so a batch gathers straight from them with
    per-crop base offsets. Images that would push the cache past ``budget_bytes`` (default: ``CACHE_FRACTION`` of
    the device memory) are not kept: for those, each batch uploads only the window of the source that its crops
    read (``augment._crop_window``), as the per-crop GPU path does.

    Graph route: with ``reach_K`` the reach words (``nw`` int64 per pixel) and their 3 x 3 centers (int16, what the vote
    reads at all four corners) are kept too, at the label offsets. They count toward the budget.
    """

    def __init__(self, device, budget_bytes=None, fraction=None, reach_K=None):
        self.device = torch.device(device)
        self.K = reach_K
        self.nw = 0 if reach_K is None else -(-(2 * reach_K + 1) ** 2 // _aw.BITS_PER_WORD)
        self.reach_bytes = 8 * self.nw + 2 if self.nw else 0        # per pixel, on top of the label
        self.words = torch.empty(0, dtype=torch.int64, device=self.device)
        self.local = torch.empty(0, dtype=torch.int16, device=self.device)
        if budget_bytes is None:
            total = (torch.cuda.get_device_properties(self.device).total_memory
                     if self.device.type == 'cuda' else
                     torch.mps.recommended_max_memory() if self.device.type == 'mps' else 2 ** 32)
            budget_bytes = int(total * (CACHE_FRACTION if fraction is None else fraction))
        self.budget = int(budget_bytes)
        self.entries = {}                   # key -> (img offset, lbl offset, shape, nchan, fg, nv, 2 x diameter)
        self.img = torch.empty(0, dtype=torch.float32, device=self.device)
        self.lbl = torch.empty(0, dtype=torch.int16, device=self.device)
        self.img_used = 0
        self.lbl_used = 0

    def _prepare(self, img, lbl, st, dim):
        shape = tuple(int(s) for s in img.shape[-dim:])
        raw = _to_dev(np.asarray(img, dtype=np.float32), self.device)          # (C, *S)
        for k in range(img.shape[0]):       # intensity-level count (bit shifting, no-foreground scaling)
            if st['nv'][k] is None:
                st['nv'][k] = int(torch.unique(raw[k]).numel())
        out = _rescale_dev(raw, st, img.dtype)
        lab_np = np.asarray(lbl).reshape(shape)
        dt = np.int16 if (lab_np.size == 0 or (int(lab_np.max()) <= 32767 and int(lab_np.min()) >= 0)) else np.int32
        lab = _to_dev(np.ascontiguousarray(lab_np, dtype=dt), self.device)
        diam = _graph_diam(st, lab_np, 1.0) if self.nw else None
        return out.reshape(-1), lab.reshape(-1), shape, img.shape[0], bool(st['fg']), list(st['nv']), diam

    @staticmethod
    def _grow(buf, used, need, limit):
        if need <= buf.numel():
            return buf
        cap = max(need, min(max(2 * buf.numel(), 1 << 22), limit))
        new = torch.empty(cap, dtype=buf.dtype, device=buf.device)
        new[:used] = buf[:used]
        return new

    def _bytes_needed(self, n_img, n_lbl, lbl_dtype=None):
        isz = torch.tensor([], dtype=lbl_dtype or self.lbl.dtype).element_size()
        return (self.img_used + n_img) * 4 + (self.lbl_used + n_lbl) * (isz + self.reach_bytes)

    def _store(self, key, p, reach=None):
        fi, fl = p[0].numel(), p[1].numel()
        wide = p[1].dtype == torch.int32 and self.lbl.dtype == torch.int16
        if self._bytes_needed(fi, fl, torch.int32 if wide else None) > self.budget:
            return False
        if wide:                            # a label above 32767: keep exactness, widen what is cached so far
            self.lbl = self.lbl.to(torch.int32)
        lsz = self.lbl.element_size() + self.reach_bytes
        self.img = self._grow(self.img, self.img_used, self.img_used + fi,
                              min(self.budget - self.lbl.numel() * lsz, self.budget * 4 * fi // (4 * fi + lsz * fl)) // 4)
        self.lbl = self._grow(self.lbl, self.lbl_used, self.lbl_used + fl,
                              (self.budget - self.img.numel() * 4) // lsz)
        self.img[self.img_used:self.img_used + fi] = p[0]
        self.lbl[self.lbl_used:self.lbl_used + fl] = p[1]
        if self.nw:
            u, cap, nw = self.lbl_used, self.lbl.numel(), self.nw
            self.words = self._grow(self.words, u * nw, cap * nw, cap * nw)
            self.local = self._grow(self.local, u, cap, cap)
            w = _to_dev(np.ascontiguousarray(reach), self.device).reshape(nw, -1)
            self.words[u * nw:(u + fl) * nw] = w.T.reshape(-1)
            self.local[u:u + fl] = _aw._local9(w, self.K).to(torch.int16)
        self.entries[key] = (self.img_used, self.lbl_used) + tuple(p[2:])
        self.img_used += fi
        self.lbl_used += fl
        return True

    def missing(self, keys):
        return [k for k in dict.fromkeys(keys) if k not in self.entries]

    def lookup(self, keys, X, Y, stats, nchan, dim, reach=None):
        """One source record per crop.

        Images not cached yet are uploaded and cached if they fit the budget;
        the others keep their host arrays (``('host', img, lbl, st, shape, fg, nv)``) and only the window a
        crop reads is uploaded per batch. Cached: ``('res', (img offset, lbl offset, shape, C, fg, nv, diam))``.
        Graph route: host records also carry the diameter and the reach words."""
        recs, seen = [], {}
        for j, key in enumerate(keys):
            if key in self.entries:
                recs.append(('res', self.entries[key]))
                continue
            if key in seen:
                recs.append(seen[key])
                continue
            if X is None or X[j] is None:
                raise ValueError(f'image {key} is not in the GPU cache and no array was given')
            img = np.asarray(X[j])
            img = img[None] if img.ndim == dim else img
            if img.shape[0] != nchan:
                raise ValueError(f'image {key} has {img.shape[0]} channels, expected {nchan}')
            st = stats[j] if (stats is not None and stats[j] is not None) else augment_stats(img, Y[j])
            P = int(np.prod(img.shape[-dim:]))
            if (self._bytes_needed(nchan * P, P) <= self.budget
                    and self._store(key, self._prepare(img, Y[j], st, dim), reach[j] if self.nw else None)):
                rec = ('res', self.entries[key])
            else:
                for k in range(nchan):
                    _stat_nv(img, k, st)
                shape = tuple(int(v) for v in img.shape[-dim:])
                rec = ('host', img, np.asarray(Y[j]).reshape(shape), st, shape, bool(st['fg']), list(st['nv']),
                       _graph_diam(st, np.asarray(Y[j]), 1.0) if self.nw else None, reach[j] if self.nw else None)
            seen[key] = rec
            recs.append(rec)
        return recs


def _rescale_dev(raw, st, dtype):
    """Per-channel rescale of a device array (C, ...) to [0, 1] with the whole-image min and max (the float32
    operations of ocdkit.rescale), or the old path's low-bit scaling for images without foreground."""
    is_int = np.issubdtype(dtype, np.integer)
    maxv = float(np.iinfo(dtype).max) if is_int else 1.0
    out = torch.empty_like(raw)
    for k in range(raw.shape[0]):
        if st['fg']:
            mn, mx = np.float32(st['mn'][k]), np.float32(st['mx'][k])
            den = np.float32(mx - mn)
            out[k] = (raw[k] - float(mn)) / float(den) if (den > 0 and np.isfinite(den)) else 0.0
        else:
            a = raw[k] / maxv
            nv = st['nv'][k]
            if nv < maxv // 100 and np.float32(st['mx'][k]) / maxv == 1.0:
                a = a * ((nv / maxv) * 10)
            out[k] = a
    return out


def _rec_shape(r):
    return r[1][2] if r[0] == 'res' else r[4]


def _arena_src(cache, recs, rows, device):
    """Gather source for crops whose images are cached: offsets into the cache buffers, no window."""
    ent = [recs[j][1] for j in rows]
    S = np.array([e[2] for e in ent], np.int64)
    host = np.concatenate([np.array([e[0] for e in ent], np.int64), np.array([e[1] for e in ent], np.int64),
                           S.ravel()])
    dev = _to_dev(host, device)
    n = len(rows)
    Sd = dev[2 * n:].view(n, -1)
    return dict(img=cache.img, lbl=cache.lbl, img_base=dev[:n], lbl_base=dev[n:2 * n], S=Sd, S_full=Sd,
                origin=None)


def _window_src(recs, rows, geo, tyx, device, images):
    """Gather source for crops whose images are on the host: only the window of each source that the crop
    can read (``augment._crop_window``) is uploaded, labels or (``images``) rescaled images. ``geo`` is the
    host geometry of these crops (same order as ``rows``)."""
    M = geo['M'].numpy().astype(np.float64)
    off = geo['off'].numpy().astype(np.float64)
    mode = geo['mode'].numpy()
    pieces, base, Sw, Sf, org, wins = [], [], [], [], [], []
    o = 0
    for i, j in enumerate(rows):
        r = recs[j]
        shape = r[4]
        win, origin, s_win = _crop_window(M[i], off[i], shape, tyx, 'constant' if mode[i] == 0 else 'mirror')
        a = r[1][(slice(None),) + win] if images else r[2][win]
        a = np.ascontiguousarray(a, dtype=np.float32 if images else np.int32)
        pieces.append(a.reshape(-1))
        wins.append(a.shape)
        base.append(o)
        o += a.size
        Sw.append(s_win)
        Sf.append(shape)
        org.append(origin)
    buf = _to_dev(np.concatenate(pieces), device)
    if images:                          # rescale each window with its whole image's constants
        o = 0
        for j, shp in zip(rows, wins):
            n_ = int(np.prod(shp))
            r = recs[j]
            buf[o:o + n_] = _rescale_dev(buf[o:o + n_].view(shp), r[3], r[1].dtype).reshape(-1)
            o += n_
    n = len(rows)
    d = len(tyx)
    ints = _to_dev(np.concatenate([np.array(base, np.int64), np.array(Sw, np.int64).ravel(),
                                   np.array(Sf, np.int64).ravel()]), device)
    src = dict(S=ints[n:n + n * d].view(n, d), S_full=ints[n + n * d:].view(n, d),
               origin=_to_dev(np.array(org, np.float32), device))
    if images:
        src.update(img=buf, img_base=ints[:n])
    else:
        src.update(lbl=buf, lbl_base=ints[:n])
    return src


def _geo_to(g, device):
    """Host geometry to the device in two transfers."""
    n, D = g['scale'].shape
    f = torch.cat([g['M'].reshape(n, -1), g['off'], g['scale']], 1).numpy()
    i = torch.cat([g['mode'][:, None], g['flip']], 1).numpy()
    fd, idv = _to_dev(f, device), _to_dev(i, device)
    return dict(M=fd[:, :D * D].view(n, D, D), off=fd[:, D * D:D * D + D], scale=fd[:, D * D + D:],
                mode=idv[:, 0], flip=idv[:, 1:])


def _geo_rows(g, rows):
    return {k: v[rows] for k, v in g.items()}


def _draw_geometry(n, S, rescale, tyx_t, scale_range, do_flip, device):
    """Per-crop affine (flips folded in), padding mode, and scale for ``n`` crops."""
    D = S.shape[1]
    eps = 1e-8
    a = 1.0 / (scale_range + eps)
    b = scale_range + eps
    m = (1.0 - a) / (b - a)
    beta = (1.0 - m) / m
    scale = a + (b - a) * torch.distributions.Beta(torch.ones(n, D, device=device),
                                                   torch.full((n, D), float(beta), device=device)).sample()
    scale = scale / rescale[:, None]
    theta = torch.rand(n, device=device) * (2 * math.pi)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.eye(D, device=device).repeat(n, 1, 1)
    rot[:, D - 2, D - 2] = c
    rot[:, D - 2, D - 1] = -s
    rot[:, D - 1, D - 2] = s
    rot[:, D - 1, D - 1] = c
    M = rot.transpose(1, 2) / scale[:, :, None]                     # diag(1/scale) @ rot.T
    rt = torch.rand(n, D, device=device) - 0.5
    c_in = 0.5 * S + rt * (S - tyx_t).clamp(min=0)
    off = c_in - (M * (0.5 * tyx_t)).sum(-1)                        # sums, not matrix products: see _source_coords
    # padding mode per crop from augment.PAD_MODES (codes: 0 constant, 1 nearest, 2 mirror; 1 and 2 both reflect)
    codes = torch.tensor([{'constant': 0, 'nearest': 1, 'mirror': 2}[m] for m in PAD_MODES], device=device)
    mode = codes[torch.randint(0, len(codes), (n,), device=device)]
    if do_flip:
        flip = torch.randint(0, 2, (n, D), device=device)
    else:
        flip = torch.zeros(n, D, dtype=torch.long, device=device)
    ff = flip.float()
    off = off + (M * ((tyx_t - 1) * ff)[:, None, :]).sum(-1)         # output p -> t-1-p on flipped axes
    M = M * (1.0 - 2.0 * ff)[:, None, :]
    return dict(M=M, off=off, mode=mode, flip=flip, scale=scale)


def _source_coords(out, g, src):
    """Source coordinates of every output pixel, padding mode applied with the full source shape, then shifted
    into the source window: (n, P, dim) float32."""
    # element by element, not a matrix product: under TF32 (matmul precision "high") that is off by up to 0.06 px
    M = g['M']
    x = torch.stack([sum(out[None, :, k] * M[:, d, k:k + 1] for k in range(out.shape[1])) for d in range(out.shape[1])], -1)
    x = x + g['off'][:, None, :]
    Sm1 = (src['S_full'] - 1).float()[:, None, :]
    mode = g['mode'].view(-1, 1, 1)
    period = 2 * Sm1.clamp(min=1)
    t = torch.remainder(x, period)
    refl = torch.where(t > Sm1, period - t, t)
    refl = torch.where(Sm1 > 0, refl, torch.zeros_like(refl))
    # "nearest" (1) and "mirror" (2) both reflect, as _SCIPY_TO_TORCH_PAD maps them on the per-crop GPU path
    x = torch.where(mode >= 1, refl, x)
    return x if src['origin'] is None else x - src['origin'][:, None, :]


def _strides(S):
    D = S.shape[1]
    st = torch.ones_like(S)
    for d in range(D - 2, -1, -1):
        st[:, d] = st[:, d + 1] * S[:, d + 1]
    return st


def _warp_labels(src, x):
    """Nearest-neighbor gather of the labels at mapped coordinates ``x`` (n, P, dim); 0 outside (constant mode)."""
    S = src['S']
    D = S.shape[1]
    st = _strides(S)
    lin = src['lbl_base'][:, None].expand(-1, x.shape[1])
    valid = None
    for d in range(D):
        Sd = S[:, d:d + 1]
        r = torch.floor(x[..., d] + 0.5).long()
        v = (r >= 0) & (r < Sd)
        valid = v if valid is None else valid & v
        lin = lin + torch.minimum(r.clamp(min=0), Sd - 1) * st[:, d:d + 1]
    out = src['lbl'][lin]
    if out.dtype != torch.int32:
        out = out.to(torch.int32)          # the cache stores int16 labels; callers get int32
    return torch.where(valid, out, torch.zeros_like(out))


def _window_reach(recs, rows, geo, tyx, device):
    """The reach words of the source windows that crops of uncached images read, laid out as in the cache: (N, nw)."""
    M, off, mode = geo['M'].numpy().astype(np.float64), geo['off'].numpy().astype(np.float64), geo['mode'].numpy()
    pieces = []
    for i, j in enumerate(rows):
        win, _, _ = _crop_window(M[i], off[i], recs[j][4], tyx, 'constant' if mode[i] == 0 else 'mirror')
        r = recs[j][8][(slice(None),) + win]
        pieces.append(r.reshape(r.shape[0], -1).T)
    return _to_dev(np.ascontiguousarray(np.concatenate(pieces)), device)


def _warp_graph(words, local, src, x, tyx, K, interp):
    """The graph route's counterpart of the label warp, for a batch: an ``affinity_warp.SourceBatch``, still to be resampled
    (with "nearest": the sampled sources). words (N, nw) and local (N,) hold every source; ``x`` (n, P, 2) are the images' own
    sampling points, padding already applied."""
    n = x.shape[0]
    base, hh, ww = src['lbl_base'].view(n, 1, 1), src['S'][:, 0].view(n, 1, 1), src['S'][:, 1].view(n, 1, 1)
    uy, ux = x[..., 0].view(n, *tyx), x[..., 1].view(n, *tyx)
    if interp == 'vote':
        return _aw.SourceBatch(words, local, base, hh, ww, uy, ux, K)
    y, xx = torch.floor(uy + 0.5).long(), torch.floor(ux + 0.5).long()                  # "nearest"
    ok = (y >= 0) & (y < hh) & (xx >= 0) & (xx < ww)
    y, xx = torch.minimum(y.clamp(min=0), hh - 1), torch.minimum(xx.clamp(min=0), ww - 1)
    Rp = words[(base + y * ww + xx).reshape(-1)].view(n, *tyx, -1).permute(0, 3, 1, 2).contiguous() * ok.unsqueeze(1)
    return _aw.GraphSources(Rp, y.to(torch.int32), xx.to(torch.int32), K)


def _warp_images(src, x, C):
    """Bilinear gather of the images at mapped coordinates ``x`` (n, P, dim), (n, C, P). Taps outside the source
    weigh 0 (constant mode; mapped coordinates of the other modes are inside). Index math per axis, then summed
    per corner, to keep the temporaries at (n, P)."""
    S = src['S']
    n, P, D = x.shape
    st = _strides(S)
    taps = []
    for d in range(D):
        Sd = S[:, d:d + 1]
        xd = x[..., d]
        x0f = torch.floor(xd)
        fr = xd - x0f
        i0 = x0f.long()
        i1 = i0 + 1
        w0 = torch.where((i0 >= 0) & (i0 < Sd), 1 - fr, torch.zeros_like(fr))
        w1 = torch.where((i1 >= 0) & (i1 < Sd), fr, torch.zeros_like(fr))
        a0 = torch.minimum(i0.clamp(min=0), Sd - 1) * st[:, d:d + 1]
        a1 = torch.minimum(i1.clamp(min=0), Sd - 1) * st[:, d:d + 1]
        taps.append(((a0, w0), (a1, w1)))
    base = src['img_base'][:, None]
    corners = [(base.expand(-1, P), None)]
    for d in range(D):
        corners = [(a + ad, wd if w is None else w * wd) for a, w in corners for ad, wd in taps[d]]
    if C > 1:
        chan = (torch.arange(C, device=x.device)[None, :] * S.prod(1)[:, None])[:, :, None]     # (n, C, 1)
    acc = None
    for lin, w in corners:
        v = src['img'][lin[:, None, :] + chan] if C > 1 else src['img'][lin][:, None, :]
        acc = w[:, None] * v if acc is None else acc + w[:, None] * v
    return acc


_triton_mode = None


def _get_triton_mode():
    """Triton kernel for the label mode filter (None when Triton is unavailable)."""
    global _triton_mode
    if _triton_mode is not None:
        return _triton_mode or None
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _triton_mode = False
        return None

    @triton.jit
    def _mode_kernel(L, O, total, S0, S1, S2, BLOCK: tl.constexpr):
        # One voxel per lane; its 3 x 3 x 3 neighborhood (2D: S0 = 1, so the off-plane neighbors are outside)
        # is a (BLOCK, 32) tile, -1 outside the crop. Each in-bounds neighbor's label is a candidate whose count
        # is compared in registers; the most frequent wins, ties to the lowest label.
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < total
        i2 = offs % S2
        t = offs // S2
        i1 = t % S1
        i0 = (t // S1) % S0
        k = tl.arange(0, 32)
        dz = k // 9 - 1
        dy = (k // 3) % 3 - 1
        dx = k % 3 - 1
        z = i0[:, None] + dz[None, :]
        y = i1[:, None] + dy[None, :]
        x = i2[:, None] + dx[None, :]
        inb = ((k[None, :] < 27) & (z >= 0) & (z < S0) & (y >= 0) & (y < S1) & (x >= 0) & (x < S2)
               & m[:, None])
        tile = tl.load(L + offs[:, None] + dz[None, :] * (S1 * S2) + dy[None, :] * S2 + dx[None, :],
                       mask=inb, other=-1)
        best_c = tl.full([BLOCK], -2, tl.int32)
        best_v = tl.full([BLOCK], 2147483647, tl.int32)
        for i in tl.static_range(27):
            sel = k[None, :] == i
            vi = tl.sum(tl.where(sel, tile, 0), axis=1)
            ok = tl.sum(tl.where(sel & inb, 1, 0), axis=1) > 0
            c = tl.sum((tile == vi[:, None]).to(tl.int32), axis=1)
            c = tl.where(ok, c, -1)
            better = (c > best_c) | ((c == best_c) & (vi < best_v))
            best_c = tl.where(better, c, best_c)
            best_v = tl.where(better, vi, best_v)
        L0 = tl.load(L + offs, mask=m, other=0)
        res = tl.where(L0 > 0, tl.where(best_v > 0, best_v, L0), L0)
        tl.store(O + offs, res, mask=m)

    def run(lbl):
        B, *sp = lbl.shape
        S0, S1, S2 = ([1] + list(sp)) if len(sp) == 2 else sp
        L = lbl.to(torch.int32).contiguous()
        out = torch.empty_like(L)
        total = L.numel()
        BLOCK = 128
        _mode_kernel[(triton.cdiv(total, BLOCK),)](L, out, total, S0, S1, S2, BLOCK=BLOCK)
        return out.to(lbl.dtype)

    _triton_mode = run
    return run


def _mode_filter(lbl):
    """``augment._mode_filter_batched`` (same result, bit for bit), as one Triton kernel on CUDA when available."""
    run = _get_triton_mode() if (lbl.is_cuda and lbl.ndim - 1 in (2, 3)) else None
    return run(lbl) if run is not None else _mode_filter_batched(lbl)


def _crop_diameter(lbl):
    """Pooled mean object diameter per crop, 2 * dim * area / boundary pixels (x DIAM_GAIN); 1.0 without foreground.
    Crop edges do not count as boundary (as ``edt`` with its default black_border=False)."""
    N, *sp = lbl.shape
    D = len(sp)
    fg = lbl > 0
    bnd = torch.zeros_like(fg)
    for d in range(D):
        a = lbl.narrow(d + 1, 0, sp[d] - 1)
        b = lbl.narrow(d + 1, 1, sp[d] - 1)
        diff = a != b
        bnd.narrow(d + 1, 0, sp[d] - 1).logical_or_(diff)
        bnd.narrow(d + 1, 1, sp[d] - 1).logical_or_(diff)
    bnd &= fg
    A = fg.reshape(N, -1).sum(1).float()
    P = bnd.reshape(N, -1).sum(1).float()
    d = DIAM_GAIN.get(D, 1.0) * 2 * D * A / P.clamp(min=1)
    return torch.where(A > 0, d, torch.ones_like(d))


@functools.cache
def _simplex_batched():
    """ocdkit.noise.simplex_noise_batched, imported on first use: only gpu_augment needs it, and it needs an ocdkit
    0.0.10 or newer."""
    try:
        from ocdkit.noise import simplex_noise_batched
    except ImportError as exc:
        raise ImportError("gpu_augment needs ocdkit with ocdkit.noise (OpenSimplex on the GPU); "
                          "update ocdkit to 0.0.10 or newer") from exc
    return simplex_noise_batched


def _smooth_field(tyx, fs, flip=None):
    """OpenSimplex illumination field (N, C, P) in [0, 1] at scale ``fs`` (N, C), as the CPU path makes it:
    ``rescale(OpenSimplex(seed).noiseDarray(*[arange(s) / fs for s in reversed(tyx)]))`` with a seed in [0, 2^31) per
    channel, plus the dim > 2 contrast correction. ``flip`` (N, dim) evaluates each crop's field at its flipped
    coordinates, as if the field had been flipped with the image afterward."""
    N, C = fs.shape
    D = len(tyx)
    seeds = torch.randint(0, 2 ** 31, (N * C,))                                        # host RNG, as _trandint
    fl = None if flip is None else flip.bool()[:, None, :].expand(N, C, D).reshape(N * C, D)
    v = _simplex_batched()(tyx, fs.reshape(-1), seeds, flip=fl).view(N, C, -1)
    lo, hi = v.amin(-1, keepdim=True), v.amax(-1, keepdim=True)
    field = (v - lo) / (hi - lo).clamp(min=1e-12)                                      # rescale, as the CPU path
    if D > 2:   # simplex noise variance scales as 1/D; correct to match 2D contrast (as the CPU path)
        field = (0.5 + (field - 0.5) * math.sqrt(D / 2)).clamp(0, 1)
    return field


def _intensity_augment(img, lbl, flip, fg, max_shift, tyx, gamma_range, diam=None):
    """Per-channel intensity augmentations for the whole batch. ``img`` (N, C, P), ``lbl`` (N, *tyx). ``diam`` (N,): twice the
    mean object diameter, if known (graph route); otherwise measured on ``lbl``."""
    N, C, P = img.shape
    D = len(tyx)
    dev = img.device
    out = _out_coords(tyx, dev)
    aug = torch.rand(N, C, 8, device=dev) < 0.5
    fgc = fg[:, None]

    def rows(m):
        return m[..., None]

    # [1] Gaussian blur, sigma ~ U(0, sqrt 2), truncate 4, mirror padding: one grouped separable convolution
    R = int(4.0 * math.sqrt(2) + 0.5)
    sigma = torch.rand(N, C, device=dev) * math.sqrt(2)
    xk = torch.arange(-R, R + 1, dtype=torch.float32, device=dev)
    rad = torch.floor(4.0 * sigma + 0.5)
    k = torch.exp(-0.5 * (xk / sigma.clamp(min=1e-6)[..., None]) ** 2) * (xk.abs() <= rad[..., None])
    k = (k / k.sum(-1, keepdim=True)).reshape(N * C, 1, 2 * R + 1)
    conv = _CONV_ND[D]
    v = img.reshape(1, N * C, *tyx)
    for d in range(D):
        pad = [0] * (2 * D)
        pad[2 * (D - 1 - d)] = pad[2 * (D - 1 - d) + 1] = R
        shape = [1] * D
        shape[d] = 2 * R + 1
        v = conv(_F.pad(v, pad, mode='reflect'), k.view(N * C, 1, *shape), groups=N * C)
    img = torch.where(rows(aug[..., 1]), v.reshape(N, C, P), img)

    # [2] Contrast clipping: normalize99 with lower = dpct[1], upper = 100 - dpct[0], dpct ~ triangular(0, 0, 0.1)
    dpct = _tri(0.0, 0.0, 0.1, (N, C, 2), dev)
    ranks = dpct.flip(-1) * ((P - 1) / 100)            # (N, C, 2), counted from the darkest and from the brightest pixel
    below = ranks.floor().long()
    above = ranks.ceil().long()
    wq = ranks - below
    kS = min(P, int(math.ceil(0.001 * (P - 1))) + 2)
    small = torch.topk(img, kS, dim=-1, largest=False, sorted=True).values             # ascending
    large = torch.topk(img, kS, dim=-1, largest=True, sorted=True).values              # descending
    lo = torch.lerp(small.gather(-1, below[..., :1]), small.gather(-1, above[..., :1]), wq[..., :1])
    hi = torch.lerp(large.gather(-1, below[..., 1:]), large.gather(-1, above[..., 1:]), wq[..., 1:])
    den = hi - lo
    ok = (den > 0) & torch.isfinite(den)
    new = torch.where(ok, (img - lo) / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(img)).clamp(0, 1)
    img = torch.where(rows(aug[..., 2] & fgc), new, img)

    # [0] Illumination: linear ramp along a random axis ([7] on) or an OpenSimplex field ([7] off)
    if diam is None:
        diam = 2 * _crop_diameter(lbl)                                                     # old: 2 * diameters(lbl)
    fs = diam[:, None] * _tri(1.0, 1.0, 10.0, (N, C), dev)
    axis = torch.randint(0, D, (N, C), device=dev)
    tyx_t = torch.tensor(tyx, dtype=torch.float32, device=dev)
    gn = (out / (tyx_t - 1).clamp(min=1)).T                                            # (D, P), linspace(0, 1)
    ramp = gn[axis]                                                                    # (N, C, P)
    ramp = torch.where(rows(flip.gather(1, axis).bool()), 1 - ramp, ramp)              # ramp drawn before the flips
    if D in SIMPLEX_DIMS:   # OpenSimplex is defined for 2D to 4D; beyond that the CPU path uses the ramp too
        field = torch.where(rows(aug[..., 7]), ramp, _smooth_field(tyx, fs, flip))
    else:
        field = ramp
    mf = _tri(0.0, 0.0, 1.0, (N, C), dev).sqrt()[..., None]
    mx = img.amax(-1, keepdim=True)
    new = (img + mf) / (mx + mf).clamp(min=1e-8) * (mf + (1.0 - mf) * field)
    img = torch.where(rows(aug[..., 0] & fgc), new, img)

    # [4] Bit shifting by floor(triangular(0, max_shift // 2, max_shift)), max_shift from the image's level count
    shift = torch.floor(_tri(0.0, torch.floor(max_shift / 2), max_shift, (N, C), dev)).to(torch.int32)
    im_int = (img * 65535).clamp(0, 65535).to(torch.int32)
    sh = torch.bitwise_right_shift(im_int, shift[..., None]).float()
    smn = sh.amin(-1, keepdim=True)
    smx = sh.amax(-1, keepdim=True)
    new = ((sh - smn) / (smx - smn + 1e-8)).clamp(0, 1)
    img = torch.where(rows(aug[..., 4] & fgc & (shift > 0)), new, img)

    # [5] Border darkening by U(0, 1)
    factor = torch.rand(N, C, 1, device=dev)
    img = torch.where(_border_mask(tyx, dev) & rows(aug[..., 5]), img * factor, img)

    # gamma ~ triangular(gamma_range[0], 1, gamma_range[1]) after clamping at 0
    gam = _tri(gamma_range[0], 1.0, gamma_range[1], (N, C, 1), dev)
    img = img.clamp(min=0).pow(gam)

    # [3] Multiplicative Gaussian noise, variance ~ triangular(1e-8, 1e-8, 1e-2)
    var = _tri(1e-8, 1e-8, 1e-2, (N, C, 1), dev)
    img = torch.where(rows(aug[..., 3]), (img + img * torch.randn_like(img) * var.sqrt()).clamp(0, 1), img)

    # [6] Salt and pepper on 0.1 % of pixels
    sp = (torch.rand_like(img) < 0.001) & rows(aug[..., 6])
    img = torch.where(sp, torch.randint(0, 2, img.shape, device=dev).float(), img)
    return img


def random_rotate_and_resize_batched(X, Y, scale_range=1., gamma_range=(.75, 2.5), tyx=(224, 224), do_flip=True,
                                     rescale_factor=None, inds=None, nchan=1, allow_blank_masks=False, device=None,
                                     stats=None, cache=None, max_redraw=100, reach=None, reach_K=None,
                                     reach_interp='vote'):
    """Batched GPU ``random_rotate_and_resize`` (see the module docstring for what differs).

    Parameters
    ----------
    X, Y : list of ndarray
        Images ``(nchan, *spatial)`` (or ``(*spatial)`` with one channel) and labels ``(*spatial)``, one per crop.
        With a ``cache``, entries for images already cached may be None (and X, Y may be None if all are).
    scale_range : float, default 1.
        Range of the random scale of each axis, from 1/scale_range to scale_range.
    gamma_range : tuple of float, default (.75, 2.5)
        Range of the random gamma of each channel.
    tyx : tuple of int, default (224, 224)
        Size of the crops, one value per spatial dimension.
    do_flip : bool, default True
        Flip the crops at random.
    rescale_factor : float or list of float, optional
        Factor by which images are resized before the augmentation, one value or one per crop.
    nchan : int, default 1
        Number of image channels.
    allow_blank_masks : bool, default False
        If False, crops with blank labels are drawn again.
    device : torch.device, optional
        Device to run on, ``'cuda'`` if None.
    inds : list of hashable, optional
        Cache keys (dataset indices), one per crop. Required with ``cache``.
    stats : list of dict, optional
        ``augment_stats`` per crop, used when an image is uploaded; computed when missing.
    cache : GpuSourceCache, optional
        Keeps sources on the GPU across calls. Without it the batch's sources are uploaded for this call only.
    max_redraw : int, default 100
        A batch still having blank crops after this many redraws raises ValueError (as the old depth limit).
    reach : list of ndarray, optional
        Graph route (2D): one ``affinity_warp.build_reach`` array per crop (None where cached, like X and Y).
    reach_K : int, optional
        Graph route (2D): the reach window. A ``cache`` must have been made with the same ``reach_K``.
    reach_interp : str, default 'vote'
        Graph route (2D): ``'vote'`` or ``'nearest'``.

    Returns
    -------
    result : Result
        ``images`` float32 ``(N, nchan, *tyx)`` and ``labels`` float32 ``(N, *tyx)`` (integer values) on the
        device (graph route: ``labels`` is an ``affinity_warp.SourceBatch``, or a ``GraphSources`` if some images are not cached); ``scale`` is the mean scale as a 0-d device tensor (no host sync); ``meta`` is None.
    """
    dim = len(tyx)
    tyx = tuple(int(t) for t in tyx)
    device = torch.device(device if device is not None else 'cuda')
    N = len(inds) if inds is not None else len(X)
    if cache is None:
        cache = GpuSourceCache(device, budget_bytes=0, reach_K=reach_K)
        keys = list(range(N))
    else:
        if inds is None:
            raise ValueError('a cache needs inds (one key per crop)')
        keys = list(inds)
    if cache.K != reach_K or (reach_K is not None and dim != 2):
        raise ValueError('the graph route needs 2D crops and a cache made with the same reach_K')
    recs = cache.lookup(keys, X, Y, stats, nchan, dim, reach)
    res_rows = [j for j, r in enumerate(recs) if r[0] == 'res']
    host_rows = [j for j, r in enumerate(recs) if r[0] == 'host']

    if rescale_factor is None:
        rescale = np.ones(N, np.float32)
    elif np.isscalar(rescale_factor):
        rescale = np.full(N, rescale_factor, np.float32)
    else:
        rescale = np.asarray(rescale_factor, np.float32)
    S_np = np.array([_rec_shape(r) for r in recs], np.int64)
    fg_np = np.array([r[1][4] if r[0] == 'res' else r[5] for r in recs], np.float32)
    nv = np.array([r[1][5] if r[0] == 'res' else r[6] for r in recs], np.float64)      # (N, C)
    max_shift = np.maximum(0, np.minimum(14, np.ceil(np.log2(np.maximum(nv, 1))) - 3)).astype(np.float32)
    small = _to_dev(np.concatenate([fg_np, max_shift.ravel()]), device)
    fg, max_shift_t = small[:N] > 0, small[N:].view(N, nchan)
    out = _out_coords(tyx, device)
    P = out.shape[0]
    S_c = torch.from_numpy(S_np).float()
    resc_c = torch.from_numpy(rescale)
    tyx_c = torch.tensor(tyx, dtype=torch.float32)

    # The geometry is drawn on the host (a few numbers per crop), so the source window of every crop is known
    # without a device sync; the device only uses it.
    def labels_for(rows, geo):
        """Warped labels (len(rows), P) for batch rows ``rows`` with host geometry ``geo``."""
        pos_r = [i for i, j in enumerate(rows) if recs[j][0] == 'res']
        pos_h = [i for i, j in enumerate(rows) if recs[j][0] == 'host']
        lab = torch.empty(len(rows), P, dtype=torch.int32, device=device)
        for pos, is_res in ((pos_r, True), (pos_h, False)):
            if not pos:
                continue
            rr = [rows[i] for i in pos]
            gg = _geo_rows(geo, pos)
            src = _arena_src(cache, recs, rr, device) if is_res else _window_src(recs, rr, gg, tyx, device, False)
            l_ = _warp_labels(src, _source_coords(out, _geo_to(gg, device), src))
            if len(pos) == len(rows):
                return l_
            lab[torch.as_tensor(pos, device=device)] = l_
        return lab

    g = _draw_geometry(N, S_c, resc_c, tyx_c, scale_range, do_flip, 'cpu')
    lbl = labels_for(list(range(N)), g)                                                # (N, P) int32

    # Blank crops (one label value) are redrawn, only those, until none is left. Each round draws several
    # candidates per blank crop and keeps the first non-blank one: the same distribution as redrawing one at a
    # time (rejection sampling), in fewer rounds. One host sync per round; a batch without blanks costs one.
    global LAST_REDRAW_ROUNDS
    LAST_REDRAW_ROUNDS = 0
    if not allow_blank_masks:
        blank_rows = np.nonzero((lbl.amax(1) == lbl.amin(1)).cpu().numpy())[0]
        tries = 0
        while blank_rows.size:
            if tries > max_redraw:
                bad = blank_rows.tolist()
                raise ValueError(f'Sparse or over-dense image detected: {tries} random crops of {tyx} pixels had no cells, or '
                                 f'nothing but one cell. Training images (counted from 0): {[keys[i] for i in bad]}, '
                                 f'rescale_factor {rescale[bad]}. Check their labels, use larger crops (tyx), or train on '
                                 'such crops too with allow_blank_masks=True (--allow_blank_masks).')
            r = blank_rows.size
            host_blank = any(recs[j][0] == 'host' for j in blank_rows)
            M = 2 if host_blank else max(2, min(8, 32 // r))      # host candidates upload a window each
            cand = np.repeat(blank_rows, M)
            g2 = _draw_geometry(r * M, S_c[cand], resc_c[cand], tyx_c, scale_range, do_flip, 'cpu')
            l2 = labels_for(cand.tolist(), g2)
            ok = (l2.amax(1) != l2.amin(1)).view(r, M).cpu().numpy()
            sel = np.arange(r) * M + ok.argmax(1)                  # first non-blank candidate
            for kk in g:
                g[kk][blank_rows] = g2[kk][sel]
            lbl[torch.as_tensor(blank_rows, device=device)] = l2[torch.as_tensor(sel, device=device)]
            blank_rows = blank_rows[~ok.any(1)]
            tries += M
            LAST_REDRAW_ROUNDS += 1

    gd = _geo_to(g, device)
    graph = reach_K is not None
    if not graph:
        lbl = _mode_filter(lbl.view(N, *tyx))                                      # commutes with the flips
    if not host_rows:
        src = _arena_src(cache, recs, res_rows, device)
        x = _source_coords(out, gd, src)
        img = _warp_images(src, x, nchan)                                           # (N, C, P)
        if graph:
            G = _warp_graph(cache.words.view(-1, cache.nw), cache.local, src, x, tyx, reach_K, reach_interp)
    else:
        img = torch.empty(N, nchan, P, dtype=torch.float32, device=device)
        G = None
        for rows, is_res in ((res_rows, True), (host_rows, False)):
            if not rows:
                continue
            src = (_arena_src(cache, recs, rows, device) if is_res else
                   _window_src(recs, rows, _geo_rows(g, rows), tyx, device, True))
            rows_t = torch.as_tensor(rows, device=device)
            x = _source_coords(out, _geo_rows(gd, rows_t), src)
            img[rows_t] = _warp_images(src, x, nchan)
            if graph:
                if is_res:
                    w, loc = cache.words.view(-1, cache.nw), cache.local
                else:       # one offset per pixel: the uploaded image windows are laid out (nchan, h, w)
                    w = _window_reach(recs, rows, _geo_rows(g, rows), tyx, device)
                    loc = _aw._local9(w.T, reach_K)
                    src = dict(src, lbl_base=src['img_base'] // nchan)
                part = _warp_graph(w, loc, src, x, tyx, reach_K, reach_interp).sources()
                part = [t for t in (part.Rp, part.yp, part.xp, part.uy, part.ux) if t is not None]
                if G is None:
                    G = tuple(torch.empty((N,) + t.shape[1:], dtype=t.dtype, device=device) for t in part)
                for dst, t in zip(G, part):
                    dst[rows_t] = t
        if graph:       # crops of images that are not on the GPU: their windows are resampled here, group by group
            G = _aw.GraphSources(*G[:3], reach_K, *G[3:])
    diam = None
    if graph:
        d0 = np.array([r[1][6] if r[0] == 'res' else r[7] for r in recs], np.float32)
        diam = _to_dev(d0, device) * gd['scale'].mean(1)
    img = _intensity_augment(img, lbl, gd['flip'], fg, max_shift_t, tyx, gamma_range, diam)
    labels = G if graph else lbl.float()
    return Result(images=img.view(N, nchan, *tyx), labels=labels, scale=gd['scale'].mean(), meta=None)


class BatchedAugment:
    """Training-loop hook for ``gpu_augment``: augments a batch of dataset indices on the GPU.

    Held by the model during one training run (not by the dataset, which is copied into dataloader workers).
    The dataset is put in raw-fetch mode (``train_set.raw_fetch``), so workers, if any, only fetch arrays;
    images already in the GPU cache are not fetched at all.
    """

    def __init__(self, dataset, device, budget_bytes=None):
        self.ds = dataset
        self.device = torch.device(device)
        self.K = dataset._reach_K if getattr(dataset, 'graph_aug', False) else None      # graph route
        self.cache = GpuSourceCache(self.device, budget_bytes, reach_K=self.K)

    def __call__(self, inds, images=None, labels=None):
        """Returns ``(images, masks)``: a float32 device tensor ``(N, nchan, *tyx)`` and float32 numpy labels
        (graph route: a ``SourceBatch`` or ``GraphSources`` on the device)."""
        ds = self.ds
        inds = list(inds)
        need = self.cache.missing(inds)
        X = Y = st = R = None
        if need:
            if images is not None:
                got = {i: (a, b) for i, a, b in zip(inds, images, labels)}
            else:
                imgs, lbls = ds._get_batch_arrays(need)
                got = dict(zip(need, zip(imgs, lbls)))
            stcache = ds.__dict__.setdefault('_aug_stats', {})
            X, Y, st, R = [], [], [], []
            for i in inds:
                if i in got and i in need:
                    a, b = got[i]
                    s = stcache.get(i)
                    if s is None:
                        a2 = np.asarray(a)
                        s = stcache[i] = augment_stats(a2[None] if a2.ndim == len(ds.tyx) else a2, b)
                    X.append(a)
                    Y.append(b)
                    st.append(s)
                    R.append(None if self.K is None else ds._get_reach(i, b, ds.links[i]))
                else:
                    X.append(None)
                    Y.append(None)
                    st.append(None)
                    R.append(None)
        rsc = np.array([ds.rescale_factor[i] for i in inds]) if ds.do_rescale else None
        res = random_rotate_and_resize_batched(
            X, Y, scale_range=ds.scale_range, gamma_range=ds.gamma_range, tyx=ds.tyx, do_flip=ds.do_flip,
            rescale_factor=rsc, inds=inds, nchan=ds.nchan, allow_blank_masks=ds.allow_blank_masks,
            device=self.device, stats=st, cache=self.cache, reach=R, reach_K=self.K,
            reach_interp=getattr(ds, 'graph_interp', 'vote'))
        return res.images, (res.labels.cpu().numpy() if self.K is None else res.labels)
