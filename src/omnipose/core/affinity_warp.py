"""Augment the affinity graph directly (the "graph route" of training-target generation, 2D).

Labels + links stay the storage and editing format. Once per training image they become the SOURCE GRAPH (two neighboring
pixels are connected when they have the same label or linked labels), and from then on only the graph is warped. Labels and
links never pass through the augmentation, so there is no label resampling, no mode filter, no label concatenation, and no
label-and-link comparison per batch. Self-contact needs no special handling: it is just a pair of foreground neighbors that
are not connected.

Pull-back rule. An augmentation gives, for every output pixel p, one source pixel s(p) (see "Interpolation" below). Two
neighboring output pixels p and q are connected in the new graph iff s(p) and s(q) are joined in the source graph by a SHORTEST
path, max(|dy|, |dx|) hops for the source offset d = s(q) - s(p):

    d = 0        same source pixel (upscaling): connected, if foreground
    |d| = 1      neighbors in the source: that source edge
    |d| = 2..K   (downscaling) a shortest path exists: one bit of the REACH word of s(p)

The reach word of a source pixel packs one bit per offset in its (2K+1)^2 window: "reachable by a shortest path". The center
bit is "foreground"; the 8 bits around it are the affinity graph itself. It is built once per image (``build_reach``). Per
batch the work is choosing s(p), one gather, and bit tests (``warp_affinity``). Only shortest paths count: one hop of slack
triples the false connections at hairpin tips.

Interpolation. s(p) is chosen by a coverage vote over the four source pixels around the sample point (``vote_sources``): the
pixel is foreground when cells cover at least half of it, and it belongs to the connected group of source pixels that covers
the most. What is still a spur or a notch afterward is decided again from its neighbors on the output grid (``redecide``). A
pixel is only ever given a source pixel and connections are always read from the source graph, so nothing is connected
across an original boundary. (``interp="nearest"`` keeps the plain nearest-neighbor pull-back, which leaves one-pixel bumps
and spurs along every outline and contact.)

Window size. Output neighbors land at most ceil(sqrt(2) / s) source pixels apart at scale s, so K = ``required_window``, plus
one for the vote (its s(p) can sit one pixel farther from the sample point). A window that is too small drops (diagonal)
connections of strongly downscaled crops; it never adds one.

Exactness tests: ``tests/test_affinity_warp.py``.

Entry points
    build_reach(labels, links, K)            once per image (numpy int64, shape (nw, H, W))
    crop_sources_torch / crop_sources_numpy  per crop: (Rp, yp, xp) on the output grid (device path: a LazyVote, voted per batch)
    GraphSources                             the batch handed from the loader to the train loop in place of labels
    graph_to_flows_batch(src, device)        same Result as flows.masks_to_flows_batch's GPU path

The label route this replaces is tagged ``LABEL-ROUTE`` wherever the two paths branch (transforms/augment.py, data/train.py,
models/train.py). Removing it later is: delete those branches, ``flows.concatenate_labels``, the label fast path of
``flows.masks_to_flows_batch``, and the mode filters in augment.py.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .. import utils
from ..utils import Result
from .affinity import compute_affinity_gpu, affinity_to_boundary_gpu
from . import graph_triton as _gt      # the heavy steps below as kernels for NVIDIA and Apple GPUs; same results, torch otherwise

STEPS = [tuple(int(v) for v in s) for s in utils.kernel_setup(2)[0]]    # 9 steps, center at index 4
CENTER = STEPS.index((0, 0))
NB = [k for k in range(9) if k != CENTER]
BITS_PER_WORD = 62
K_MAX = 6
_INF = 200


def required_window(scale_range: float, rescale_max: float = 1.0) -> int:
    """Reach window K needed so that no crop's output neighbors fall outside it.

    This is ceil(sqrt(2) / smallest scale), where the
    augmentation draws per-axis scales in [min(r, 1/r), max(r, 1/r)] / rescale (see augment.random_crop_warp)."""
    r = float(scale_range)
    s_min = (min(r, 1.0 / r) if r > 0 else 1.0) / max(float(rescale_max), 1e-6)
    return int(max(1, np.ceil(np.sqrt(2.0) / s_min - 1e-9)))


# ----------------------------------------------------------------------------- once per image
def source_graph(labels: np.ndarray, links=None) -> np.ndarray:
    """labels (+ links) -> (9, H, W) bool, with omnipose's own rule (compute_affinity_gpu on the CPU)."""
    lab = torch.from_numpy(np.ascontiguousarray(labels).astype(np.int64))
    return compute_affinity_gpu(lab, np.array(STEPS), links=links if links else None).numpy()


def _reach_fast(G: np.ndarray, fg: np.ndarray, K: int) -> np.ndarray:
    """Reach words by bit-parallel propagation (one uint64 per pixel, K <= 3). Round k adds every offset reachable within k
    hops: a pixel takes its neighbor's set, moved by the step, wherever that source edge exists. Ring-k offsets need at least
    k hops, so taking them from round k keeps shortest paths only."""
    W2 = 2 * K + 1
    assert W2 * W2 <= BITS_PER_WORD
    H, W = fg.shape
    bit = lambda oy, ox: np.uint64(1) << np.uint64((oy + K) * W2 + (ox + K))
    ring = [np.uint64(0)] * (K + 1)
    for oy in range(-K, K + 1):
        for ox in range(-K, K + 1):
            ring[max(abs(oy), abs(ox))] |= bit(oy, ox)
    keep = {}                                   # offsets that stay inside the window after moving by the step
    for k in NB:
        ay, ax = STEPS[k]; m = np.uint64(0)
        for oy in range(-K, K + 1):
            for ox in range(-K, K + 1):
                if abs(oy + ay) <= K and abs(ox + ax) <= K: m |= bit(oy, ox)
        keep[k] = m
    R = np.where(fg, bit(0, 0), np.uint64(0)).astype(np.uint64)
    out = R.copy()
    for k_round in range(1, K + 1):
        Rn = R.copy()
        for k in NB:
            ay, ax = STEPS[k]
            Ra = np.zeros_like(R)               # the neighbor's set, seen from this pixel
            Ra[max(0, -ay):H - max(0, ay), max(0, -ax):W - max(0, ax)] = R[max(0, ay):H + min(0, ay), max(0, ax):W + min(0, ax)]
            sh = ay * W2 + ax; Ra &= keep[k]
            Ra = (Ra << np.uint64(sh)) if sh > 0 else (Ra >> np.uint64(-sh))
            Rn |= np.where(G[k], Ra, np.uint64(0))
        R = Rn
        out |= R & ring[k_round]
    return out.view(np.int64)[None]


def _reach_rows(G: np.ndarray, fg: np.ndarray, K: int) -> np.ndarray:
    """Reach words for any K by the same bit-parallel propagation as ``_reach_fast``, with the window held as 2K+1 rows of
    2K+1 bits each (uint16) so that it is not limited to one word. Packed into 62-bit words at the end."""
    W2 = 2 * K + 1
    assert W2 <= 16
    H, W = fg.shape; full = np.uint16((1 << W2) - 1)
    ring = np.zeros((K + 1, W2), np.uint16)
    for oy in range(-K, K + 1):
        for ox in range(-K, K + 1):
            ring[max(abs(oy), abs(ox)), oy + K] |= np.uint16(1 << (ox + K))
    R = np.zeros((W2, H, W), np.uint16); R[K] = np.where(fg, np.uint16(1 << K), np.uint16(0))
    out = R.copy()
    for k_round in range(1, K + 1):
        Rn = R.copy()
        for k in NB:
            ay, ax = STEPS[k]
            Ra = np.zeros_like(R)               # the neighbor's set, seen from this pixel, with every offset moved by the step
            Ra[max(0, ay):W2 + min(0, ay), max(0, -ay):H - max(0, ay), max(0, -ax):W - max(0, ax)] = \
                R[max(0, -ay):W2 + min(0, -ay), max(0, ay):H + min(0, ay), max(0, ax):W + min(0, ax)]
            if ax > 0: Ra = (Ra << np.uint16(1)) & full
            elif ax < 0: Ra >>= np.uint16(1)
            Ra[:, ~G[k]] = 0
            Rn |= Ra
        R = Rn
        out |= R & ring[k_round][:, None, None]
    nw = (W2 * W2 + BITS_PER_WORD - 1) // BITS_PER_WORD; mask = np.uint64((1 << BITS_PER_WORD) - 1)
    words = np.zeros((nw, H, W), np.uint64)
    for r in range(W2):
        wi, sh = divmod(r * W2, BITS_PER_WORD); v = out[r].astype(np.uint64)
        words[wi] |= (v << np.uint64(sh)) & mask
        if sh + W2 > BITS_PER_WORD: words[wi + 1] |= v >> np.uint64(BITS_PER_WORD - sh)
    return words.view(np.int64)


def _reach_planes(G: np.ndarray, fg: np.ndarray, K: int) -> np.ndarray:
    """Reach words for any K through a hop-count table (slow, (2K+1)^2 planes): the reference the fast builders are tested against."""
    H, W = fg.shape; W2 = 2 * K + 1
    Gt = torch.from_numpy(G)
    D = torch.full((W2, W2, H, W), _INF, dtype=torch.uint8); D[K, K] = 0
    for _ in range(K):
        Dn = D.clone(); Dp = torch.full((W2, W2, H + 2, W + 2), _INF, dtype=torch.uint8); Dp[:, :, 1:-1, 1:-1] = D
        for k in NB:
            dy, dx = STEPS[k]
            sh = Dp[:, :, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            new = torch.full_like(D, _INF)
            i0, i1 = max(0, dy), min(W2, W2 + dy); j0, j1 = max(0, dx), min(W2, W2 + dx)
            new[i0:i1, j0:j1] = sh[i0 - dy:i1 - dy, j0 - dx:j1 - dx]
            Dn = torch.minimum(Dn, torch.where(Gt[k][None, None] & (new < _INF), new + 1, torch.full_like(new, _INF)))
        D = Dn
    nw = (W2 * W2 + BITS_PER_WORD - 1) // BITS_PER_WORD
    R = torch.zeros((nw, H, W), dtype=torch.int64); fgt = torch.from_numpy(np.ascontiguousarray(fg))
    for iy in range(W2):
        for ix in range(W2):
            cheb = max(abs(iy - K), abs(ix - K)); b = iy * W2 + ix
            ok = fgt if cheb == 0 else (D[iy, ix] <= cheb)
            R[b // BITS_PER_WORD] |= ok.to(torch.int64) << (b % BITS_PER_WORD)
    return R.numpy()


def _line_paths(oy: int, ox: int):
    """The straight digital paths from (0, 0) to (oy, ox): the segment sampled once per step of the longer axis and rounded,
    with both ways of rounding a half (one path when nothing rounds a half). Each step moves to one of the 8 neighbors, so
    every path is a shortest path."""
    n = max(abs(oy), abs(ox)); paths = set()
    for up in (False, True):
        pts = [(0, 0)]
        for t in range(1, n):
            fy, fx = oy * t / n, ox * t / n
            r = (lambda v: int(np.ceil(v - 0.5))) if up else (lambda v: int(np.floor(v + 0.5)))
            pts.append((r(fy), r(fx)))
        pts.append((oy, ox)); paths.add(tuple(pts))
    return list(paths)


def _reach_straight(G: np.ndarray, fg: np.ndarray, K: int) -> np.ndarray:
    """Reach words where an offset of 2 or more is reachable only ALONG THE STRAIGHT LINE: the source graph connects every
    step of a straight digital path from the pixel to that offset (``_line_paths``). A path that bends around the closed end
    of a slit, or around any other gap, does not count, so two new pixels that land on opposite sides of a thin gap are not
    connected. Offsets 0 and 1 are as before (foreground; the source graph's own connections)."""
    H, W = fg.shape; W2 = 2 * K + 1
    Gp = np.zeros((9, H + 2 * K, W + 2 * K), bool); Gp[:, K:K + H, K:K + W] = G
    at = lambda k, dy, dx: Gp[k, K + dy:K + dy + H, K + dx:K + dx + W]               # G[k] at (y + dy, x + dx)
    nw = (W2 * W2 + BITS_PER_WORD - 1) // BITS_PER_WORD; R = np.zeros((nw, H, W), np.int64)
    for oy in range(-K, K + 1):
        for ox in range(-K, K + 1):
            b = (oy + K) * W2 + (ox + K)
            if (oy, ox) == (0, 0): ok = fg
            elif max(abs(oy), abs(ox)) == 1: ok = G[STEPS.index((oy, ox))]
            else:
                ok = np.zeros((H, W), bool)
                for path in _line_paths(oy, ox):
                    m = np.ones((H, W), bool)
                    for (ay, ax), (by, bx) in zip(path[:-1], path[1:]):
                        m &= at(STEPS.index((by - ay, bx - ax)), ay, ax)
                    ok |= m
            R[b // BITS_PER_WORD] |= ok.astype(np.int64) << (b % BITS_PER_WORD)
    return R


def build_reach(labels: np.ndarray, links=None, K: int = 3, G: np.ndarray | None = None, paths: str = "straight") -> np.ndarray:
    """Everything done once per training image: labels + links -> source graph -> reach words, int64 (nw, H, W).
    ``paths``: "straight" (default): offsets of 2 or more count only along the straight line (``_reach_straight``), so no
    connection can cross a gap; "shortest": any shortest path counts (``_reach_fast`` / ``_reach_rows``)."""
    if np.asarray(labels).ndim != 2:
        raise ValueError("the graph route is 2D only")
    G = source_graph(labels, links) if G is None else G
    fg = np.asarray(labels) > 0
    if paths == "straight":
        return _reach_straight(G, fg, K)
    return _reach_fast(G, fg, K) if (2 * K + 1) ** 2 <= BITS_PER_WORD else _reach_rows(G, fg, K)


# ----------------------------------------------------------------------------- per crop
_idx_cache: dict = {}


def _index_image(h, w, device=None):
    """1-based linear pixel index of an (h, w) image (0 is kept for "outside"), cached for the last few shapes."""
    key = (h, w, str(device))
    if key not in _idx_cache:
        if len(_idx_cache) > 16: _idx_cache.clear()
        if device is None:
            _idx_cache[key] = np.arange(1, h * w + 1, dtype=np.float64).reshape(h, w)
        else:
            _idx_cache[key] = torch.arange(1, h * w + 1, dtype=torch.float32, device=device).view(1, 1, h, w)   # exact below 2^24 px
    return _idx_cache[key]


def _vote_table() -> np.ndarray:
    """(1024, 16) float32: for every state of a 2 x 2 block of source pixels (4 foreground bits, then 6 "these two corners
    are connected" bits in the order of ``_PAIRS``), entry [4 * j + k] is 1 when corners j and k are foreground and in the
    same connected group of the block."""
    T = np.zeros((1024, 4, 4), np.float32)
    for c in range(1024):
        f = [(c >> j) & 1 for j in range(4)]; g = list(range(4))
        for p, (j, k) in enumerate(_PAIRS):
            if (c >> (4 + p)) & 1 and f[j] and f[k]:
                a, b = g[j], g[k]; g = [a if v == b else v for v in g]
        for j in range(4):
            for k in range(4):
                T[c, j, k] = float(f[j] and f[k] and g[j] == g[k])
    return T.reshape(1024, 16)


# corners of a block: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right
_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
_PAIR_BIT = [5, 7, 8, 6, 7, 5]                 # where corner j keeps its connection to corner k, in the layout of ``_local9``
_VOTE = _vote_table()
_const_cache: dict = {}
VOTE_THRESHOLD = 0.5
_PAD_CODE = {"zeros": 0, "border": 1, "reflection": 2}


def _const(dev):
    """Small constant tensors of the vote, per device."""
    key = str(dev)
    if key not in _const_cache:
        t = lambda v, dt: torch.tensor(v, dtype=dt, device=dev)
        _const_cache[key] = dict(lut=torch.from_numpy(_VOTE).to(dev), J=t([j for j, _ in _PAIRS], torch.long), Kk=t([k for _, k in _PAIRS], torch.long),
                                 S=t(_PAIR_BIT, torch.int32).view(6, 1, 1, 1), Wf=t([1, 2, 4, 8], torch.int32).view(4, 1, 1, 1),
                                 We=t([16, 32, 64, 128, 256, 512], torch.int32).view(6, 1, 1, 1), tie=t([3e-6, 2e-6, 1e-6, 0.0], torch.float32))
    return _const_cache[key]


def _local9(words: torch.Tensor, K: int) -> torch.Tensor:
    """The 3 x 3 center of the reach window as one small integer per pixel: bit (dy + 1) * 3 + (dx + 1) is "connected to the
    neighbor at (dy, dx)", bit 4 is "foreground". words (nw, ...) int64 -> (...) int32."""
    W2 = 2 * K + 1; out = None
    for r, dy in enumerate((-1, 0, 1)):
        b = (dy + K) * W2 + (K - 1); wi, sh = divmod(b, BITS_PER_WORD)          # three neighboring bits: dx = -1, 0, 1
        if sh + 3 <= BITS_PER_WORD:
            v = (words[wi] >> sh) & 7
        else:
            v = sum((((words[(b + i) // BITS_PER_WORD] >> ((b + i) % BITS_PER_WORD)) & 1) << i) for i in range(3))
        out = (v << (3 * r)) if out is None else (out | (v << (3 * r)))
    return out.to(torch.int32)


def _vote(words, base, hh, ww, uy, ux, pads, K, thresh=None, coords=False, local=None):
    """The vote for a whole batch in one pass. words (nw, N): the reach words of every crop's source window, flattened and laid
    end to end; base, hh, ww (B, 1, 1) long: where each window starts and its shape; uy, ux (B, H, W) float: source coordinates
    in window pixels; pads: one padding name per crop. Returns Rp (B, nw, H, W), yp, xp (B, H, W) int32, and with ``coords``
    also uy, ux (B, H, W) float32: the sampling points in the same window coordinates as yp, xp (padding applied).
    With ``local`` (N,), the precomputed ``_local9`` of every pixel, words is laid out (N, nw) instead: the sources stay on the
    device across batches (``augment_gpu.GpuSourceCache``) and only the sampled pixels are read."""
    dev = words.device; c = _const(dev); nw = words.shape[0 if local is None else 1]; B, H, W = uy.shape
    thresh = VOTE_THRESHOLD if thresh is None else thresh
    codes = [_PAD_CODE[p] for p in pads]
    if any(codes):                      # bring coordinates into the window the way the sampler's padding does
        code = torch.tensor(codes, device=dev).view(B, 1, 1); out = []
        for u, n in ((uy, hh), (ux, ww)):
            hi = (n - 1).to(u.dtype); v = u
            if 1 in codes: v = torch.where(code == 1, torch.minimum(torch.maximum(u, torch.zeros_like(u)), hi), v)
            if 2 in codes:
                per = (2 * hi).clamp(min=1); r = torch.remainder(u, per); r = torch.minimum(torch.where(r > hi, per - r, r), hi)
                v = torch.where(code == 2, r, v)
            out.append(v)
        uy, ux = out
    if local is not None and _gt.usable(words) and uy.dtype == torch.float32:
        out = _gt.vote(words, local, base, hh, ww, uy, ux, _VOTE, thresh - 1e-6)
        return out + (uy, ux) if coords else out
    y0 = torch.floor(uy); x0 = torch.floor(ux); fy = (uy - y0).float(); fx = (ux - x0).float(); y0 = y0.long(); x0 = x0.long()
    Y = torch.stack([y0, y0 + 1]); X = torch.stack([x0, x0 + 1]); zero = torch.zeros_like(hh)
    Yc = torch.minimum(torch.maximum(Y, zero), hh - 1); Xc = torch.minimum(torch.maximum(X, zero), ww - 1)
    valid = ((Yc == Y).unsqueeze(1) & (Xc == X).unsqueeze(0)).reshape(4, B, H, W)                # False: that corner is outside the window
    lin = (base + Yc.unsqueeze(1) * ww + Xc.unsqueeze(0)).reshape(4, B, H, W)
    a = (_local9(words, K) if local is None else local)[lin.reshape(-1)].view(4, B, H, W).to(torch.int32) * valid
    f = (a >> 4) & 1
    e = ((a[c["J"]] >> c["S"]) & 1) & f[c["Kk"]]
    code = (f * c["Wf"]).sum(0) + (e * c["We"]).sum(0)
    mem = c["lut"][code.long().reshape(-1)].view(B, H, W, 4, 4)
    wt = (torch.stack([1 - fy, fy]).unsqueeze(1) * torch.stack([1 - fx, fx]).unsqueeze(0)).reshape(4, B, H, W).permute(1, 2, 3, 0)
    add4 = lambda v: v[..., 0] + v[..., 1] + v[..., 2] + v[..., 3]    # fixed order: the Triton kernel adds the same way
    group = add4(mem * wt.unsqueeze(-2))                             # weight of each corner's group (0 for a background corner)
    own = wt * mem.diagonal(dim1=-2, dim2=-1)                        # a corner's own weight if it is foreground
    j = (group + 1e-3 * own + c["tie"]).argmax(-1)                   # heaviest group, then its heaviest corner, then the first corner
    fg = add4(own) >= thresh - 1e-6
    pick = lin.gather(0, j.unsqueeze(0))[0]
    if local is None: Rp = words[:, pick.reshape(-1)].view(nw, B, H, W).permute(1, 0, 2, 3) * fg.unsqueeze(1)
    else: Rp = words[pick.reshape(-1)].view(B, H, W, nw).permute(0, 3, 1, 2).contiguous() * fg.unsqueeze(1)
    loc = pick - base; yp = loc // ww
    out = (Rp, yp.to(torch.int32), (loc - yp * ww).to(torch.int32))
    return out + (uy.float(), ux.float()) if coords else out


def vote_sources(reach_win: torch.Tensor, uy: torch.Tensor, ux: torch.Tensor, K: int, padding: str = "zeros", thresh: float | None = None):
    """Coverage-vote interpolation of the graph for one crop (replaces the nearest-neighbor pull-back).

    reach_win (nw, h, w) int64; uy, ux (H, W) float source coordinates of the output pixel centers; padding 'zeros' | 'border' |
    'reflection' (about the centers of the edge pixels: torch grid_sample with align_corners=True, scipy 'mirror').
    Returns Rp (nw, H, W) (0 where the output pixel is background), yp, xp (H, W) int32.

    Each output pixel looks at the four source pixels around its sample point, with bilinear weights. Foreground corners are
    grouped by the SOURCE graph (two corners vote together only if the graph connects them inside the block), so the two
    sides of a boundary or of a self-contact are separate groups. The pixel is foreground when the foreground corners cover
    at least ``thresh`` of it; it then belongs to the group with the largest weight, and that group's heaviest corner is its
    source pixel s(p). Connections are read from the source graph between source pixels as before (``warp_affinity``), so
    nothing is connected across an original boundary. Outline bumps fall below the threshold, notches rise above it, and at
    a contact each pixel goes to the side that covers more of it.

    s(p) can sit one source pixel farther from the sample point than with nearest neighbor: the reach window must be
    ``required_window(...) + 1``. On integer coordinates (identity, flips, quarter turns, whole-pixel shifts) the vote is
    the nearest-neighbor pull-back exactly."""
    nw, h, w = reach_win.shape; dev = reach_win.device
    t = lambda v: torch.tensor(v, device=dev).view(1, 1, 1)
    Rp, yp, xp = _vote(reach_win.reshape(nw, -1), t(0), t(h), t(w), uy[None], ux[None], [padding], K, thresh)
    return Rp[0], yp[0], xp[0]


class LazyVote:
    """One crop on the device path, waiting for the batch vote.

    ``GraphSources.stack`` runs ``_vote`` once for all crops: on a graphics processor the cost is the number of
    operations, not the number of pixels. Holds the reach window, the sampling
    grid, and the padding. Indexing gives the nearest-neighbor sources, which the augmentation's blank-crop test reads."""

    def __init__(self, win, grid, padding, near):
        self.win, self.grid, self.padding, self.near = win, grid, padding, near

    def __getitem__(self, i):
        return self.near[i]

    def flipped(self, d):
        """The crop flipped along spatial axis -d."""
        return LazyVote(self.win, torch.flip(self.grid, dims=[-d - 1]), self.padding, tuple(torch.flip(t, dims=[-d]) for t in self.near))


def flip_sources(src, d):
    """Flip one crop's sources along spatial axis -d (tuple of arrays or tensors, or a LazyVote)."""
    if isinstance(src, LazyVote): return src.flipped(d)
    if isinstance(src[0], torch.Tensor): return tuple(torch.flip(t, dims=[-d]) for t in src)
    return tuple(np.flip(a, axis=-d) for a in src)


def _vote_batch(crops, K):
    nw = crops[0].win.shape[0]; dev = crops[0].win.device
    shapes = [c.win.shape[1:] for c in crops]; sizes = [h * w for h, w in shapes]
    t = lambda v: torch.tensor(v, device=dev).view(-1, 1, 1)
    hh, ww, base = t([h for h, _ in shapes]), t([w for _, w in shapes]), t([0] + list(np.cumsum(sizes[:-1])))
    words = torch.cat([c.win.reshape(nw, -1) for c in crops], 1)
    g = torch.cat([c.grid for c in crops])                                                     # (B, H, W, 2), normalized (x, y)
    ux = (g[..., 0] + 1) * (0.5 * (ww - 1).clamp(min=1)); uy = (g[..., 1] + 1) * (0.5 * (hh - 1).clamp(min=1))
    return _vote(words, base, hh, ww, uy, ux, [c.padding for c in crops], K, coords=True)


def crop_sources_torch(reach_win: torch.Tensor, grid: torch.Tensor, padding_mode: str, K: int = 3, interp: str = "vote"):
    """Device path. reach_win (nw, h, w) int64, grid (1, H, W, 2) from augment._build_grid_nd.
    "nearest": Rp (nw, H, W) int64 (0 where the crop reads outside the source), yp, xp (H, W) int32 source coordinates, with
    the label warp's own sampler. "vote": a ``LazyVote`` (the vote itself runs once per batch, in ``GraphSources.stack``)."""
    nw, h, w = reach_win.shape
    P = F.grid_sample(_index_image(h, w, reach_win.device), grid, mode="nearest", padding_mode=padding_mode, align_corners=True)[0, 0]
    P = P.round().long(); valid = P > 0; Pc = (P - 1).clamp_(min=0)
    Rp = reach_win.reshape(nw, -1)[:, Pc.reshape(-1)].view(nw, *P.shape) * valid
    near = (Rp, (Pc // w).to(torch.int32), (Pc % w).to(torch.int32))
    return LazyVote(reach_win, grid, padding_mode, near) if interp == "vote" else near


_SCIPY_PAD = {"constant": "zeros", "nearest": "border", "mirror": "reflection"}


def crop_sources_numpy(reach: np.ndarray, M_inv, tyx, offset, mode: str, K: int = 3, interp: str = "vote"):
    """Host path (DataLoader workers): the same as crop_sources_torch, on the CPU.

    Follows scipy's conventions for the affine map and the padding (``mode`` 'constant' | 'nearest' | 'mirror').
    "nearest" interpolation is scipy's order-0 affine_transform, as the CPU label warp."""
    nw, h, w = reach.shape
    if interp == "vote":
        M = np.asarray(M_inv, np.float64); off = np.asarray(offset, np.float64)
        oy, ox = np.meshgrid(np.arange(tyx[0], dtype=np.float64), np.arange(tyx[1], dtype=np.float64), indexing="ij")
        uy = M[0, 0] * oy + M[0, 1] * ox + off[0]; ux = M[1, 0] * oy + M[1, 1] * ox + off[1]
        t = lambda v: torch.tensor(v).view(1, 1, 1)
        out = _vote(torch.from_numpy(np.ascontiguousarray(reach)).reshape(nw, -1), t(0), t(h), t(w), torch.from_numpy(uy)[None], torch.from_numpy(ux)[None],
                    [_SCIPY_PAD[mode]], K, coords=True)
        return tuple(v[0].numpy() for v in out)                                      # Rp, yp, xp, uy, ux (the sampling points go to the cleanup)
    from scipy.ndimage import affine_transform
    P = np.rint(affine_transform(_index_image(h, w), M_inv, offset=offset, output_shape=tuple(tyx), order=0, mode=mode, cval=0.0)).astype(np.int64)
    valid = P > 0; Pc = np.maximum(P - 1, 0)
    Rp = reach.reshape(nw, -1)[:, Pc.ravel()].reshape((nw,) + tuple(tyx)) * valid
    return Rp, (Pc // w).astype(np.int32), (Pc % w).astype(np.int32)


def blank_proxy(src):
    """A (H, W) array that is uniform exactly when the crop is blank: the sum of the reach words.

    Blank in the label route's sense: all background, or the interior of one object. Used only for the blank-crop test and "any foreground"."""
    return src[0].sum(0)


class GraphSources:
    """A batch of crops in graph form: what the loader hands the train loop in place of warped labels.
    Rp (B, nw, H, W) int64, yp, xp (B, H, W) int32, numpy (from workers) or torch (device path); K the reach window.
    uy, ux (B, H, W) float32, optional: each output pixel's sampling point in the same source coordinates as yp, xp. With
    them the cleanup (``complete_rule``) can ask how much of a new pixel the original object covers."""

    def __init__(self, Rp, yp, xp, K, uy=None, ux=None):
        self.Rp, self.yp, self.xp, self.K, self.uy, self.ux = Rp, yp, xp, int(K), uy, ux

    @classmethod
    def stack(cls, crops, K):
        if isinstance(crops[0], LazyVote):
            return cls._from_vote(_vote_batch(crops, K), K)
        st = torch.stack if isinstance(crops[0][0], torch.Tensor) else np.stack
        co = (st([c[3] for c in crops]), st([c[4] for c in crops])) if len(crops[0]) == 5 else (None, None)
        return cls(st([c[0] for c in crops]), st([c[1] for c in crops]), st([c[2] for c in crops]), K, *co)

    @classmethod
    def _from_vote(cls, out, K):
        return cls(*out[:3], K, *(out[3:5] if len(out) == 5 else (None, None)))

    def to(self, device):
        f = lambda a: None if a is None else (a.to(device) if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a)).to(device))
        return GraphSources(f(self.Rp), f(self.yp), f(self.xp), self.K, f(self.uy), f(self.ux))

    def __len__(self):
        return len(self.Rp)

    def sources(self):
        return self


class SourceBatch:
    """A batch of crops of images whose graphs are on the GPU: the original graphs and where each output pixel samples them.
    Nothing has been resampled yet; ``resample_graph`` turns this into the finished graph in one operation.
    words (N, nw) int64, local (N,) int16: every source image's reach words and their 3 x 3 centers, end to end; base, hh, ww
    (B, 1, 1): where each crop's source starts, and its shape; uy, ux (B, H, W): sampling points, padding applied."""

    def __init__(self, words, local, base, hh, ww, uy, ux, K):
        self.words, self.local, self.K = words, local, int(K); self.points = (base, hh, ww, uy, ux)

    def __len__(self):
        return len(self.points[3])

    def to(self, device):
        """The sources stay where they are: this batch is only ever used on the device that holds them."""
        if self.words.device.type != torch.device(device).type:
            raise ValueError(f"the source graphs are on {self.words.device}, not on {device}")
        return self

    def sources(self):
        """The coverage vote alone, as a ``GraphSources`` (tests, figures, and the cleanups kept for comparison)."""
        base, hh, ww, uy, ux = self.points
        return GraphSources._from_vote(_vote(self.words, base, hh, ww, uy, ux, ["zeros"] * len(self), self.K, coords=True, local=self.local), self.K)


# ----------------------------------------------------------------------------- per batch
_FWD = [k for k in NB if k > CENTER]                  # (0, 1), (1, -1), (1, 0), (1, 1): one direction of every pair


def _forward_edges(Rp: torch.Tensor, yp: torch.Tensor, xp: torch.Tensor, K: int):
    """The connections of every pixel toward its four forward neighbors (``_FWD``), inside the frame only.
    Returns E (4, B, H, W) bool and the foreground (B, H, W). A connection is the same from both ends, so these four
    planes hold the whole graph: the bit tests run once per pair of pixels, not twice."""
    B, nw, H, W = Rp.shape; W2 = 2 * K + 1; cb = K * W2 + K
    fg = ((Rp[:, cb // BITS_PER_WORD] >> (cb % BITS_PER_WORD)) & 1).bool()
    E = []
    for k in _FWD:
        dy, dx = STEPS[k]
        ps = (slice(None), slice(0, H - dy), slice(max(0, -dx), W - max(0, dx)))            # p, where p + step is in the frame
        qs = (slice(None), slice(dy, H), slice(max(0, dx), W + min(0, dx)))                 # q = p + step
        oy = yp[qs] - yp[ps]; ox = xp[qs] - xp[ps]
        ok = (oy.abs() <= K) & (ox.abs() <= K)
        bit = ((oy + K) * W2 + (ox + K)).clamp_(0, W2 * W2 - 1).long()
        word = Rp[ps[0], 0, ps[1], ps[2]] if nw == 1 else Rp[ps[0], :, ps[1], ps[2]].gather(1, (bit // BITS_PER_WORD).unsqueeze(1)).squeeze(1)
        e = ((word >> (bit % BITS_PER_WORD)) & 1).bool() & ok & fg[qs]
        E.append(F.pad(e, (max(0, -dx), max(0, dx), 0, dy)))
    return torch.stack(E), fg


_edge_cache: dict = {}


def _assemble(E: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    """Forward connections (4, B, H, W) -> the full graph (9, B, H, W) in the layout of ``compute_affinity_gpu``: a neighbor
    outside the frame is clamped per axis (replicate), so there a pixel is connected to itself, or along the frame edge."""
    _, B, H, W = E.shape; dev = E.device; key = (H, W, str(dev))
    if key not in _edge_cache:
        if len(_edge_cache) > 8: _edge_cache.clear()
        ry = torch.arange(H, device=dev).view(1, H, 1); rx = torch.arange(W, device=dev).view(1, 1, W)
        _edge_cache[key] = {-1: (ry == 0, rx == 0), 1: (ry == H - 1, rx == W - 1)}
    I = [None] * 9
    for i, k in enumerate(_FWD):
        dy, dx = STEPS[k]; I[k] = E[i]; I[8 - k] = _at(E[i], -dy, -dx)                       # the same connection from the other end
    out = [None] * 9; out[CENTER] = torch.zeros_like(fg)
    for k in NB:
        dy, dx = STEPS[k]
        oy = _edge_cache[key][dy][0] if dy else None; ox = _edge_cache[key][dx][1] if dx else None
        if oy is None: out[k] = I[k] | (ox & fg)
        elif ox is None: out[k] = I[k] | (oy & fg)
        else: out[k] = I[k] | (oy & ox & fg) | (oy & ~ox & I[STEPS.index((0, dx))]) | (~oy & ox & I[STEPS.index((dy, 0))])
    return torch.stack(out)


def warp_affinity(Rp: torch.Tensor, yp: torch.Tensor, xp: torch.Tensor, K: int):
    """Rp (B, nw, H, W) int64, yp, xp (B, H, W) int32 -> affinity (9, B, H, W) bool, foreground (B, H, W) bool.
    A neighbor outside the frame is clamped per axis (replicate), exactly as compute_affinity_gpu treats one crop.
    (``_assemble(*_forward_edges(...))`` gives the same graph from four directions; it is not faster for a plain read, but
    ``block_rule`` works on the four forward planes.)"""
    if _gt.usable(Rp): return _gt.warp_affinity(Rp, yp, xp, K)
    B, nw, H, W = Rp.shape; W2 = 2 * K + 1; cb = K * W2 + K; dev = Rp.device
    fg = ((Rp[:, cb // BITS_PER_WORD] >> (cb % BITS_PER_WORD)) & 1).bool()
    aff = torch.zeros((9, B, H, W), dtype=torch.bool, device=dev)
    ar_y = torch.arange(H, device=dev); ar_x = torch.arange(W, device=dev)
    for k in NB:
        dy, dx = STEPS[k]
        iy = (ar_y + dy).clamp_(0, H - 1); ix = (ar_x + dx).clamp_(0, W - 1)
        oy = yp.index_select(1, iy).index_select(2, ix) - yp; ox = xp.index_select(1, iy).index_select(2, ix) - xp
        ok = (oy.abs() <= K) & (ox.abs() <= K)
        bit = ((oy + K) * W2 + (ox + K)).clamp_(0, W2 * W2 - 1); word = Rp[:, 0]
        for q in range(1, nw): word = torch.where(bit >= q * BITS_PER_WORD, Rp[:, q], word)
        aff[k] = ((word >> (bit % BITS_PER_WORD)) & 1).bool() & ok & fg.index_select(1, iy).index_select(2, ix)
    return aff, fg


def _reach_bit(R, oy, ox, K):
    """Bit of reach words R (..., nw) for offsets oy, ox (...): False outside the window."""
    W2 = 2 * K + 1; ok = (oy.abs() <= K) & (ox.abs() <= K)
    bit = ((oy + K) * W2 + (ox + K)).clamp(0, W2 * W2 - 1).long()
    word = R[..., 0] if R.shape[-1] == 1 else R.gather(-1, (bit // BITS_PER_WORD).unsqueeze(-1)).squeeze(-1)
    return ((word >> (bit % BITS_PER_WORD)) & 1).bool() & ok


def _refresh(aff, fg, Rp, yp, xp, K, b, y, x):
    """``warp_affinity`` again, in place, for the listed pixels only (b, y, x: index vectors, repeats allowed): their foreground
    flag and their 8 outgoing connections. A listed pixel left with no connection inside the frame is deleted."""
    B, nw, H, W = Rp.shape; W2 = 2 * K + 1; cb = K * W2 + K; dev = Rp.device
    if not b.numel(): return aff, fg
    fg[b, y, x] = ((Rp[b, cb // BITS_PER_WORD, y, x] >> (cb % BITS_PER_WORD)) & 1).bool()
    ks = torch.tensor(NB, device=dev).view(8, 1); b8 = b[None]
    uy = y[None] + torch.tensor([STEPS[k][0] for k in NB], device=dev).view(8, 1); ux = x[None] + torch.tensor([STEPS[k][1] for k in NB], device=dev).view(8, 1)
    qy = uy.clamp(0, H - 1); qx = ux.clamp(0, W - 1)                               # replicate, as warp_affinity
    v = _reach_bit(Rp[b, :, y, x].unsqueeze(0).expand(8, -1, -1), (yp[b8, qy, qx] - yp[b, y, x]).long(), (xp[b8, qy, qx] - xp[b, y, x]).long(), K) & fg[b8, qy, qx]
    loose = ~(v & (qy == uy) & (qx == ux)).any(0)
    aff[ks, b8, y, x] = v & ~loose
    fg[b, y, x] = fg[b, y, x] & ~loose
    return aff, fg


_CARDINAL = [k for k in NB if 0 in STEPS[k]]          # the 4 face neighbors, in step order: opposite pairs are (k, reversed k)
_ORDINAL = [k for k in NB if 0 not in STEPS[k]]


def _at(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """x at the neighbor (y + dy, x + dx), False where that neighbor is outside the frame. x (..., H, W) bool."""
    H, W = x.shape[-2:]
    return F.pad(x, (1, 1, 1, 1))[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]


def despur(aff: torch.Tensor, fg: torch.Tensor, max_iter: int = 100, fill: bool = True, outline_only: bool = False):
    """Spur cleanup of a target graph.

    The rule of ``affinity._despur`` (the main pipeline's cleanup of predicted graphs), on the
    dense batched layout (9, B, H, W) and on the device.

    Each round, in the original's order:

    - external spur: a pixel with fewer than 2 face connections: all its connections are cut (both directions)
    - internal spur: a pixel with 2 or more internal face neighbors, two of them opposite: all its connections are made

    Rounds repeat until nothing changes. (The original's third step, the per-candidate boundary cleanup, only restores
    symmetry and drops connections toward background; a target graph has neither problem, so it is a no-op here. Tested
    bit for bit against ``_despur`` in tests/test_affinity_warp.py.)

    Connections that leave the frame (a foreground pixel on the border is connected to itself, see ``warp_affinity``) count
    toward a pixel's connection sums and are not otherwise touched; a pixel left with no connection inside the frame loses
    those too, so it ends fully isolated. Foreground is not changed. Returns (aff, n_rounds)."""
    aff = aff.clone(); n = 0
    opp = {k: STEPS.index((-STEPS[k][0], -STEPS[k][1])) for k in NB}
    valid = {k: _at(fg, *STEPS[k]) & fg for k in NB}                       # the neighbor exists (in frame, foreground)
    vstack = torch.stack([valid[k] for k in NB])
    # outline_only: only pixels with a background face neighbor may be cut (contact lines between cells are left alone)
    faces_bg = torch.stack([~_at(fg, *STEPS[k]) & _at(torch.ones_like(fg), *STEPS[k]) for k in _CARDINAL]).any(0) if outline_only else None
    while n < max_iter:
        csum = aff.sum(0); internal = csum == 8
        ext = (aff[_CARDINAL].sum(0) < 2) & fg
        if outline_only: ext = ext & faces_bg
        inb = torch.stack([_at(internal, *STEPS[k]) for k in _CARDINAL])
        spur_in = (inb.sum(0) > 1) & (inb & inb.flip(0)).any(0) & fg
        if not fill: spur_in = torch.zeros_like(spur_in)                  # cut-only: no connection is ever added
        # nothing left to cut or to fill: stop before the round (one host sync per round)
        inside_now = aff[NB] & vstack
        if not bool(((ext & inside_now.any(0)) | (spur_in & (inside_now != vstack).any(0))).any()): break
        n += 1; before = aff.clone()
        for k in NB:                                                       # ascending, as the original loops non_self
            dy, dx = STEPS[k]
            for value, spur in ((False, ext), (True, spur_in)):
                sel = spur & valid[k]
                aff[k] = torch.where(sel, torch.full_like(sel, value), aff[k])
                hit = _at(sel, -dy, -dx)                                   # the same edge, seen from the neighbor
                aff[opp[k]] = torch.where(hit, torch.full_like(hit, value), aff[opp[k]])
        if torch.equal(aff, before): break
    inside = torch.stack([aff[k] & valid[k] for k in NB]).any(0)
    aff &= inside.unsqueeze(0)                                             # no connection inside the frame: drop the self-connections too
    return aff, n


def stack_for_solver(aff: torch.Tensor, fg: torch.Tensor):
    """Bring a batch of graphs into the concatenated layout the grid solver takes.

    ``(9, B, H, W), (B, H, W)`` -> ``(9, B*H, W), (B*H, W)``, seam rows. At a seam
    omnipose connects a foreground pixel to itself for every step that crosses it."""
    _, B, H, W = aff.shape; a = aff.clone()
    for k in NB:
        dy = STEPS[k][0]
        if dy > 0: a[k, :-1, H - 1, :] = fg[:-1, H - 1, :]
        if dy < 0: a[k, 1:, 0, :] = fg[1:, 0, :]
    return a.reshape(9, B * H, W), fg.reshape(B * H, W), [i * H - 1 for i in range(1, B)], [i * H for i in range(1, B)]


def redecide(Rp: torch.Tensor, yp: torch.Tensor, xp: torch.Tensor, K: int, rounds: int = 1, notch: int = 7, count: bool = False):
    """Second half of the interpolation, on the output grid and for the whole batch.

    Every pixel that is still a spur (a foreground pixel with fewer than 2 face connections) or a notch (a background
    pixel with ``notch`` or more foreground neighbors) after the vote is decided again from its neighbors::

        spur, background neighbors >= neighbors of other cells   deleted
        spur, otherwise                                          takes the source pixel of one of its face neighbors: the
                                                                 one that connects it to the most of its face neighbors
                                                                 (so it lands inside a cell, not as a bump on the other
                                                                 side), ties to the more interior neighbor
        notch                                                    filled the same way

    It is one pass on the graph that has to be read anyway. The spurs and notches are found with a few whole-image
    operations; everything after that touches only those pixels (well under 1% of the image) and their neighbors.
    ``rounds`` > 1 repeats the pass on what the first one leaves.

    A pixel only ever takes another pixel's SOURCE pixel, and all connections are read again from the source graph, so no
    connection can appear across an original boundary and no hole opens in a contact. A pixel left with no connection
    inside the frame is deleted. Rp (B, nw, H, W), yp, xp (B, H, W) are changed in place.
    Returns aff (9, B, H, W), fg (B, H, W), and with ``count`` the number of pixels (deleted, moved, filled), else None."""
    B, nw, H, W = Rp.shape; dev = Rp.device; counts = [0, 0, 0]
    t = lambda v, n: torch.tensor(v, device=dev).view(n, 1)
    DY4, DX4 = t([STEPS[k][0] for k in _CARDINAL], 4), t([STEPS[k][1] for k in _CARDINAL], 4)
    DY8, DX8 = t([STEPS[k][0] for k in NB], 8), t([STEPS[k][1] for k in NB], 8); DY9, DX9 = t([s_[0] for s_ in STEPS], 9), t([s_[1] for s_ in STEPS], 9)
    k4, k8 = t(_CARDINAL, 4), t(NB, 8)
    aff, fg = warp_affinity(Rp, yp, xp, K)
    for _ in range(rounds):
        fp = F.pad(fg, (1, 1, 1, 1))
        nfg = torch.stack([fp[..., 1 + STEPS[k][0]:1 + STEPS[k][0] + H, 1 + STEPS[k][1]:1 + STEPS[k][1] + W] for k in NB]).sum(0)
        flag = (fg & (aff[_CARDINAL].sum(0) < 2)) | (~fg & (nfg >= notch))                    # spurs and notches
        b, y, x = flag.nonzero(as_tuple=True)
        if not b.numel(): break
        b_ = b[None]; isfg = fg[b, y, x]
        # the 8 neighbors: background, own cell, other cells (inside the frame only)
        uy, ux = y[None] + DY8, x[None] + DX8; in8 = (uy >= 0) & (uy < H) & (ux >= 0) & (ux < W)
        f8 = fg[b_, uy.clamp(0, H - 1), ux.clamp(0, W - 1)] & in8; own = aff[k8, b_, y, x] & f8
        n_bg = (in8 & ~f8).sum(0); n_other = f8.sum(0) - own.sum(0)
        # the 4 face neighbors as donors: how many of the pixel's face neighbors each donor's source pixel is connected to
        qy, qx = y[None] + DY4, x[None] + DX4; in4 = (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W); qy = qy.clamp(0, H - 1); qx = qx.clamp(0, W - 1)
        f4 = fg[b_, qy, qx] & in4; sy, sx = yp[b_, qy, qx].long(), xp[b_, qy, qx].long(); R4 = Rp[b_, :, qy, qx]                     # (4, n), (4, n, nw)
        link = _reach_bit(R4.unsqueeze(1).expand(4, 4, -1, -1), sy.unsqueeze(0) - sy.unsqueeze(1), sx.unsqueeze(0) - sx.unsqueeze(1), K) & f4.unsqueeze(0) & f4.unsqueeze(1)
        donor = f4 & ~flag[b_, qy, qx] & ~(aff[k4, b_, y, x] & isfg)                          # stays, and is not the pixel's own cell
        score = torch.where(donor, link.sum(1) * 16 + aff[:, b_, qy, qx].sum(0), torch.full((1,), -1, dtype=torch.long, device=dev))
        best, kb = score.max(0)
        delete = isfg & ((n_bg >= n_other) | (best < 0)); take = ~delete & (best >= 0)
        n_ = torch.arange(b.numel(), device=dev); ty, tx = qy[kb, n_], qx[kb, n_]
        vR, vy, vx = Rp[b, :, ty, tx], yp[b, ty, tx], xp[b, ty, tx]                           # read every donor before writing any pixel
        tk = take.unsqueeze(1)
        Rp[b, :, y, x] = torch.where(tk, vR, Rp[b, :, y, x]) * (~delete).unsqueeze(1)
        yp[b, y, x] = torch.where(take, vy, yp[b, y, x]); xp[b, y, x] = torch.where(take, vx, xp[b, y, x])
        if count: counts[0] += int(delete.sum()); counts[1] += int((take & isfg).sum()); counts[2] += int((take & ~isfg).sum())
        # connections can only have changed at these pixels and next to them
        ry, rx = y[None] + DY9, x[None] + DX9; ok = ((ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)).reshape(-1)
        aff, fg = _refresh(aff, fg, Rp, yp, xp, K, b.repeat(9)[ok], ry.reshape(-1)[ok], rx.reshape(-1)[ok])
    return aff, fg, (tuple(counts) if count else None)


_HALF = [k for k in NB if k < CENTER]                 # one direction of every pair: the rule is symmetric, the other half is a shift


def support_spurs(aff: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    """Spur pixels by the support rule of the mask pipeline.

    The rule (``affinity._get_affinity_torch``, phases 4 and 6) is evaluated once on the given graph,
    every direction in parallel, with no iteration.

        an edge is SUPPORTED when triangles close it: at least 2 of the 4 pixels next to both ends are connected to both ends
        (face edge), or both of the 2 such pixels are (diagonal edge), and each end has at least 3 connections
        a pixel is a SPUR when it has fewer than 2 supported edges (``affinity_to_masks`` drops exactly these)

    Because every test reads the input graph, nothing cascades: on warped target graphs one pass leaves no pixel with fewer
    than 2 face connections and no loose pixel, and a second pass finds nothing (measured, and tested).
    aff (9, B, H, W) bool, symmetric; fg (B, H, W). Returns the spur pixels (B, H, W) bool."""
    H, W = fg.shape[-2:]
    fp = F.pad(fg, (1, 1, 1, 1)); sl = lambda t, dy, dx: t[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    A = aff & torch.stack([sl(fp, *STEPS[k]) for k in range(9)]) & fg          # connections to a foreground pixel inside the frame
    A[CENTER] = False
    keep = A.sum(0, dtype=torch.int8) >= 3
    Ap = F.pad(A, (1, 1, 1, 1)); kp = F.pad(keep, (1, 1, 1, 1)); n = None
    for k in _HALF:
        dy, dx = STEPS[k]; tri = []
        for m in NB:                                                           # r = p + step m, next to q = p + step k as well
            ry, rx = STEPS[m]; qy, qx = ry - dy, rx - dx
            if (qy, qx) != (0, 0) and max(abs(qy), abs(qx)) <= 1:
                tri.append(A[m] & sl(Ap[STEPS.index((qy, qx))], dy, dx))       # p - r and q - r are both connections
        ok = (tri[0] & tri[1]) if len(tri) == 2 else (torch.stack(tri).sum(0, dtype=torch.int8) >= 2)
        e = A[k] & ok & keep & sl(kp, dy, dx)
        c = e.to(torch.int8) + sl(F.pad(e, (1, 1, 1, 1)), -dy, -dx)            # this pixel's edge, and the same edge seen from the other end
        n = c if n is None else n + c
    return fg & (n < 2)


def remove_spurs(aff: torch.Tensor, fg: torch.Tensor):
    """One pass of ``support_spurs``: the spur pixels leave the foreground with all their connections.

    Every other connection of
    the graph is kept as it was (the rule only decides which PIXELS go). Returns aff, fg, and the removed pixels."""
    B, H, W = fg.shape
    gone = support_spurs(aff, fg)
    iy = torch.arange(-1, H + 1, device=fg.device).clamp_(0, H - 1); ix = torch.arange(-1, W + 1, device=fg.device).clamp_(0, W - 1)
    gp = gone.index_select(1, iy).index_select(2, ix)                           # replicate, as warp_affinity clamps a neighbor outside the frame
    to_gone = torch.stack([gp[:, 1 + STEPS[k][0]:1 + STEPS[k][0] + H, 1 + STEPS[k][1]:1 + STEPS[k][1] + W] for k in range(9)])
    return aff & ~gone.unsqueeze(0) & ~to_gone, fg & ~gone, gone


_K_R, _K_D, _K_DR, _K_DL = STEPS.index((0, 1)), STEPS.index((1, 0)), STEPS.index((1, 1)), STEPS.index((1, -1))


def _blocks(E: torch.Tensor):
    """The six connections of every 2 x 2 block from the forward connections E (4, B, H, W), ``_FWD`` order:
    (top, bottom, left, right, diagonal, antidiagonal), each (B, H-1, W-1).
    Block (y, x) holds pixels a = (y, x), b = (y, x+1), c = (y+1, x), d = (y+1, x+1)."""
    r, dl, d, dr = E
    return r[:, :-1, :-1], r[:, 1:, :-1], d[:, :-1, :-1], d[:, :-1, 1:], dr[:, :-1, :-1], dl[:, :-1, 1:]


def solid_blocks(aff: torch.Tensor):
    """Which 2 x 2 blocks of a full graph (9, B, H, W) are SOLID: all six connections present. Returns (B, H-1, W-1)."""
    e = _blocks(aff[_FWD]); return e[0] & e[1] & e[2] & e[3] & e[4] & e[5]


def _in_block(blocks: torch.Tensor) -> torch.Tensor:
    """Pixels that belong to at least one of the given blocks: (B, H-1, W-1) -> (B, H, W)."""
    p = F.pad(blocks, (1, 1, 1, 1)); return p[:, :-1, :-1] | p[:, :-1, 1:] | p[:, 1:, :-1] | p[:, 1:, 1:]


def block_rule(Rp: torch.Tensor, yp: torch.Tensor, xp: torch.Tensor, K: int, count: bool = False, join: bool = True):
    """The warped graph, built from solid blocks only. No iteration; the result provably has no spur.

    A 2 x 2 block of output pixels is SOLID when its four source pixels are foreground and mutually connected in the source
    graph (all six connections). The output keeps exactly the pixels that lie in a solid block::

        keep    a pixel that lies in at least one solid block
        join    a foreground pixel that lies in none, but sits in the corner of three kept, mutually connected pixels,
                takes the source pixel of one of them. That makes the block solid, so the pixel is kept: this is the
                one-pixel bump of one cell into its neighbor, which becomes part of the neighbor instead of a hole
        delete  every other foreground pixel (a bump on a free outline, a strip one pixel wide, a loose pixel)

    Guarantee. Every pixel of the result lies in a solid block, so it has at least 2 face connections and 3 connections in
    all, each closed by a triangle: nothing the support rule or the old spur test would touch. Applying the rule again
    changes nothing: kept pixels keep their sources, so every solid block stays solid, and a joined pixel's block is
    solid by construction. Each decision reads only the first graph, so all pixels are decided in parallel.
    A pixel only ever takes another pixel's source pixel, so no connection can appear across an original boundary.

    Cost. The graph is read once (four directions). Keep, join, and delete are whole-image logical operations on it. Only
    the joined pixels (a small fraction of a percent) have their connections read again.

    ``join=False`` skips the join step: every pixel outside a solid block is deleted (whole-image operations only).

    Rp (B, nw, H, W), yp, xp (B, H, W) are changed in place. Returns aff (9, B, H, W), fg (B, H, W), and with ``count`` the
    number of pixels (deleted, joined)."""
    B, nw, H, W = Rp.shape; dev = Rp.device
    E, fg = _forward_edges(Rp, yp, xp, K)
    top, bot, left, right, dia, anti = _blocks(E)
    kept = _in_block(top & bot & left & right & dia & anti); out = fg & ~kept
    ka, kb, kc, kd = kept[:, :-1, :-1], kept[:, :-1, 1:], kept[:, 1:, :-1], kept[:, 1:, 1:]
    # a corner: three kept, mutually connected pixels of a block, whose fourth pixel is foreground but in no solid block.
    # (the three connected pixels, where the fourth sits in the block, its face neighbor in the block)
    joined = torch.zeros_like(fg); donor_right = torch.zeros_like(fg)
    for ok, (py, px), dx in (((kb & kc & kd & right & bot & anti, (0, 0), 1), (ka & kc & kd & left & bot & dia, (0, 1), -1),
                              (ka & kb & kd & top & right & dia, (1, 0), 1), (ka & kb & kc & top & left & anti, (1, 1), -1)) if join else ()):
        here = F.pad(ok, (px, 1 - px, py, 1 - py)) & out & ~joined                # block (y, x) -> its pixel (y + py, x + px)
        joined = joined | here
        if dx > 0: donor_right = donor_right | here
    delete = out & ~joined
    # deleted pixels leave with all their connections
    dp = F.pad(delete, (1, 1, 1, 1))
    E = E & ~delete.unsqueeze(0) & ~torch.stack([dp[:, 1 + STEPS[k][0]:1 + STEPS[k][0] + H, 1 + STEPS[k][1]:1 + STEPS[k][1] + W] for k in _FWD])
    fg = fg & ~delete; Rp *= (~delete).unsqueeze(1)
    # joined pixels: take the source pixel of the face neighbor in their block, then read their 8 connections.
    # Everything below works on flat pixel indices of the few joined pixels.
    lin = joined.reshape(-1).nonzero().squeeze(1) if join else None
    if join and lin.numel():
        HW = H * W; key = ("join", H, W, str(dev))
        if key not in _edge_cache:
            t = lambda v: torch.tensor(v, device=dev).view(8, 1)
            ry = torch.arange(H, device=dev).view(1, H, 1) + t([STEPS[k][0] for k in NB]).view(8, 1, 1); rx = torch.arange(W, device=dev).view(1, 1, W) + t([STEPS[k][1] for k in NB]).view(8, 1, 1)
            _edge_cache[key] = (t([STEPS[k][0] * W + STEPS[k][1] for k in NB]), t([_FWD.index(k) if k in _FWD else _FWD.index(8 - k) for k in NB]), t([k in _FWD for k in NB]),
                                ((ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)).reshape(8, HW))
        OFF, PLANE, FORWARD, INSIDE = _edge_cache[key]
        ypf, xpf, fgf = yp.reshape(-1), xp.reshape(-1), fg.reshape(-1); Rw = Rp.reshape(B, nw, HW)
        b = torch.div(lin, HW, rounding_mode="floor"); pos = lin - b * HW
        step = donor_right.reshape(-1)[lin].long() * 2 - 1                            # the donor is the pixel to the right, or to the left
        vy, vx, vR = ypf[lin + step], xpf[lin + step], Rw[b, :, pos + step]            # donors are kept pixels: they do not change
        ypf[lin] = vy; xpf[lin] = vx; Rw[b, :, pos] = vR
        inside = INSIDE[:, pos]; nb = torch.where(inside, lin + OFF, lin)             # the 8 neighbors (the pixel itself where outside)
        bits = _reach_bit(vR.unsqueeze(0).expand(8, -1, -1), (ypf[nb] - vy).long(), (xpf[nb] - vx).long(), K) & fgf[nb] & inside
        # a forward connection is stored at the pixel, a backward one at the neighbor. A backward neighbor outside the frame
        # has no slot: write the pixel's own forward connection of the opposite direction there again (same slot, same value).
        bits = torch.where(FORWARD | inside, bits, bits.flip(0))
        E.reshape(-1)[PLANE * (B * HW) + torch.where(FORWARD, lin, nb)] = bits
    return _assemble(E, fg), fg, ((int(delete.sum()), int(joined.sum())) if count else None)


def in_solid_block(aff: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    """Foreground pixels that lie in a solid block of the given graph (the property ``block_rule`` guarantees for all of them)."""
    return fg & _in_block(solid_blocks(aff))


# ----------------------------------------------------------------------------- cleanup: complete before erasing
_RING = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]       # around a pixel; odd positions are face neighbors
_ADJ = {j: [(j - 1) % 8, (j + 1) % 8] + ([(j - 2) % 8, (j + 2) % 8] if j % 2 else []) for j in range(8)}
_FACE = ((-1, 0), (0, -1), (0, 1), (1, 0))


def _groups_around(aff, fg):
    """For every pixel: the number of connected groups among the pixels it is connected to, counting only connections among
    those neighbors themselves (an Euler count on the ring of 8). 1 means removing the pixel leaves its neighbors connected.
    Returns (groups, connected-neighbor masks per ring position)."""
    k = lambda s_: STEPS.index(s_)
    c = [aff[k(s_)] & _at(fg, *s_) for s_ in _RING]
    def edge(i, j):
        (ay, ax), (by, bx) = _RING[i], _RING[j]; return c[i] & c[j] & _at(aff[k((by - ay, bx - ax))], ay, ax)
    link = [edge(i, (i + 1) % 8) for i in range(8)]; chord = {j: edge(j, (j + 2) % 8) for j in (1, 3, 5, 7)}
    i8 = lambda v: v.to(torch.int8)
    V = sum(i8(x) for x in c); E = sum(i8(x) for x in link) + sum(i8(x) for x in chord.values())
    T = sum(i8(link[j] & link[(j + 1) % 8] & chord[j]) for j in (1, 3, 5, 7))
    A = (chord[1] | (link[1] & link[2])) & (chord[3] | (link[3] & link[4])) & (chord[5] | (link[5] & link[6])) & (chord[7] | (link[7] & link[0]))
    return V - E + T + i8(A), c


def spurs_and_bridges(aff, fg):
    """The two things that are wrong with a pixel (a staircase has neither):
    spur    fewer than 2 face connections: a pixel sticking out, or hanging on by a corner
    bridge  the pixels it is connected to fall into 2 or more groups without it: the object is one pixel wide there"""
    sp, br, _ = _flags(aff, fg); return sp, br


def _flags(aff, fg):
    """Spurs, bridges, and the ring masks. Neighbors outside the frame count as copies of the pixel on the frame (the
    clamped lookup ``warp_affinity`` and the flow solver use), so a cell that runs off the edge of the crop is not flagged
    there: past the frame it continues, and the targets treat it that way. (Triton: the ring masks come packed in one uint8.)"""
    if _gt.usable(fg): return _gt.flags(aff, fg)
    B, H, W = fg.shape; dev = fg.device
    iy = torch.arange(-1, H + 1, device=dev).clamp_(0, H - 1); ix = torch.arange(-1, W + 1, device=dev).clamp_(0, W - 1)
    fgp = fg.index_select(1, iy).index_select(2, ix); affp = aff.index_select(2, iy).index_select(3, ix)
    face = sum((affp[STEPS.index(d)] & _at(fgp, *d)).to(torch.int8) for d in _FACE)
    C, c = _groups_around(affp, fgp)
    crop = lambda t: t[..., 1:-1, 1:-1]
    return crop(fgp & (face < 2)), crop(fgp & (C >= 2)), [crop(ci) for ci in c]


_cand_const: dict = {}


def _cand_tables(dev):
    """Index tables of the candidate search, per device: ring offsets, the step index toward each ring neighbor, the step
    between ring neighbors i and j of every ring link, and for every ring position its (up to 4) adjacent positions."""
    key = str(dev)
    if key not in _cand_const:
        t = lambda v: torch.tensor(v, device=dev)
        pairs = [(i, (i + 1) % 8) for i in range(8)] + [(j, (j + 2) % 8) for j in (1, 3, 5, 7)]
        adj = [(_ADJ[j] + [j] * 4)[:4] for j in range(8)]; adj_ok = [[True] * len(_ADJ[j]) + [False] * (4 - len(_ADJ[j])) for j in range(8)]
        _cand_const[key] = dict(RY=t([s_[0] for s_ in _RING]), RX=t([s_[1] for s_ in _RING]), RK=t([STEPS.index(s_) for s_ in _RING]),
                                PI=t([i for i, _ in pairs]), PJ=t([j for _, j in pairs]),
                                PK=t([STEPS.index((_RING[j][0] - _RING[i][0], _RING[j][1] - _RING[i][1])) for i, j in pairs]),
                                ADJ=t(adj), ADJOK=t(adj_ok), IDX=torch.arange(8, device=dev), CARD=(torch.arange(8, device=dev) % 2 == 1),
                                BITS=torch.arange(20, device=dev), SY=t([d[0] for d in STEPS]), SX=t([d[1] for d in STEPS]), NB=t(NB),
                                CY=t([0, 0, 1, 1]), CX=t([0, 1, 0, 1]))
    return _cand_const[key]


def _complete_candidates(aff, fg, sp, br, todo, Rp, yp, xp, K, uy, ux):
    """For every pixel of `todo`: the best background neighbor to add as a copy of it, and how much of that neighbor its
    original object covers. A bridge wants a position that reconnects two of the groups around it, a spur a face neighbor;
    among those the best-covered position wins (a fixed order without sampling points). All 8 positions of all listed
    pixels are evaluated in a handful of batched operations.
    Returns b, y, x, my, mx, cover, ok, own_cover (vectors over the todo pixels)."""
    B, nw, H, W = Rp.shape; dev = Rp.device; c = _cand_tables(dev); b, y, x = todo.nonzero(as_tuple=True); n = b.numel()
    if not n:
        z = torch.zeros(0, dtype=torch.long, device=dev); f0 = torch.zeros(0, device=dev); return z, z, z, z, z, f0, torch.zeros(0, dtype=torch.bool, device=dev), f0
    ry, rx = y[None] + c["RY"][:, None], x[None] + c["RX"][:, None]; inside = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
    ryc, rxc = ry.clamp(0, H - 1), rx.clamp(0, W - 1); b8 = b[None].expand(8, n)
    fgr = fg[b8, ryc, rxc] & inside
    cc = aff[c["RK"][:, None], b8, y[None], x[None]] & fgr                                     # connected ring neighbors (8, n)
    free = inside & ~fg[b8, ryc, rxc]
    I, J = c["PI"], c["PJ"]
    ed = cc[I] & cc[J] & aff[c["PK"][:, None], b[None].expand(12, n), ryc[I], rxc[I]]                        # links among ring neighbors (12, n)
    A = torch.zeros((n, 8, 8), device=dev); A[:, c["IDX"], c["IDX"]] = 1.0
    A[:, I, J] = ed.T.float(); A[:, J, I] = ed.T.float()
    for _ in range(3): A = (A @ A).clamp_(max=1.0)                                             # paths of up to 8 links
    lab = torch.where((A > 0) & cc.T.unsqueeze(1), c["IDX"].view(1, 1, 8), torch.full_like(c["IDX"].view(1, 1, 8), 99)).amin(-1).T   # (8, n)
    lab = torch.where(cc, lab, torch.full_like(lab, 99))
    la = lab[c["ADJ"]]; ok4 = c["ADJOK"].unsqueeze(-1) & cc[c["ADJ"]]                          # (8, 4, n)
    lo = torch.where(ok4, la, torch.full_like(la, 99)).amin(1); hi = torch.where(ok4, la, torch.full_like(la, -1)).amax(1)
    merges = lo < hi; touches = hi >= 0
    if uy is not None:
        cov = _cover_at(Rp, yp, xp, uy, ux, K, b8, y[None].expand(8, n), x[None].expand(8, n), ryc, rxc)
        own = _cover_at(Rp, yp, xp, uy, ux, K, b, y, x, y, x)
    else:
        cov = torch.zeros((8, n), device=dev); own = torch.zeros(n, device=dev)
    is_br = br[b, y, x]; is_sp = sp[b, y, x]; card = c["CARD"][:, None]
    score = 4.0 * (merges & is_br) + 2.0 * (card & is_sp) + cov + 0.001 * card - 0.0001 * c["IDX"][:, None]
    score = torch.where(free & touches & ((merges & is_br) | (card & is_sp)), score, torch.full_like(score, -1.0))
    best, j = score.max(0); n_ = torch.arange(n, device=dev)
    return b, y, x, ryc[j, n_], rxc[j, n_], cov[j, n_], best >= 0, own


def _cover_at(Rp, yp, xp, uy, ux, K, b, y, x, my, mx):
    """How much of new pixel (b, my, mx) the original object of pixel (b, y, x) covers: the bilinear weights of the four source
    pixels around the new pixel's sampling point that the source pixel of (b, y, x) reaches in the source graph.
    Index arrays of any (matching) shape."""
    vy, vx = uy[b, my, mx], ux[b, my, mx]; y0 = torch.floor(vy); x0 = torch.floor(vx); fy = vy - y0; fx = vx - x0
    oy = (y0.long() - yp[b, y, x].long()).unsqueeze(-1) + _cand_tables(vy.device)["CY"]
    ox = (x0.long() - xp[b, y, x].long()).unsqueeze(-1) + _cand_tables(vy.device)["CX"]
    R = Rp.permute(0, 2, 3, 1)[b, y, x].unsqueeze(-2).expand(*oy.shape, Rp.shape[1])           # (..., 4, nw)
    wt = torch.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx], -1)
    v = wt * _reach_bit(R, oy, ox, K)
    return v[..., 0] + v[..., 1] + v[..., 2] + v[..., 3]                                       # fixed order: same bits as _cover_ring


def _refresh_exact(aff, fg, Rp, yp, xp, K, b, y, x):
    """``warp_affinity`` again, in place, for the listed pixels only (their foreground flag and 8 outgoing connections, with
    the same clamped lookups at the frame edge). List a changed pixel together with its 8 neighbors to update both ends."""
    B, nw, H, W = Rp.shape; W2 = 2 * K + 1; cb = K * W2 + K; dev = Rp.device
    if not b.numel(): return aff, fg
    fg[b, y, x] = ((Rp[b, cb // BITS_PER_WORD, y, x] >> (cb % BITS_PER_WORD)) & 1).bool()
    c = _cand_tables(dev); ks = c["NB"].view(8, 1); b8 = b[None]
    qy = (y[None] + c["SY"][c["NB"]].view(8, 1)).clamp_(0, H - 1)
    qx = (x[None] + c["SX"][c["NB"]].view(8, 1)).clamp_(0, W - 1)
    v = _reach_bit(Rp[b, :, y, x].unsqueeze(0).expand(8, -1, -1), (yp[b8, qy, qx] - yp[b, y, x]).long(), (xp[b8, qy, qx] - xp[b, y, x]).long(), K) & fg[b8, qy, qx]
    aff[ks, b8, y, x] = v & fg[b, y, x]
    return aff, fg


def _around(b, y, x, H, W):
    """The listed pixels and their 8 neighbors (inside the frame), as index vectors."""
    dev = b.device; d = torch.tensor(STEPS, device=dev)
    yy = (y[None] + d[:, 0:1]); xx = (x[None] + d[:, 1:2]); ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    return b[None].expand(9, -1)[ok], yy[ok], xx[ok]


def _erase(aff, fg, Rp, gone):
    """Remove pixels with all their connections (dense; clamped lookups at the frame edge, as ``warp_affinity``)."""
    if _gt.usable(fg) and Rp.is_contiguous(): return _gt.erase(aff, fg, Rp, gone)
    B, H, W = fg.shape; dev = fg.device
    iy = torch.arange(-1, H + 1, device=dev).clamp_(0, H - 1); ix = torch.arange(-1, W + 1, device=dev).clamp_(0, W - 1)
    gp = gone.index_select(1, iy).index_select(2, ix)
    to_gone = torch.stack([gp[:, 1 + STEPS[k][0]:1 + STEPS[k][0] + H, 1 + STEPS[k][1]:1 + STEPS[k][1] + W] for k in range(9)])
    Rp *= (~gone).unsqueeze(1)
    return aff & ~gone.unsqueeze(0) & ~to_gone, fg & ~gone


def _join_from(aff, sound, bad):
    """Stage "join" of ``complete_rule``: which pixels take a neighbor's source, and that neighbor's side dx (-1 or 1)."""
    if _gt.usable(bad): return _gt.join_from(aff, sound, bad)
    top, bot, left, right, dia, anti = _blocks([aff[k] for k in _FWD])           # no list index: it would upload a tensor
    ka, kb, kc, kd = sound[:, :-1, :-1], sound[:, :-1, 1:], sound[:, 1:, :-1], sound[:, 1:, 1:]
    joined = torch.zeros_like(bad); side = torch.zeros(bad.shape, dtype=torch.int8, device=bad.device)
    for ok, (py, px), dx in ((kb & kc & kd & right & bot & anti, (0, 0), 1), (ka & kc & kd & left & bot & dia, (0, 1), -1),
                             (ka & kb & kd & top & right & dia, (1, 0), 1), (ka & kb & kc & top & left & anti, (1, 1), -1)):
        here = F.pad(ok, (px, 1 - px, py, 1 - py)) & bad & ~joined; side = torch.where(here, dx, side).to(torch.int8); joined = joined | here
    return joined, side


def _join(aff, sound, bad, Rp, yp, xp):
    """Applies ``_join_from`` in place; returns the joined pixels."""
    joined, side = _join_from(aff, sound, bad); b, y, x = joined.nonzero(as_tuple=True); f = x + side[b, y, x]
    Rp[b, :, y, x] = Rp[b, :, y, f]; yp[b, y, x] = yp[b, y, f]; xp[b, y, x] = xp[b, y, f]
    return joined


def _new_insets(fg, fa, mm):
    """Of the pixels ``mm`` that would be added (``fa``: the foreground with everything added), those next to a one-pixel inset
    that ``fg`` does not have."""
    if _gt.usable(fg): return _gt.new_insets(fg, fa, mm)
    fc = lambda f: sum(_at(f, *d).to(torch.int8) for d in _FACE)
    new = (~fa & (fc(fa) >= 3)) & ~(~fg & (fc(fg) >= 3))
    return mm & torch.stack([_at(new, *d) for d in _FACE]).any(0)


def _erasable(aff, fg, sp, br, c, cand):
    """Of the spurs ``cand``: which can all go at once without hurting a neighbor, and which cannot."""
    if isinstance(c, torch.Tensor): return _gt.erasable(aff, fg, sp, br, c, cand)
    s1, b1 = spurs_and_bridges(aff, fg & ~cand); hurt = (s1 | b1) & ~(sp | br)
    inner = lambda f: torch.stack([aff[k] & _at(f, *STEPS[k]) for k in NB]).any(0) & f     # has a connection inside the crop
    hurt = hurt | (inner(fg) & ~inner(fg & ~cand) & ~cand)                    # would be left with none: stranded on the frame
    unsafe = cand & torch.stack([ci & _at(hurt, *s_) for ci, s_ in zip(c, _RING)]).any(0)
    return cand & ~unsafe, unsafe


def complete_rule(Rp, yp, xp, K, uy=None, ux=None, count=False, notch="veto"):
    """Cleanup of the warped graph: spurs and one-pixel bridges only.

    See ``spurs_and_bridges``; a staircase is left alone. COMPLETING is preferred over erasing where the
    original object supports it. Fixed stages, each decided for all pixels at once; no iteration.

      join    a flagged pixel in the corner of three sound, mutually connected pixels takes one of their source pixels
              (the one-pixel bump of one side of a contact into the other side)
      add     a bridge gets the background neighbor that reconnects two of the groups around it, the one the original
              covers most. A spur gets its best-covered background face neighbor if the original covers the spur and that
              neighbor together by more than half (cover(spur) + cover(neighbor) > 1): then keeping both changes the covered
              area less than erasing the spur. With ``notch="veto"`` (default) a spur is not completed when that would leave
              a new one-pixel inset (a background pixel with 3 or more cell pixels among its 4 face neighbors).
      erase   a spur that is still left is erased if that is safe: with all such spurs gone, none of their neighbors turns
              into a spur or a bridge. A spur that is not safe to erase gets its best face neighbor added instead.

    Pixels on the frame of the crop are never changed, and a neighbor outside the frame counts as a copy of the pixel on the
    frame (as in ``warp_affinity`` and the flow solver): a cell that runs off the crop continues there.
    Every added pixel is a copy of the pixel it supports (it takes that pixel's source pixel), so its connections come from
    the original graph: nothing can be connected across an original boundary, and no gap can be bridged that the original
    does not bridge. uy, ux: the sampling points (``GraphSources``); without them, positions are taken in a fixed order.
    Rp (B, nw, H, W), yp, xp (B, H, W) are changed in place. Returns aff, fg, and with ``count`` (joined, erased, added, left)."""
    B, nw, H, W = Rp.shape
    aff, fg = warp_affinity(Rp, yp, xp, K); sp, br = spurs_and_bridges(aff, fg)
    frame = torch.zeros((1, H, W), dtype=torch.bool, device=fg.device); frame[:, 0] = frame[:, -1] = True; frame[:, :, 0] = frame[:, :, -1] = True
    bad = (sp | br) & ~frame; sound = fg & ~bad                                   # pixels on the frame are left alone: past it, the cell continues
    joined = _join(aff, sound, bad, Rp, yp, xp)
    added = torch.zeros_like(fg); erased = torch.zeros_like(fg); supports = torch.zeros_like(fg)

    def add(b, y, x, my, mx, sel):
        bb, yy, xx, my, mx = b[sel], y[sel], x[sel], my[sel], mx[sel]
        Rp[bb, :, my, mx] = Rp[bb, :, yy, xx]; yp[bb, my, mx] = yp[bb, yy, xx]; xp[bb, my, mx] = xp[bb, yy, xx]; added[bb, my, mx] = True
        supports[bb, yy, xx] = True                                             # a completed pixel is never erased afterward

    # ---- add
    b, y, x, my, mx, cm, ok, cp = _complete_candidates(aff, fg, sp, br, bad & ~joined, Rp, yp, xp, K, uy, ux)
    if b.numel():
        sel = ok & (br[b, y, x] | (cp + cm > 1.0)); is_sp = sel & ~br[b, y, x]
        if notch == "veto":
            fc = lambda f: sum(_at(f, *d).int() for d in _FACE)
            mm = torch.zeros_like(fg); mm[b[is_sp], my[is_sp], mx[is_sp]] = True; mb = torch.zeros_like(fg); mb[b[sel & ~is_sp], my[sel & ~is_sp], mx[sel & ~is_sp]] = True
            fa = fg | mm | mb; new_notch = (~fa & (fc(fa) >= 3)) & ~(~fg & (fc(fg) >= 3))
            badm = mm & torch.stack([_at(new_notch, *d) for d in _FACE]).any(0); sel = sel & ~(is_sp & badm[b, my, mx])
        add(b, y, x, my, mx, sel)
    # ---- erase what is safe to erase, complete the rest (the graph is read once more here; later changes are local)
    aff, fg = warp_affinity(Rp, yp, xp, K); sp2, br2, c = _flags(aff, fg)
    cand = sp2 & ~br2 & ~added & ~supports & ~frame
    erase, unsafe = _erasable(aff, fg, sp2, br2, c, cand); erased |= erase
    aff, fg = _erase(aff, fg, Rp, erase)
    b, y, x, my, mx, cm, ok, _ = _complete_candidates(aff, fg, sp2, br2, unsafe & ~frame, Rp, yp, xp, K, uy, ux)
    if b.numel():
        add(b, y, x, my, mx, ok)
        aff, fg = _refresh_exact(aff, fg, Rp, yp, xp, K, *_around(b[ok], my[ok], mx[ok], H, W))
    if not count: return aff, fg, None
    s3, b3 = spurs_and_bridges(aff, fg)
    return aff, fg, (int(joined.sum()), int(erased.sum()), int(added.sum()), int(((s3 | b3) & ~frame).sum()))   # left: inside the frame


# ---- the same rule with fixed shapes: no index lists, no host sync, so a CUDA graph can hold it
_ring_table_cache: dict = {}


def _ring_table(dev):
    """For every state of the ring of 8 around a pixel (bits 0-7: ring pixel i is connected to the center; 8-15: link
    i to i+1; 16-19: chord 1-3, 3-5, 5-7, 7-1), which ring positions j would, if added, merge two groups (bit j) or touch any
    (bit 8 + j). The lookup form of the closure in ``_complete_candidates``. (2^20,) int32, built once."""
    key = str(dev)
    if key not in _ring_table_cache:
        n = np.arange(1 << 20, dtype=np.int32); cc = [((n >> i) & 1).astype(bool) for i in range(8)]
        pairs = [(i, (i + 1) % 8, 8 + i) for i in range(8)] + [(j, (j + 2) % 8, 16 + q) for q, j in enumerate((1, 3, 5, 7))]
        lab = [np.where(cc[i], i, 99).astype(np.int8) for i in range(8)]
        ed = [(i, j, ((n >> b) & 1).astype(bool) & cc[i] & cc[j]) for i, j, b in pairs]
        for _ in range(8):
            for i, j, e in ed:
                m = np.minimum(lab[i], lab[j]); lab[i] = np.where(e, m, lab[i]); lab[j] = np.where(e, m, lab[j])
        out = np.zeros(1 << 20, np.int32)
        for j in range(8):
            lo = np.minimum.reduce([lab[a] for a in _ADJ[j]]); hi = np.maximum.reduce([np.where(cc[a], lab[a], -1) for a in _ADJ[j]])
            out |= ((lo < hi).astype(np.int32) << j) | ((hi >= 0).astype(np.int32) << (8 + j))
        _ring_table_cache[key] = torch.from_numpy(out).to(dev)
    return _ring_table_cache[key]


LIST_SHARE = 256       # complete_rule_dense: the lists of flagged pixels hold this fraction (1/256) of the batch


def _fixed_list(mask, size):
    """Linear indices of the set pixels of a mask, in reading order, always ``size`` long: (index, live). Unused entries have
    live False and index 0; set pixels beyond ``size`` are left out."""
    m = mask.reshape(-1)
    try:
        i = torch.nonzero_static(m, size=size, fill_value=-1)[:, 0]
    except (AttributeError, NotImplementedError, RuntimeError):                 # this PyTorch has no such kernel for the device: list every pixel
        i = torch.where(m, torch.arange(m.numel(), device=m.device), -1)
    return i.clamp(min=0), i >= 0


def _choose_listed(aff, fg, sp, br, todo, Rp, yp, xp, K, uy, ux, size):
    """``_complete_candidates`` on a list of fixed length. Returns (b, y, x), the chosen neighbor (my, mx), its cover, ok, and
    the pixel's own cover."""
    B, nw, H, W = Rp.shape; c = _cand_tables(fg.device); p, live = _fixed_list(todo, size)
    b, y, x = p // (H * W), (p // W) % H, p % W; b8 = b[None].expand(8, -1)
    ry, rx = y[None] + c["RY"][:, None], x[None] + c["RX"][:, None]; inside = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
    ryc, rxc = ry.clamp(0, H - 1), rx.clamp(0, W - 1); at = fg[b8, ryc, rxc] & inside
    cc = aff[c["RK"][:, None], b8, y[None], x[None]] & at; I, J = c["PI"], c["PJ"]
    ed = cc[I] & cc[J] & aff[c["PK"][:, None], b[None].expand(12, -1), ryc[I], rxc[I]]
    t = _ring_table(fg.device)[(torch.cat([cc, ed]).long() << c["BITS"][:20, None]).sum(0)]
    merges = ((t[None] >> c["BITS"][:8, None]) & 1).bool(); touches = ((t[None] >> c["BITS"][8:16, None]) & 1).bool()
    if uy is not None:
        cov = _cover_at(Rp, yp, xp, uy, ux, K, b8, y[None].expand(8, -1), x[None].expand(8, -1), ryc, rxc)
        own = _cover_at(Rp, yp, xp, uy, ux, K, b, y, x, y, x)
    else:
        cov = torch.zeros(cc.shape, device=fg.device); own = cov[0]
    is_br = br[b, y, x]; is_sp = sp[b, y, x]; card = c["CARD"][:, None]
    score = 4.0 * (merges & is_br) + 2.0 * (card & is_sp) + cov + 0.001 * card - 0.0001 * c["IDX"][:, None]
    ok = inside & ~at & touches & ((merges & is_br) | (card & is_sp)) & live
    best, j = torch.where(ok, score, -1.0).max(0); pick = lambda v: v.gather(0, j[None])[0]
    return b, y, x, pick(ryc), pick(rxc), pick(cov), best >= 0, own


def _copy_listed(Rp, yp, xp, b, y, x, my, mx, sel):
    """Every selected pixel (b, y, x) hands its source to (b, my, mx), in place. When several choose the same pixel, the last
    one in reading order wins, as in the listed version on the host (there the order is not defined on a GPU)."""
    B, _, H, W = Rp.shape; n = B * H * W; to = (b * H + my) * W + mx; frm = (b * H + y) * W + x
    # 32-bit values (pixel positions, n < 2^31): M1 GPUs have no 64-bit atomics
    win = torch.full((n,), -1, dtype=torch.int32, device=Rp.device).scatter_reduce_(0, to, torch.where(sel, frm, -1).to(torch.int32), "amax")[to].long()
    s_ = torch.where(win >= 0, win, to); sy, sx = (s_ // W) % H, s_ % W         # an entry that is not selected rewrites its pixel as it will be
    Rp[b, :, my, mx] = Rp[b, :, sy, sx]; yp[b, my, mx] = yp[b, sy, sx]; xp[b, my, mx] = xp[b, sy, sx]


def _marked(b, y, x, sel, shape):
    """Mask of the listed pixels that are selected."""
    B, H, W = shape
    return (torch.zeros(B * H * W, dtype=torch.int32, device=b.device).index_add_(0, (b * H + y) * W + x, sel.to(torch.int32)) > 0).view(shape)


def complete_rule_dense(Rp, yp, xp, K, uy=None, ux=None, size=None):
    """``complete_rule`` with fixed shapes.

    No data-dependent shape and no host sync, so it can be captured in a CUDA graph, and
    pixels that compete for the same neighbor are resolved in a fixed order. Same result, bit for bit, as long as the
    flagged pixels fit in the lists (``size``, default 1/256 of the batch; real batches flag about 1 pixel in 2000). Past that, the
    pixels left out just stay as they are. Changes Rp, yp, xp in place; returns aff, fg."""
    B, nw, H, W = Rp.shape; dev = Rp.device; shape = (B, H, W); c0 = _cand_tables(dev)
    size = min(B * H * W, max(4096, B * H * W // LIST_SHARE) if size is None else size)
    aff, fg = warp_affinity(Rp, yp, xp, K); sp, br = spurs_and_bridges(aff, fg)
    ry = torch.arange(H, device=dev).view(1, H, 1); rx = torch.arange(W, device=dev).view(1, 1, W)
    frame = (ry == 0) | (ry == H - 1) | (rx == 0) | (rx == W - 1)
    bad = (sp | br) & ~frame

    def refresh(*lists):
        b, y, x = (torch.cat(v) for v in zip(*lists))
        yy = (y[None] + c0["SY"][:, None]).clamp(0, H - 1).reshape(-1); xx = (x[None] + c0["SX"][:, None]).clamp(0, W - 1).reshape(-1)
        return _refresh_exact(aff, fg, Rp, yp, xp, K, b[None].expand(9, -1).reshape(-1), yy, xx)
    # join
    joined, dx = _join_from(aff, fg & ~bad, bad); p, live = _fixed_list(joined, size); jb, jy, jx = p // (H * W), (p // W) % H, p % W
    _copy_listed(Rp, yp, xp, jb, jy, (jx + dx[jb, jy, jx]).clamp(0, W - 1), jy, jx, live)
    # add
    b, y, x, my, mx, cm, ok, cp = _choose_listed(aff, fg, sp, br, bad & ~joined, Rp, yp, xp, K, uy, ux, size)
    is_br = br[b, y, x]; sel = ok & (is_br | (cp + cm > 1.0)); is_sp = sel & ~is_br
    mm = _marked(b, my, mx, is_sp, shape); badm = _new_insets(fg, fg | mm | _marked(b, my, mx, sel & ~is_sp, shape), mm)
    sel = sel & ~(is_sp & badm[b, my, mx]); _copy_listed(Rp, yp, xp, b, y, x, my, mx, sel)
    keep = _marked(b, my, mx, sel, shape) | _marked(b, y, x, sel, shape)        # added, or completed: never erased
    # erase what is safe to erase, complete the rest
    aff, fg = refresh((jb, jy, jx), (b, my, mx)); sp2, br2, c = _flags(aff, fg)
    erase, unsafe = _erasable(aff, fg, sp2, br2, c, sp2 & ~br2 & ~keep & ~frame)
    aff, fg = _erase(aff, fg, Rp, erase)
    b, y, x, my, mx, _, ok, _ = _choose_listed(aff, fg, sp2, br2, unsafe, Rp, yp, xp, K, uy, ux, size)
    _copy_listed(Rp, yp, xp, b, y, x, my, mx, ok)
    return refresh((b, my, mx))


def resample_graph(words, local, base, hh, ww, uy, ux, K):
    """Original graphs + sampling points -> the finished graph on the new grid: affinity (9, B, H, W), foreground (B, H, W).
    The whole graph augmentation as one operation (arguments: ``SourceBatch``). Every output pixel takes the source pixel its
    coverage vote picks, and what would be a spur or a one-pixel bridge among those picks is completed or erased from the
    same coverage. No loop, no data-dependent shape, no host sync: one CUDA graph holds it together with the flow targets."""
    Rp, yp, xp, uy, ux = _vote(words, base, hh, ww, uy, ux, ["zeros"] * uy.shape[0], K, coords=True, local=local)
    return complete_rule_dense(Rp, yp, xp, K, uy, ux)


CLEAN_ROUNDS = 12


def graph_to_flows_batch(src: GraphSources, device, n_iter=None, verbose=False, clean="complete"):
    """Graph-route counterpart of flows.masks_to_flows_batch (GPU fast path): same Result fields, same solver.

    ``labels`` is the foreground (1 inside cells): instance ids do not exist on this route and nothing downstream of
    the solver reads them.

    ``clean``: what happens to spurs of the warped graph before the targets are computed:

    - ``"complete"`` (default): ``complete_rule``: spurs and one-pixel bridges only; completed where the original object
      supports it (placed by coverage, using the sampling points), erased where that is safe. A staircase is
      left alone. Fixed stages, no iteration.
    - ``"blocks"``: ``block_rule``: the result is built from fully connected 2 x 2 blocks only, so it has no spur
      by construction and a second application changes nothing. One pass, all pixels in parallel.
    - ``"support"``: ``remove_spurs``: the mask pipeline's support rule, one pass. Finds the same pixels on real data, but
      only deletes (leaves one-pixel gaps in contacts) and has no proof.
    - ``"none"``: the warped graph as is
    - ``"redecide"``: ``redecide`` (spurs deleted or moved to the neighboring cell, notches filled). Models trained on it
      scored lower on two seeds; kept for comparison.
    - ``"fg"``: the legacy loop ``despur`` (at most CLEAN_ROUNDS rounds), and every pixel left with no connection is
      deleted from the foreground. Kept for comparison.
    - ``"graph"``: ``despur`` only; loose pixels stay foreground (for comparison, not for training)
    """
    from .flows import _extend_centers_torch_grid
    merged = isinstance(src, SourceBatch) and clean == "complete"
    s = src.to(device) if merged else src.sources().to(device)
    if merged:
        aff, fg = resample_graph(s.words, s.local, *s.points, s.K)
    elif clean == "complete":
        # on a GPU: the fixed-shape version (same result; a CUDA graph can hold it, and it has kernels for NVIDIA and Apple GPUs)
        if s.Rp.device.type != "cpu": aff, fg = complete_rule_dense(s.Rp, s.yp, s.xp, s.K, s.uy, s.ux)
        else: aff, fg, _ = complete_rule(s.Rp, s.yp, s.xp, s.K, s.uy, s.ux)
    elif clean == "blocks":
        aff, fg, _ = block_rule(s.Rp, s.yp, s.xp, s.K)
    elif clean == "redecide":
        aff, fg, _ = redecide(s.Rp, s.yp, s.xp, s.K)
    else:
        aff, fg = warp_affinity(s.Rp, s.yp, s.xp, s.K)
    if clean == "support":
        aff, fg, _ = remove_spurs(aff, fg)
    if clean in ("graph", "fg", True):
        aff, _ = despur(aff, fg, max_iter=CLEAN_ROUNDS)
        if clean == "fg":
            fg = fg & aff[NB].any(0)
    B, H, W = fg.shape
    A, fgc, seam_ends, seam_starts = stack_for_solver(aff, fg)
    labels = fgc.to(torch.int32)
    boundaries = affinity_to_boundary_gpu(A, fgc)
    T, mu = _extend_centers_torch_grid(labels, A, n_iter=int(n_iter) if n_iter is not None else 50, omni=True, return_flows=True,
                                       verbose=verbose, seam_ends=seam_ends, seam_starts=seam_starts)
    slices = [(slice(i * H, (i + 1) * H), slice(None)) for i in range(B)]
    return Result(labels=labels, boundaries=boundaries, T=T, mu=mu, slices=slices, links=None, coords=None, affinity_graph=None)
