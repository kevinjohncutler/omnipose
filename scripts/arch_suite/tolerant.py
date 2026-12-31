"""Boundary-tolerant Jaccard index (JI) curves, any dimension (2D images, 3D volumes).

A one-pixel/voxel boundary choice is within the diffraction limit and annotator ambiguity, so these scores do not
charge it (decided 2026-12-17). The protocol is unchanged: per image, true and predicted cells are matched one-to-one
at each IoU threshold with the same rule as ocdkit.measure.true_positive (Hungarian, cost -(s >= t) - s / 2n),
JI(t) = TP / (TP + FP + FN), then averaged over images with equal weight. Only the per-pair score s changes:

  band1  IoU on pixels NOT next to a true boundary (face-neighbor of a different label, either side). The pixels a
         one-pixel boundary choice can flip are ignored; an error two or more pixels deep still counts.
  nsd1   normalized surface Dice at tolerance 1 (Nikolov et al. 2018): share of both cell surfaces within one pixel
         (Euclidean) of the other surface.

ji_curves(gts, preds, thresholds) -> {"band1": (n_img, n_thr), "nsd1": (n_img, n_thr)}
border_filter(lab): the paper's edge-mask filter; callers apply it to BOTH truth and prediction before scoring.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment


def border_filter(lab, thickness=3, area_thresh=30, cutoff=0.5):
    """The Omnipose paper's scoring filter ("small masks at image boundaries were removed for both the ground-truth
    and predicted masks"), i.e. omnipose.utils.clean_boundary at its defaults: drop a label with area < area_thresh
    whose share of pixels within `thickness` of the image edge is >= cutoff. Labels are renumbered 1..n afterwards
    (the JI counts unmatched labels by label number, so gaps would be scored as missed cells)."""
    lab = np.asarray(lab).astype(np.int64)
    if lab.max() == 0:
        return lab.astype(np.int32)
    edge = np.zeros(lab.shape, bool)
    for ax in range(lab.ndim):
        sl = [slice(None)] * lab.ndim
        sl[ax] = slice(0, thickness); edge[tuple(sl)] = True
        sl[ax] = slice(-thickness, None); edge[tuple(sl)] = True
    n = int(lab.max()) + 1
    area = np.bincount(lab.ravel(), minlength=n)
    over = np.bincount(lab[edge], minlength=n)
    drop = (over > 0) & (area < area_thresh) & (over >= cutoff * np.maximum(area, 1))
    drop[0] = False
    keep = ~drop & (area > 0); keep[0] = True
    remap = np.zeros(n, np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    return remap[lab].astype(np.int32)


def boundary(L):
    """Pixels with a face-neighbor of a different label (both sides of every boundary, incl. cell/background)."""
    b = np.zeros(L.shape, bool)
    for ax in range(L.ndim):
        a = np.moveaxis(L, ax, 0); bb = np.moveaxis(b, ax, 0)
        d = a[:-1] != a[1:]
        bb[:-1] |= d; bb[1:] |= d
    return b


def iou_matrix(G, P, keep=None):
    G = np.asarray(G, np.int64); P = np.asarray(P, np.int64)
    ng, npd = int(G.max()) + 1, int(P.max()) + 1
    if keep is not None:
        G, P = G[keep], P[keep]
    pair = np.bincount((G * npd + P).ravel(), minlength=ng * npd).reshape(ng, npd).astype(np.float64)
    gs, ps = pair.sum(1), pair.sum(0)
    inter = pair[1:, 1:]
    union = gs[1:, None] + ps[None, 1:] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def surface_labels(L):
    """Each label's surface: its pixels with a face-neighbor of another label or outside the array (the same set as
    L == k & ~binary_erosion(L == k) with erosion's default zero border), carrying the label; 0 elsewhere."""
    s = np.zeros(L.shape, bool)
    for ax in range(L.ndim):
        a = np.moveaxis(L, ax, 0); ss = np.moveaxis(s, ax, 0)
        d = a[:-1] != a[1:]
        ss[:-1] |= d; ss[1:] |= d
        ss[0] = True; ss[-1] = True
    return np.where(s & (L > 0), L, 0)


def _near_counts(S_from, S_to, n_from, n_to):
    """counts[i, j] = number of surface pixels of label i (in S_from) that lie on, or one face-step from, a surface
    pixel of label j (in S_to): Euclidean distance <= 1 on the grid. Each pixel counts once per j."""
    idx = np.nonzero(S_from)
    lab = S_from[idx].astype(np.int64)
    nb = []
    for ax in [None] + [(a, s) for a in range(S_from.ndim) for s in (-1, 1)]:
        if ax is None:
            nb.append(S_to[idx]); continue
        a, s = ax
        j = list(idx); j[a] = idx[a] + s
        ok = (j[a] >= 0) & (j[a] < S_from.shape[a])
        v = np.zeros(len(lab), S_to.dtype)
        v[ok] = S_to[tuple(x[ok] for x in j)]
        nb.append(v)
    nb = np.sort(np.stack(nb, 1), 1)
    keep = nb > 0
    keep[:, 1:] &= nb[:, 1:] != nb[:, :-1]            # each neighbor label once per pixel
    rows = np.broadcast_to(lab[:, None], nb.shape)[keep]
    return np.bincount(rows * (n_to + 1) + nb[keep], minlength=(n_from + 1) * (n_to + 1)).reshape(
        n_from + 1, n_to + 1)[1:, 1:]


def nsd_matrix(G, P, overlap, tol=1.0):
    """Normalized surface Dice at tolerance 1 for every (true, pred) pair that overlaps; other pairs score 0.

    Vectorized over all pairs: a tolerance of one pixel (Euclidean) means "on the other surface or one face-step
    from it", so the counts come from 2 * dim + 1 shifted lookups of the surface label maps. Exactly equal to the
    per-pair version (nsd_matrix_reference), which ran two erosions and two distance transforms per overlapping
    pair on the CPU and took minutes per 3D volume when predictions are fragmented."""
    if tol != 1.0:
        return nsd_matrix_reference(G, P, overlap, tol)
    ng, npd = overlap.shape
    SG, SP = surface_labels(G), surface_labels(P)
    g_near_p = _near_counts(SG, SP, ng, npd)
    p_near_g = _near_counts(SP, SG, npd, ng).T
    nsg = np.bincount(SG.ravel(), minlength=ng + 1)[1:ng + 1]
    nsp = np.bincount(SP.ravel(), minlength=npd + 1)[1:npd + 1]
    denom = np.maximum(nsg[:, None] + nsp[None, :], 1)
    return np.where(overlap > 0, (g_near_p + p_near_g) / denom, 0.0)


def nsd_matrix_reference(G, P, overlap, tol=1.0):
    """Per-pair normalized surface Dice (the original implementation; kept as the reference for tests)."""
    out = np.zeros_like(overlap)
    gobj, pobj = ndi.find_objects(G), ndi.find_objects(P)
    for gi, pi in zip(*np.nonzero(overlap > 0)):
        a, b = gobj[gi], pobj[pi]
        sl = tuple(slice(max(min(x.start, y.start) - 2, 0), max(x.stop, y.stop) + 2) for x, y in zip(a, b))
        gm, pm = G[sl] == gi + 1, P[sl] == pi + 1
        gs = gm & ~ndi.binary_erosion(gm); ps = pm & ~ndi.binary_erosion(pm)
        dg = ndi.distance_transform_edt(~gs); dp = ndi.distance_transform_edt(~ps)
        out[gi, pi] = ((dp[gs] <= tol).sum() + (dg[ps] <= tol).sum()) / max(gs.sum() + ps.sum(), 1)
    return out


def _tp(s, th):
    if s.size == 0:
        return 0
    n_min = min(s.shape)
    r, c = linear_sum_assignment(-(s >= th).astype(float) - s / (2 * n_min))
    return int((s[r, c] >= th).sum())


def ji_from_scores(s, thresholds):
    ng, npd = s.shape
    out = []
    for t in thresholds:
        tp = _tp(s, t)
        d = ng + npd - tp
        out.append(tp / d if d else 1.0)
    return np.array(out)


def ji_curves(gts, preds, thresholds, which=("band1", "nsd1")):
    res = {k: [] for k in which}
    for G, P in zip(gts, preds):
        G = np.asarray(G).astype(np.int32); P = np.asarray(P).astype(np.int32)
        std = iou_matrix(G, P)
        if "band1" in res:
            res["band1"].append(ji_from_scores(iou_matrix(G, P, keep=~boundary(G)), thresholds))
        if "nsd1" in res:
            res["nsd1"].append(ji_from_scores(nsd_matrix(G, P, std), thresholds))
        if "standard" in res:
            res["standard"].append(ji_from_scores(std, thresholds))
    return {k: np.array(v) for k, v in res.items()}
