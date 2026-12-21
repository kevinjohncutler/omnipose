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


def nsd_matrix(G, P, overlap, tol=1.0):
    """Normalized surface Dice for every (true, pred) pair that overlaps; other pairs score 0."""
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
