"""3D mask reconstruction must recover the cells from PERFECT flow and distance fields.

Ground-truth labels (cells pressed together with flat interfaces, thin rods side by side, isolated
cells of several sizes) go through omnipose's own label pipeline (unit flows x5, distance with
background -5) and back through core.compute_masks, on both the Euler path and the affinity path.
Every cell has to come back as exactly one mask with IoU >= 0.9.

Regressions this guards against:
  * Euler path: 3D flows were multiplied by flow_factor=6, which overshoots thin cells
    (split and eroded masks).
  * Affinity path: the divergence "sink" rule joined voxels across the interface of touching 3D
    cells (div < 0 there in 3D), and the 2D boundary-expansion labeling lost the outer voxel shell.
"""
import numpy as np
import pytest
import torch

from omnipose import core
from omnipose.core.flows import masks_to_flows_batch


def _scene(n=44):
    zz, yy, xx = np.mgrid[:n, :n, :n].astype(np.float32)
    P = np.stack([zz, yy, xx], -1)
    lab = np.zeros((n, n, n), np.int32)

    def ball(c, r):
        return np.linalg.norm(P - np.float32(c), axis=-1) <= r

    def rod(a, b, r):
        a, b = np.float32(a), np.float32(b)
        t = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(P - (a + t[..., None] * (b - a)), axis=-1) <= r

    # two balls pressed together: shared voxels go to the nearer center (flat interface)
    c1, c2 = np.float32([10, 10, 8]), np.float32([10, 10, 15])
    b1, b2 = ball(c1, 4.5), ball(c2, 4.5)
    nearer1 = np.linalg.norm(P - c1, axis=-1) <= np.linalg.norm(P - c2, axis=-1)
    lab[b1 & (nearer1 | ~b2)] = 1
    lab[b2 & ~(b1 & nearer1)] = 2
    # two thin rods lying side by side, touching along their length
    lab[rod((30, 6, 6), (30, 6, 24), 2.2)] = 3
    lab[rod((30, 10, 6), (30, 10, 24), 2.2) & (lab == 0)] = 4
    # isolated cells: a small ball, a bent-free long rod, and a large ball
    lab[ball((8, 32, 34), 3.0)] = 5
    lab[rod((22, 34, 22), (38, 34, 38), 2.5) & (lab == 0)] = 6
    lab[ball((32, 30, 12), 7.5) & (lab == 0)] = 7
    return lab


def _perfect_fields(lab):
    res = masks_to_flows_batch(np.array([lab]), device=torch.device("cpu"), omni=True, dim=3)
    T = np.asarray(res.T.cpu() if torch.is_tensor(res.T) else res.T, np.float32).reshape(lab.shape)
    mu = np.asarray(res.mu.cpu() if torch.is_tensor(res.mu) else res.mu, np.float32).reshape((3,) + lab.shape)
    dist = np.where(lab > 0, T, -5.0).astype(np.float32)
    return 5.0 * mu, dist


def _match(gt, pred):
    """Best IoU of each ground-truth cell and the number of predicted masks."""
    ious = []
    for g in range(1, gt.max() + 1):
        cell = gt == g
        labs, counts = np.unique(pred[cell], return_counts=True)
        counts, labs = counts[labs > 0], labs[labs > 0]
        if not len(labs):
            ious.append(0.0)
            continue
        p = labs[np.argmax(counts)]
        inter = counts.max()
        ious.append(inter / (cell.sum() + (pred == p).sum() - inter))
    return np.array(ious), len(np.unique(pred[pred > 0]))


@pytest.fixture(scope="module")
def scene():
    lab = _scene()
    flows, dist = _perfect_fields(lab)
    return lab, flows, dist


@pytest.mark.parametrize("affinity_seg", [False, True], ids=["euler", "affinity"])
def test_3d_perfect_fields_recover_every_cell(scene, affinity_seg):
    lab, flows, dist = scene
    niter = None if affinity_seg else int(2 * 4 * dist[dist > 0].mean())
    out = core.compute_masks(flows, dist, mask_threshold=-2.0, flow_threshold=0.0, dim=3, nclasses=2, omni=True,
                             niter=niter, use_gpu=True, device=torch.device("cpu"), affinity_seg=affinity_seg)
    pred = np.asarray(out[0]).astype(np.int32)
    ious, npred = _match(lab, pred)
    assert npred == lab.max(), f"{npred} masks for {lab.max()} cells (IoU per cell {np.round(ious, 3)})"
    assert ious.min() >= 0.9, f"IoU per cell {np.round(ious, 3)}"


def _interlocking_scene(n=80, r=14, amp=0.3, seed=0):
    """Confluent cells with curved, interlocking walls: nearest-seed cells in smoothly warped coordinates."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import label
    g = np.random.default_rng(seed)
    pos = np.stack(np.mgrid[:n, :n, :n], -1).astype(np.float32)
    warp = np.stack([gaussian_filter(g.normal(size=(n,) * 3), r * 0.35, mode="wrap") for _ in range(3)], -1)
    warp *= amp * r / warp.std()
    seeds = g.uniform(0, n, (int(n ** 3 / (4 / 3 * np.pi * r ** 3)), 3))
    lab = cKDTree(seeds).query((pos + warp).reshape(-1, 3))[1].reshape((n,) * 3) + 1
    pieces = label(lab, connectivity=1)          # the warp can cut a cell; every sizable piece is a cell
    size = np.bincount(pieces.ravel())
    keep = np.flatnonzero(size >= 500)
    lut = np.zeros(len(size), np.int32)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[pieces]


@pytest.fixture(scope="module")
def interlocking():
    lab = _interlocking_scene(amp=0.15)
    return (lab,) + _perfect_fields(lab)


def _damp_as(monkeypatch, exponent):
    from omnipose.core import steps
    monkeypatch.setattr(steps, "step_factor", lambda t, dim=2: (1 + t) ** exponent)


def test_step_factor_scales_with_dimension():
    from omnipose.core.fields import step_factor
    for t in (0, 1, 8, 99):
        assert step_factor(t) == step_factor(t, 2) == 1 + t
        assert step_factor(t, 3) == pytest.approx((1 + t) ** 0.5)


@pytest.mark.parametrize("use_gpu", [True, False], ids=["sparse", "steps_batch"])
def test_3d_defaults_do_not_merge_interlocking_cells(interlocking, use_gpu, monkeypatch):
    """Library defaults: large cells with curved walls merged into one mask when 3D used the 2D damping, 1 / t."""
    lab, flows, dist = interlocking
    # min_depth would hide most of the merging, so this looks at the damping alone
    kw = dict(dim=3, nclasses=2, omni=True, use_gpu=use_gpu, device=torch.device("cpu"), min_depth=0)
    ious, _ = _match(lab, np.asarray(core.compute_masks(flows, dist, **kw)[0]).astype(np.int32))
    _damp_as(monkeypatch, 1)
    old, _ = _match(lab, np.asarray(core.compute_masks(flows, dist, **kw)[0]).astype(np.int32))
    assert (old >= 0.8).mean() < 0.8, "the scene no longer shows the merging this test guards against"
    assert (ious >= 0.8).mean() >= 0.9, f"IoU per cell {np.round(ious, 2)}"


def test_sink_rule_does_not_join_diverging_pair():
    """Two voxels whose flows point away from each other must not be joined, even if both are sinks."""
    from omnipose import utils
    from omnipose.core.affinity import _get_affinity_torch
    n = 12
    shape = (n, n, n)
    # two half-spaces flowing apart along x with converging transverse flow strong enough that the
    # divergence stays negative across the interface (-0.6 - 0.6 + 1 < 0), as where small 3D cells touch
    zz, yy, xx = torch.meshgrid([torch.arange(n, dtype=torch.float32)] * 3, indexing="ij")
    flow = torch.stack([-(zz - n / 2) * 0.6, -(yy - n / 2) * 0.6, torch.where(xx < n / 2, -1.0, 1.0)])[None]
    initial = torch.stack([zz, yy, xx])[None]
    final = initial + 3 * flow
    steps, inds, idx, fact, sign = utils.kernel_setup(3)
    sup = utils.get_supporting_inds(steps)
    ones = torch.ones((1,) + shape)
    g = _get_affinity_torch(initial, final, flow, ones, ones, steps, fact, inds, sup, niter=3,
                            device=torch.device("cpu"))
    x_plus = int(np.flatnonzero((np.asarray(steps) == [0, 0, 1]).all(1))[0])
    c = slice(n // 2 - 1, n // 2 + 2)   # near the axis, where the displacements are anti-parallel
    assert not g[x_plus, 0, c, c, n // 2 - 1].any(), "edges cross the diverging interface"
    assert g[x_plus, 0, c, c, 2].all(), "edges inside one half were cut"


@pytest.mark.parametrize("affinity_seg", [False, True], ids=["standard", "affinity"])
@pytest.mark.parametrize("dim", [2, 3])
def test_flow_threshold_keeps_cells_cut_by_the_image_edge(dim, affinity_seg):
    """A cell cut by the image edge continues past it, as in training. The affinity path pads by one pixel, and the
    flow check used to see that pad: it closed the cut cells, so their recomputed flow disagreed with the input flow
    and correct masks were deleted."""
    n, r = 40, 9
    pos = np.stack(np.mgrid[(slice(0, n),) * dim], -1).astype(np.float32)
    lab = np.zeros((n,) * dim, np.int32)
    for i, c in enumerate([(0,) * dim, (n - 1,) + (n // 2,) * (dim - 1), (n // 2 - 3,) * dim]):  # corner, face, interior
        lab[np.linalg.norm(pos - np.float32(c), axis=-1) <= r] = i + 1
    res = masks_to_flows_batch(np.array([lab]), device=torch.device("cpu"), omni=True, dim=dim)
    T, mu = (np.asarray(a.cpu() if torch.is_tensor(a) else a, np.float32) for a in (res.T, res.mu))
    flows, dist = 5 * mu.reshape((dim,) + lab.shape), np.where(lab > 0, T.reshape(lab.shape), -5).astype(np.float32)
    out = core.compute_masks(flows, dist, dim=dim, nclasses=2, omni=True, affinity_seg=affinity_seg, use_gpu=True,
                             flow_threshold=0.4, device=torch.device("cpu"))
    ious, npred = _match(lab, np.asarray(out[0]).astype(np.int32))
    assert npred == 3 and ious.min() >= 0.9, f"{npred} masks for 3 cells, IoU {np.round(ious, 2)}"


def test_3d_defaults_keep_dividing_cells_whole(monkeypatch):
    """Too little damping carries the two halves of a deeply constricted cell apart, which splits it.

    Without damping, whether one given cell splits can hinge on rounding (it differed between machines), so this counts
    splits over three cells, each with four small noise patterns added to its flow."""
    n, r = 44, 5.955
    pos = np.stack(np.mgrid[:n, :n, :n], -1) - n // 2
    s = np.linspace(-0.5, 0.5, 160)[::2] * 5 * r
    kw = dict(dim=3, nclasses=2, omni=True, use_gpu=True, device=torch.device("cpu"))
    fields, rng = [], np.random.default_rng(0)
    for axis, waist in (((-0.03, 0.83, 0.56), 0.3), ((0.27, -0.75, -0.6), 0.2), ((-0.41, 0.38, 0.83), 0.2)):
        axis = np.array(axis) / np.linalg.norm(axis)
        radius = r * (1 - (1 - waist) * np.exp(-(s / (0.55 * r)) ** 2))        # waist as a share of the full width
        lab = (np.min([np.linalg.norm(pos - c * axis, axis=-1) - q for c, q in zip(s, radius)], 0) < 0).astype(np.int32)
        flows, dist = _perfect_fields(lab)
        fields += [(flows + 0.01 * rng.standard_normal(flows.shape, np.float32), dist) for _ in range(4)]
    counts = lambda: [len(np.unique(np.asarray(core.compute_masks(f, d, **kw)[0]))) - 1 for f, d in fields]
    assert counts() == [1] * 12
    _damp_as(monkeypatch, 0)
    split = counts()
    assert sum(c > 1 for c in split) >= 3, f"the cells no longer show the split this guards against: {split}"
