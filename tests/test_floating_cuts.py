"""A piece of boundary that floats inside one cell is a flow mistake and must be joined again; real boundaries must stay.

In the middle of a wide cell the predicted flow is weak, and a small patch of it can point outward. The affinity
reconstruction used to draw a boundary there. A real contact always reaches the outline of the cell."""
import numpy as np
import pytest
import torch

from omnipose import core, utils
from omnipose.core.affinity import join_floating_cuts
from omnipose.core.flows import masks_to_flows_batch


def _graph(cell, cuts):
    """Links of every pixel of `cell`, without those that cross between two values of `cuts` (one value per pixel)."""
    steps = np.asarray(utils.kernel_setup(cell.ndim)[0])
    coords = np.array(np.nonzero(cell))
    graph = np.zeros((len(steps), coords.shape[1]), bool)
    for i, s in enumerate(steps):
        q = tuple(coords + s[:, None])
        graph[i] = np.any(s) & cell[q] & (cuts[q] == cuts[tuple(coords)])
    return graph, coords, steps


@pytest.mark.parametrize("dim", [2, 3])
def test_floating_piece_is_joined_and_attached_piece_is_not(dim):
    cell = np.zeros((24,) * dim, bool)
    cell[(slice(2, 22),) * dim] = True
    side = np.zeros(cell.shape, int)
    side[(slice(10, 14),) * (dim - 1) + (slice(12, 14),)] = 1       # a slab in the middle, cut loose on every side
    labels = cell.astype(np.int64)
    graph, coords, steps = _graph(cell, side)
    joined = join_floating_cuts(cell, graph, labels, coords, steps)
    assert len(joined)
    missing = graph[np.any(steps, axis=1)].sum(0) < len(steps) - 1
    outline = np.zeros(cell.shape, bool)
    outline[(slice(3, 21),) * dim] = True
    assert set(joined) == set(np.nonzero(missing & outline[tuple(coords)])[0])

    side[:] = 0
    side[(slice(0, 12),) + (slice(None),) * (dim - 1)] = 1          # the same cell cut in two, side to side
    graph, coords, steps = _graph(cell, side)
    assert not len(join_floating_cuts(cell, graph, cell * (1 + side), coords, steps))


def test_enclosed_cell_is_not_absorbed():
    cell = np.zeros((30, 30), bool)
    cell[2:28, 2:28] = True
    inner = np.zeros(cell.shape, int)
    inner[10:20, 10:20] = 1
    graph, coords, steps = _graph(cell, inner)
    labels = cell * (1 + inner)
    before = labels.copy()
    assert not len(join_floating_cuts(cell, graph, labels, coords, steps))
    assert np.array_equal(labels, before)


def _filament():
    """A wide straight filament, its correct network output, and the output with the flow reversed in a small patch."""
    yy, xx = np.mgrid[:40, :90].astype(np.float32)
    lab = ((np.abs(yy - 19.5) <= 6.5) & (xx > 5) & (xx < 84)).astype(np.int32)
    out = masks_to_flows_batch(np.array([lab]), device=torch.device("cpu"), omni=True, dim=2)
    dist = np.asarray(out.T, np.float32).reshape(lab.shape)
    flow = 5 * np.asarray(out.mu, np.float32).reshape((2,) + lab.shape)
    bad = flow.copy()
    patch = np.s_[:, 17:23, 40:52]
    bad[patch] *= -.25                                              # weak, and pointing away from the centerline
    return lab, np.where(lab > 0, dist, -5).astype(np.float32), flow, bad


DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cluster", [True, False])
def test_reversed_patch_does_not_draw_a_boundary(cluster, device, monkeypatch):
    lab, dist, flow, bad = _filament()

    def run(f):
        out = core.compute_masks(f, dist, bd=np.zeros_like(dist), dim=2, nclasses=2, omni=True, affinity_seg=True,
                                 cluster=cluster, flow_threshold=0, use_gpu=True, device=torch.device(device))
        return out[0], np.asarray(out[3]) > 0, out[4]

    masks, bounds, links = run(bad)
    good = run(flow)
    middle = np.s_[15:25, 12:78]
    assert np.array_equal(masks > 0, lab > 0) and masks.max() == 1
    assert not bounds[middle].any()
    assert np.array_equal(bounds, good[1])
    # the links returned with the masks agree with the boundary: every inner pixel is linked to all its neighbors
    inner = (~bounds & (masks > 0))[np.nonzero(masks)]
    assert (np.asarray(links[2])[:, inner].sum(0) == 8).all()

    monkeypatch.setattr(core.masks, "join_floating_cuts", lambda *a: np.zeros(0, int))
    assert run(bad)[1][middle].any(), "the patch no longer draws a boundary, so this test checks nothing"


def test_given_graph_is_not_changed():
    lab, dist, flow, _ = _filament()
    cell = np.pad(lab > 0, 1)
    side = np.zeros(cell.shape, int)
    side[20:22, 40:50] = 1
    links, coords, steps = _graph(cell, side)
    graph = np.zeros((len(steps),) + cell.shape, bool)
    graph[(slice(None), *coords)] = links
    before = graph.copy()
    out = core.compute_masks(flow, dist, affinity_graph=graph, bd=np.zeros_like(dist), dim=2, nclasses=2, omni=True,
                             affinity_seg=True, cluster=False, flow_threshold=0, use_gpu=True, device=torch.device("cpu"))
    assert np.array_equal(graph, before)
    assert not np.asarray(out[3])[15:25, 12:78].any()
