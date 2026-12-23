"""compute_masks accepts an affinity graph from the caller, in any of its layouts, and builds the masks from it.

The layout with one column per foreground pixel, which is also the layout compute_masks returns, used to raise an
IndexError, and a graph the size of the image was read one pixel off."""
import numpy as np
import pytest
import torch

from omnipose import core, utils
from omnipose.core.flows import masks_to_flows_batch

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()


def _labels(dim):
    """Two touching cells, one cell on the image edge."""
    lab = np.zeros((30, 44) if dim == 2 else (14, 24, 30), np.int32)
    mid = (slice(3, 11),) * (dim - 2)
    lab[(*mid, slice(4, 12), slice(4, 24))] = 1
    lab[(*mid, slice(12, 20), slice(6, 26))] = 2
    lab[(*mid, slice(5, 17), slice(lab.shape[-1] - 3, None))] = 3
    return lab


@pytest.fixture(scope="module", params=[2, 3], ids=["2D", "3D"])
def case(request):
    dim = request.param
    lab = _labels(dim)
    out = masks_to_flows_batch(np.array([lab]), device=torch.device("cpu"), omni=True, dim=dim)
    dist = np.where(lab > 0, np.asarray(out.T, np.float32).reshape(lab.shape), -5).astype(np.float32)
    return dim, lab, 5 * np.asarray(out.mu, np.float32).reshape((dim, *lab.shape)), dist


def _run(case, device="cpu", cluster=True, **kw):
    dim, _, flow, dist = case
    out = core.compute_masks(flow, dist, bd=np.zeros_like(dist), dim=dim, nclasses=2, omni=True, affinity_seg=True, min_size=0,
                             cluster=cluster, flow_threshold=0, use_gpu=True, device=torch.device(device), **kw)
    return np.asarray(out[0]), np.asarray(out[3]) > 0, np.asarray(out[4])


def _links(lab, same=True):
    """Links of every cell pixel to its neighbors in the same cell (or, with same=False, in any cell)."""
    steps = np.asarray(utils.kernel_setup(lab.ndim)[0])
    grid, at = np.pad(lab, 1), np.array(np.nonzero(lab)) + 1
    out = [grid[tuple(at + s[:, None])] for s in steps]
    return np.array([np.any(s) & (q > 0) & ((q == grid[tuple(at)]) | (not same)) for s, q in zip(steps, out)])


def _layouts(lab, links):
    """The same graph in every accepted layout."""
    image = np.zeros((len(links), *lab.shape), bool)
    image[(slice(None), *np.nonzero(lab))] = links
    return {"pixels": links, "image": image, "padded": np.pad(image, [(0, 0)] + [(1, 1)] * lab.ndim),
            "tensor": torch.as_tensor(links)}


def _same_cells(masks, lab):
    pairs = np.unique(np.stack([masks.ravel(), lab.ravel()]), axis=1)
    return pairs.shape[1] == lab.max() + 1 == masks.max() + 1 and (pairs[:, 0] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cluster", [True, False])
@pytest.mark.parametrize("layout", ["pixels", "image", "padded", "tensor"])
def test_true_graph_gives_the_true_cells(case, layout, cluster, device):
    lab = case[1]
    links = _links(lab)
    graph = _layouts(lab, links)[layout]
    before = graph.clone() if layout == "tensor" else graph.copy()
    masks, bounds, back = _run(case, device, cluster, affinity_graph=graph)
    assert _same_cells(masks, lab)
    assert np.array_equal(back[-1] > 0, links)
    assert np.array_equal(bounds[lab > 0], links.sum(0) < len(links) - 1) and not bounds[lab == 0].any()
    assert (graph == before).all(), "the caller's graph was changed"


def test_the_graph_decides_not_the_flow(case):
    """With every pixel linked to all its neighbors, touching cells become one."""
    lab = case[1]
    masks, _, back = _run(case, affinity_graph=np.ones((3 ** lab.ndim, np.count_nonzero(lab)), bool))
    assert _same_cells(masks, np.where(lab == 2, 1, np.where(lab == 3, 2, lab)))
    assert np.array_equal(back[-1] > 0, _links(lab, same=False))    # links to itself or to the background are dropped


def test_columns_follow_coords(case):
    lab, links = case[1], _links(case[1])
    order = np.random.default_rng(0).permutation(links.shape[1])
    coords = np.array(np.nonzero(lab))[:, order]
    assert _same_cells(_run(case, affinity_graph=links[:, order], coords=tuple(coords))[0], lab)
    coords[:, 0] = coords[:, 1]         # one pixel twice, another never
    with pytest.raises(ValueError, match="every foreground pixel once"):
        _run(case, affinity_graph=links[:, order], iscell=lab > 0, coords=tuple(coords))


def test_wrong_size_is_reported(case):
    with pytest.raises(ValueError, match="affinity_graph has shape"):
        _run(case, affinity_graph=_links(case[1])[:, 1:])
