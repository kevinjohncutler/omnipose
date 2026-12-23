"""min_depth: pixels move at full speed until they are that deep in their cell (standard path).

A network's flow is weak and noisy at cell edges. Pixels that start there used to stay there, and touching cells
were then joined into one mask."""
import inspect

import numpy as np
import pytest
import torch

from omnipose import core
from omnipose.core.flows import masks_to_flows_batch
from omnipose.core.steps import _depth_steps, _edge_speed, _follow_flows_sparse, steps_batch

CPU = torch.device("cpu")


def _noisy_fields(dim, n, r, noise=0.15, seed=0):
    """Touching cells (nearest-seed regions) and their fields, with weak edges and smooth random noise."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    g = np.random.default_rng(seed)
    pos = np.stack(np.mgrid[(slice(0, n),) * dim], -1).reshape(-1, dim)
    seeds = [g.uniform(0, n, dim)]
    while len(seeds) < (n / (2 * r)) ** dim:                       # spread out, so that no cell is tiny
        c = g.uniform(0, n, (30, dim))
        seeds.append(c[np.argmax(cKDTree(seeds).query(c)[0])])
    lab = (cKDTree(seeds).query(pos)[1] + 1).reshape((n,) * dim).astype(np.int32)
    res = masks_to_flows_batch(np.array([lab]), device=CPU, omni=True, dim=dim)
    T, mu = (np.asarray(a.cpu() if torch.is_tensor(a) else a, np.float32) for a in (res.T, res.mu))
    dist, mu = T.reshape(lab.shape), mu.reshape((dim,) + lab.shape)
    e = np.stack([gaussian_filter(g.normal(size=lab.shape), 0.7) for _ in range(dim)])
    flows = 5 * (mu * np.clip(dist / 3, 0.15, 1) + noise * e / e.std())
    return lab, flows.astype(np.float32), dist.astype(np.float32)


def _found(lab, pred):
    """Fraction of the cells with a mask at IoU >= 0.8."""
    pred, n = np.asarray(pred).astype(np.int64).squeeze(), 0
    for c in range(1, lab.max() + 1):
        cell = lab == c
        p = np.bincount(pred[cell]).argmax()
        n += p > 0 and (cell & (pred == p)).sum() >= 0.8 * (cell | (pred == p)).sum()
    return n / lab.max()


@pytest.mark.parametrize("path", ["2d_eval", "2d_steps_batch", "3d_sparse", "3d_steps_batch"])
def test_noisy_edges_do_not_merge_cells(path):
    dim = int(path[0])
    lab, flows, dist = _noisy_fields(dim, *((160, 11) if dim == 2 else (56, 9)))
    if path == "2d_eval":                                         # the batched path inside eval
        from omnipose.models import OmniModel
        model = OmniModel(gpu=False, pretrained_model=False, model_type=None, net_avg=False, dim=2, nchan=1,
                          nclasses=2, omni=True)
        run = lambda **k: model.eval([np.zeros(lab.shape, np.float32)], show_progress=False, flow_threshold=0.,
                                     net_output=[np.concatenate((flows, dist[None]))], **k).masks[0]
    else:
        run = lambda **k: core.compute_masks(flows, dist, dim=dim, nclasses=2, omni=True, flow_threshold=0.,
                                             use_gpu=path.endswith("sparse"), device=CPU, **k)[0]
    default, off = run(), run(min_depth=0)
    assert np.array_equal(default, run(min_depth=1.25)) and np.array_equal(default, run(min_depth=None))
    a, b = _found(lab, default), _found(lab, off)
    gain = 0 if path == "2d_steps_batch" else 0.2      # compute_masks normalizes the flow, which is enough for this scene in 2D
    assert a >= 0.8 and a >= b + gain, f"cells found: {a:.2f} by default, {b:.2f} with min_depth=0"


def test_edge_speed_only_raises_slow_shallow_pixels():
    v = torch.tensor([[[0.1, 0.1, 3.0, 0.0], [0.0, 0.0, 4.0, 0.0]]])          # speeds 0.1, 0.1, 5, 0
    depth = torch.tensor([[[0.5, 2.0, 0.5, 0.5]]])
    out = v * _edge_speed(v, depth, 1.25)
    assert torch.allclose(out[0].norm(dim=0), torch.tensor([1.0, 0.1, 5.0, 0.0]))


def test_depth_is_checked_only_in_the_first_steps():
    """1.5 * dim * min_depth of travel, not every step: that made the travel 2.5 times slower in 2D."""
    from omnipose.core.fields import step_factor
    for dim in (2, 3, 4):
        n = _depth_steps(1.25, dim, 200)
        travel = np.cumsum([1 / step_factor(t, dim) for t in range(n)])
        assert travel[-1] >= 1.5 * dim * 1.25 > travel[-2] and n < 30
    assert _depth_steps(0, 2, 200) == 0
    assert _depth_steps(50, 2, 200) == 200      # the travel grows like log(t) in 2D and never gets there


@pytest.mark.parametrize("dim", [2, 3])
def test_slow_pixels_reach_the_depth(dim):
    """Flow of 0.02 pixel per step away from a flat wall: pixels hardly move, or stop just past min_depth."""
    n = 24
    flow = torch.zeros((dim,) + (n,) * dim)
    flow[0] = 0.02
    dist = torch.arange(n, dtype=torch.float32).view((n,) + (1,) * (dim - 1)).expand((n,) * dim).contiguous()
    start = torch.stack(torch.meshgrid([torch.arange(n, dtype=torch.float32)] * dim, indexing="ij"))
    for depth in (0, 2.5):
        ends = [_follow_flows_sparse(flow, torch.ones((n,) * dim), 30, CPU, suppress=True, dist=dist,
                                     min_depth=depth)[0],
                steps_batch(start.reshape(1, dim, -1), flow[None], 30, suppress=True, dist=dist[None],
                            min_depth=depth)[0].reshape(start.shape)]
        for p in ends:
            wall = p[0][0]                                        # where the pixels of the first layer end up
            assert (wall.max() < 0.3) if depth == 0 else (wall.min() > 2 and wall.max() < 4), wall.unique()


def test_defaults_agree():
    """The same default in the library, the command line, and the viewer."""
    from omnipose.cli.parser import get_arg_parser
    from omnipose.gui.ocdkit_plugin import WIDGETS
    default = inspect.signature(core.compute_masks).parameters["min_depth"].default
    assert get_arg_parser().parse_args([]).min_depth == default
    assert next(w for w in WIDGETS if w.name == "min_depth").default == default
