"""The affinity graph must not depend on the order in which direction pairs are visited.

Equivalent statement that needs no access to the loop: flipping the input along any axis must
flip the graph (with the step directions relabeled), exactly. The earlier in-place support
filter failed this for noisy flows in every dimension.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from omnipose import utils
from omnipose.core.affinity import _get_affinity_torch


def _scene(dim, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (n,) * dim
    # smooth random displacement plus noise, so the support filter has real work to do
    coarse = torch.randn((1, dim) + (max(n // 6, 2),) * dim, generator=g)
    mu = F.interpolate(coarse, size=shape, mode="bilinear" if dim == 2 else "trilinear", align_corners=True)
    mu = 3 * mu + 0.7 * torch.randn((1, dim) + shape, generator=g)
    return mu


def _graph(mu):
    dim = mu.shape[1]
    shape = mu.shape[2:]
    steps, inds, idx, fact, sign = utils.kernel_setup(dim)
    supporting_inds = utils.get_supporting_inds(steps)
    initial = torch.stack(torch.meshgrid([torch.arange(s) for s in shape], indexing="ij")).float()[None]
    ones = torch.ones((1,) + tuple(shape))
    g = _get_affinity_torch(initial, initial + mu, mu, ones, ones, steps, fact, inds, supporting_inds,
                            niter=None, device=torch.device("cpu"))
    return g, np.asarray(steps)


@pytest.mark.parametrize("dim,n", [(2, 48), (3, 20)])
def test_affinity_graph_is_flip_equivariant(dim, n):
    mu = _scene(dim, n)
    g, steps = _graph(mu)
    assert g.any() and not g.all()
    for ax in range(dim):
        mu_f = torch.flip(mu, dims=(2 + ax,)).clone()
        mu_f[:, ax] = -mu_f[:, ax]
        g_f, _ = _graph(mu_f)
        # direction s in the flipped scene corresponds to s with component ax negated
        mirrored = steps.copy()
        mirrored[:, ax] *= -1
        perm = [int(np.flatnonzero((steps == m).all(1))[0]) for m in mirrored]
        expected = torch.flip(g[perm], dims=(2 + ax,))
        assert torch.equal(g_f, expected), f"affinity graph is not equivariant under a flip of axis {ax}"


@pytest.mark.parametrize("dim,n", [(2, 48), (3, 20)])
def test_affinity_graph_is_symmetric(dim, n):
    """Every in-bounds edge has its reverse edge."""
    mu = _scene(dim, n, seed=1)
    g, steps = _graph(mu)
    S = len(steps)
    for i in range(S // 2):
        back = torch.roll(g[S - 1 - i], shifts=tuple(-int(s) for s in steps[i]), dims=tuple(range(-dim, 0)))
        valid = utils.precompute_valid_mask(mu.shape[2:], steps, device=torch.device("cpu"))[i, 0]
        assert torch.equal(g[i] & valid, back & valid)
