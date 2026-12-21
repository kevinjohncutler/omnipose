"""The eikonal distance field must have unit slope in every dimension.

Before the stencil constants were normalized by (pairs per neighbor type / dimension), the 3D
field of a ball came out about 0.8x the true distance (edges and corners solved an equation with
the wrong right-hand side) and the CPU solve stopped before convergence.
"""
import numpy as np
import pytest
import torch

from omnipose import core


def _ball(dim, radius):
    n = 2 * radius + 7
    grid = np.stack(np.meshgrid(*[np.arange(n)] * dim, indexing="ij")).astype(np.float32)
    r = np.sqrt(((grid - n // 2) ** 2).sum(0))
    return (r <= radius).astype(np.int32)


def _distance(mask, dim):
    r = core.masks_to_flows(mask, use_gpu=False, device=torch.device("cpu"), omni=True, dim=dim)
    T = r.T if getattr(r, "T", None) is not None else r.dists
    return np.asarray(T.detach().cpu() if isinstance(T, torch.Tensor) else T, dtype=np.float32)


@pytest.mark.parametrize("dim,radius,lo", [(2, 14, 0.93), (3, 12, 0.88)])
def test_distance_field_peak_matches_radius(dim, radius, lo):
    T = _distance(_ball(dim, radius), dim)
    peak = float(T.max()) / radius
    # the true peak is the radius; the multi-stencil scheme reads a few percent low
    assert lo <= peak <= 1.06, f"{dim}D peak distance is {peak:.3f} of the radius"


def test_3d_slope_matches_2d():
    """Distance at a fixed depth below the surface agrees between a disk and a ball."""
    radius = 12
    T2 = _distance(_ball(2, radius), 2)
    T3 = _distance(_ball(3, radius), 3)
    c2, c3 = T2.shape[0] // 2, T3.shape[0] // 2
    depth = 6
    # along an axis from the surface toward the center
    d2 = float(T2[c2 - radius + depth, c2])
    d3 = float(T3[c3 - radius + depth, c3, c3])
    assert abs(d3 - d2) < 0.12 * d2, f"depth {depth}: 2D {d2:.2f}, 3D {d3:.2f}"
