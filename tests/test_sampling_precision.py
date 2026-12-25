"""Sampling coordinates must not lose precision, whatever float32 matmul mode is on.

RTX 30 series and newer cards run float32 matrix products in TF32 (10-bit mantissa) when torch's matmul precision is "high"
or "medium". Coordinates of a few hundred pixels then move by up to 0.06 px. These tests imitate that mode on the CPU, so
they run in continuous integration without a GPU, on every platform."""
import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from omnipose.networks import precision
from omnipose.transforms import augment as aug
from omnipose.transforms import augment_gpu as ag

PRODUCTS = {"mm", "bmm", "mv", "dot", "vdot", "addmm", "baddbmm", "addbmm", "addmv", "addr", "matmul", "linear", "_mkldnn_matmul"}
TOL = 1e-3


def _tf32(t):
    """float32 rounded to TF32: 10 mantissa bits."""
    if not (isinstance(t, torch.Tensor) and t.dtype == torch.float32):
        return t
    m, e = torch.frexp(t)
    return torch.ldexp(torch.round(m * 2 ** 11) / 2 ** 11, e)


class LowPrecisionProducts(TorchDispatchMode):
    """Every float32 matrix product sees TF32 inputs, as on an NVIDIA GPU with matmul precision "high"."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.name.split("::")[-1] in PRODUCTS:
            args = tuple(_tf32(a) for a in args)
        return func(*args, **(kwargs or {}))


def test_the_imitation_shows_the_bug():
    """The formula that caused it, under the imitation: errors far above the tolerance used below."""
    out = ag._out_coords((224, 224), torch.device("cpu"))
    M = torch.tensor([[1.1234567, -0.7654321], [0.7654321, 1.1234567]])
    ref = out.double() @ M.double()
    assert (torch.matmul(out, M) - ref).abs().max() < TOL
    with LowPrecisionProducts():
        bad = (torch.matmul(out, M) - ref).abs().max()
    assert bad > 0.02


@pytest.mark.parametrize("tyx", [(224, 208), (48, 56, 64)])
def test_batched_sampling_points(tyx):
    """augment_gpu: geometry and source coordinates of every output pixel, against float64."""
    D, n = len(tyx), 16
    S = torch.tensor([[900.0, 1100.0, 700.0][:D]] * n)
    t = torch.tensor(tyx, dtype=torch.float32)
    torch.manual_seed(0)
    plain = ag._draw_geometry(n, S, torch.ones(n), t, 1.5, True, "cpu")
    out = ag._out_coords(tyx, torch.device("cpu"))
    src = dict(S_full=S.long(), origin=None)
    with LowPrecisionProducts():
        torch.manual_seed(0)
        g = ag._draw_geometry(n, S, torch.ones(n), t, 1.5, True, "cpu")
        g["mode"][:] = 0                                               # raw coordinates, no reflection
        x = ag._source_coords(out, g, src)
    assert all(torch.equal(g[k], plain[k]) for k in ("M", "off", "scale", "flip"))
    ref = torch.matmul(out.double(), g["M"].double().transpose(1, 2)) + g["off"].double()[:, None, :]
    assert (x - ref).abs().max() < TOL


@pytest.mark.parametrize("tyx", [(224, 208), (48, 56, 64)])
def test_per_crop_grid(tyx):
    """augment._build_grid_nd (the per-crop GPU path, all platforms), against float64."""
    D = len(tyx)
    shape = [900, 1100, 700][:D]
    c, s = np.cos(0.7), np.sin(0.7)
    M = np.eye(D) * 1.3712345
    M[-2:, -2:] = 1.3712345 * np.array([[c, -s], [s, c]])
    off = np.array([210.123, 305.456, 97.789][:D])
    with LowPrecisionProducts():
        grid = aug._build_grid_nd(M, off, shape, tyx, torch.device("cpu"))
    p = np.stack(np.meshgrid(*[np.arange(v) for v in tyx], indexing="ij"), -1) @ M.T + off
    got = (grid[0].double().numpy()[..., ::-1] + 1) / 2 * (np.array(shape) - 1)
    assert np.abs(got - p).max() < TOL


def test_omnipose_asks_for_full_precision(monkeypatch):
    """The CUDA precision lock leaves full float32 on. It used to switch TF32 back on through the matmul precision."""
    before = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    monkeypatch.setattr(precision, "_CUDA_PRECISION_LOCKED", False)
    monkeypatch.setattr(precision, "_ALLOW_TF32_ENV", False)
    try:
        torch.set_float32_matmul_precision("high")                     # a caller's setting must not survive either
        precision._lock_cuda_precision(torch.device("cuda"))
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.set_float32_matmul_precision(before[0])
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before[1:]
