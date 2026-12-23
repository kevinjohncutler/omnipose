"""The GPU augmentation's illumination field (OpenSimplex on the GPU, from ocdkit.noise) equals the CPU path's
for the same seeds and scales. CUDA only."""
import numpy as np
import pytest
import torch

from gpu_device import DEV, needs_gpu, needs_noise

pytestmark = [needs_gpu, needs_noise]

from opensimplex import OpenSimplex  # noqa: E402

from omnipose.transforms import augment_gpu as ag  # noqa: E402

TOL = 1e-7          # float32 rounding of values in [-1, 1] (half an ulp near 1 is 6e-8)
SEEDS = [0, 1, 3, 2 ** 31 - 1, 123456789012345, 2 ** 63 - 1, 2 ** 64 + 5, -1, -987654321, -(2 ** 70)]
SCALES = [2.0, 2.5, 3.0, 7.3, 10.0, 33.3, 64.0, 200.0]


def _cpu_illumination(tyx, fs, seed):
    """augment.random_rotate_and_resize's illumination field ([0] on, [7] off) for a given seed and fs."""
    from omnipose.transforms.augment import rescale, _SIMPLEX_NOISE
    dim = len(tyx)
    coords = [np.arange(0, s, dtype=np.float32) / np.float64(fs) for s in tyx[::-1]]
    f = rescale(getattr(OpenSimplex(seed=seed), _SIMPLEX_NOISE[dim])(*coords))
    if dim > 2:
        f = np.clip(0.5 + (f - 0.5) * np.sqrt(dim / 2), 0, 1)
    return f


@pytest.mark.parametrize("tyx", [(96, 80), (24, 32, 28)])
def test_augment_gpu_field_equals_cpu_formula(tyx):
    N, C = 3, 2
    D = len(tyx)
    fs = torch.tensor([[6.5, 14.0], [30.0, 2.25], [90.0, 11.0]], device=DEV)          # float32, as in training
    flip = torch.tensor([[0] * D, [1] + [0] * (D - 1), [1] * D], device=DEV)
    torch.manual_seed(123)
    seeds = torch.randint(0, 2 ** 31, (N * C,)).tolist()                               # what _smooth_field draws
    torch.manual_seed(123)
    field = ag._smooth_field(tyx, fs, flip).view(N, C, *tyx).cpu().numpy()
    for n in range(N):
        dims = [d for d in range(D) if flip[n, d]]
        for c in range(C):
            ref = _cpu_illumination(tyx, float(fs[n, c]), seeds[n * C + c])
            ref = np.flip(ref, dims) if dims else ref                                  # the CPU path flips after
            np.testing.assert_allclose(field[n, c], ref, rtol=0, atol=1e-6 if DEV.type == "cuda" else 2e-4)
    assert field.min() >= 0 and field.max() <= 1
