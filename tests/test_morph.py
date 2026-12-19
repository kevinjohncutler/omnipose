import numpy as np
import pytest

from omnipose.utils import morph


def test_fill_holes_and_remove_small_masks():
    masks = np.zeros((6, 6), dtype=np.int32)
    masks[1:5, 1:5] = 1
    masks[2:4, 2:4] = 0  # hole
    masks[0, 5] = 2  # tiny

    out = morph.fill_holes_and_remove_small_masks(masks, min_size=4, hole_size=10, dim=2)
    assert np.any(out == 1)
    assert out[0, 5] == 0
    assert out[2, 2] == 1


def _fill_reference(masks, min_size, max_size=None):
    """Whole-image version: size filter, nearest-label fill of enclosed background, renumber."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt
    masks = masks.copy()
    ids, counts = np.unique(masks[masks > 0], return_counts=True)
    remove = counts < min_size if min_size > 0 else np.zeros(len(ids), bool)
    if max_size is not None:
        remove |= counts > max_size
    masks[np.isin(masks, ids[remove])] = 0
    fg = masks > 0
    holes = binary_fill_holes(fg) & ~fg
    if holes.any():
        _, idx = distance_transform_edt(~fg, return_indices=True)
        masks[holes] = masks[tuple(idx[:, holes])]
    remap = np.zeros(masks.max() + 1, dtype=masks.dtype)
    remap[np.unique(masks)] = np.arange(len(np.unique(masks)))
    return remap[masks]


@pytest.mark.parametrize("shape", [(120, 130), (30, 34, 38)])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("sizes", [(None, None), (0, None), (5, 400)])
def test_fill_holes_matches_whole_image_transform(shape, seed, sizes):
    """Per-hole bounding-box fill equals one distance transform over the whole image, ties included."""
    from scipy.ndimage import maximum_filter
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 60, size=shape).astype(np.int32)
    a[a < 30] = 0
    a = (maximum_filter(a, 3) * (rng.random(shape) > 0.1)).astype(np.int32)
    a[a == 41] = 0
    big = np.zeros(shape, np.int32)  # one large mask with enclosed holes of several sizes and an enclosed mask
    sl = tuple(slice(4, s - 4) for s in shape)
    big[sl] = 100
    inner = tuple(slice(8, 11) for _ in shape)
    big[inner] = 0
    big[tuple(slice(14, 15) for _ in shape)] = 0
    big[tuple(slice(17, 20) for _ in shape)] = 101
    dim = len(shape)
    for x in (a, big):
        min_size, max_size = sizes
        ref_min = 3 ** dim if min_size is None else min_size
        out = morph.fill_holes_and_remove_small_masks(x, min_size=min_size, max_size=max_size, hole_size=3, dim=dim)
        np.testing.assert_array_equal(out, _fill_reference(x, ref_min, max_size))
    out = morph.fill_holes_and_remove_small_masks(big, hole_size=3, dim=dim)
    assert len(np.unique(out)) == 3  # the enclosed mask survives


def test_clean_boundary_removes_small_edge():
    labels = np.zeros((6, 6), dtype=np.int32)
    labels[0:2, 0:2] = 1  # small edge
    labels[2:5, 2:5] = 2  # interior

    out = morph.clean_boundary(labels, boundary_thickness=1, area_thresh=10, cutoff=0.5)
    assert not np.any(out == 1)
    assert np.any(out == 2)
