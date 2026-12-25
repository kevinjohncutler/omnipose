import numpy as np
import pytest

from omnipose.utils import morph


def test_fill_holes_and_remove_small_masks():
    masks = np.zeros((6, 6), dtype=np.int32)
    masks[1:5, 1:5] = 1
    masks[2:4, 2:4] = 0  # hole
    masks[0, 5] = 2  # tiny

    out = morph.fill_holes_and_remove_small_masks(masks, min_size=4, hole_size=50, dim=2)  # 4 px hole, 12 px mask
    assert np.any(out == 1)
    assert out[0, 5] == 0
    assert out[2, 2] == 1


def _fill_reference(masks, min_size, max_size=None, hole_size=3):
    """Whole-image version: size filter, nearest-label fill of enclosed background holes no larger than
    hole_size percent of their smallest bordering mask, renumber."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, binary_dilation, label
    masks = masks.copy()
    ids, counts = np.unique(masks[masks > 0], return_counts=True)
    remove = counts < min_size if min_size > 0 else np.zeros(len(ids), bool)
    if max_size is not None:
        remove |= counts > max_size
    masks[np.isin(masks, ids[remove])] = 0
    fg = masks > 0
    hl, n = label(binary_fill_holes(fg) & ~fg)
    area = np.bincount(masks.ravel())
    holes = np.zeros(masks.shape, bool)
    for i in range(1, n + 1):
        h = hl == i
        nb = masks[binary_dilation(h) & ~h]
        if h.sum() * 100 <= hole_size * area[nb[nb > 0]].min():
            holes |= h
    if holes.any():
        _, idx = distance_transform_edt(~fg, return_indices=True)
        masks[holes] = masks[tuple(idx[:, holes])]
    remap = np.zeros(masks.max() + 1, dtype=masks.dtype)
    remap[np.unique(masks)] = np.arange(len(np.unique(masks)))
    return remap[masks]


@pytest.mark.parametrize("shape", [(120, 130), (30, 34, 38)])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("sizes", [(None, None), (0, None), (5, 400)])
@pytest.mark.parametrize("hole_size", [3, 50, 1000])
def test_fill_holes_matches_whole_image_transform(shape, seed, sizes, hole_size):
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
        out = morph.fill_holes_and_remove_small_masks(x, min_size=min_size, max_size=max_size, hole_size=hole_size, dim=dim)
        np.testing.assert_array_equal(out, _fill_reference(x, ref_min, max_size, hole_size))
    out = morph.fill_holes_and_remove_small_masks(big, hole_size=hole_size, dim=dim)
    assert len(np.unique(out)) == 3  # the enclosed mask survives


def test_fill_holes_size_limit():
    """A pinhole inside a cell is filled; a gap enclosed by several cells is kept unless hole_size allows it."""
    m = np.zeros((40, 40), np.int32)
    m[5:35, 5:20] = 1
    m[5:35, 20:35] = 2
    m[10, 10] = 0             # pinhole in mask 1 (1 px of 449)
    m[18:24, 17:23] = 0       # 36 px gap bordered by masks 1 and 2 (about 8% of each)
    out = morph.fill_holes_and_remove_small_masks(m, hole_size=3, dim=2)
    assert out[10, 10] == 1
    assert (out[18:24, 17:23] == 0).all()
    out = morph.fill_holes_and_remove_small_masks(m, hole_size=10, dim=2)
    assert (out[18:24, 17:20] == 1).all() and (out[18:24, 20:23] == 2).all()
    out = morph.fill_holes_and_remove_small_masks(m, hole_size=0, dim=2)
    assert out[10, 10] == 0


def test_clean_boundary_removes_small_edge():
    labels = np.zeros((6, 6), dtype=np.int32)
    labels[0:2, 0:2] = 1  # small edge
    labels[2:5, 2:5] = 2  # interior

    out = morph.clean_boundary(labels, boundary_thickness=1, area_thresh=10, cutoff=0.5)
    assert not np.any(out == 1)
    assert np.any(out == 2)
