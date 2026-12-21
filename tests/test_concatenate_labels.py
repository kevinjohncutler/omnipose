"""concatenate_labels must offset each crop by the previous crops' label range (not double it), keep labels unique across crops,
and shift links with their own crop."""
import numpy as np
from omnipose.core.flows import concatenate_labels


def _crops(n, maxlab=100, shape=(32, 32), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = rng.integers(0, maxlab + 1, size=shape)
        m.flat[0] = maxlab           # every crop reaches its max label
        out.append(m)
    return np.stack(out)


def test_offset_grows_linearly_not_exponentially():
    n = 16
    masks = _crops(n)
    res = concatenate_labels(masks, [None] * n, n)
    flat = res.flat.reshape((n,) + masks.shape[1:])
    maxima = [int(flat[i].max()) for i in range(n)]
    assert maxima[-1] == 100 * n      # 100, 200, ..., 1600 (was 3,309,567 at the 16th crop)
    assert all(b - a == 100 for a, b in zip(maxima, maxima[1:]))


def test_labels_unique_across_crops_and_background_kept():
    n = 4
    masks = _crops(n, maxlab=7)
    res = concatenate_labels(masks, [None] * n, n)
    flat = res.flat.reshape((n,) + masks.shape[1:])
    sets = [set(np.unique(flat[i][flat[i] > 0]).tolist()) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            assert not (sets[i] & sets[j])
    assert np.array_equal(flat == 0, masks == 0)


def test_links_shift_with_their_crop():
    n = 3
    masks = _crops(n, maxlab=10)
    links = [{(1, 2)}, set(), {(3, 4), (5, 6)}]
    res = concatenate_labels(masks, links, n)
    assert res.links == {(1, 2), (23, 24), (25, 26)}   # crop 3 shifted by 10 + 10


def test_empty_crop_does_not_reset_offset():
    masks = _crops(3, maxlab=5)
    masks[1][:] = 0
    res = concatenate_labels(masks, [None] * 3, 3)
    flat = res.flat.reshape(masks.shape)
    assert flat[2].max() == 10 and flat[0].max() == 5
