"""Exactness tests for the fast training-augmentation path (transforms/augment.py).

Each optimization must reproduce what it replaced: the tail-percentile normalize
matches normalize99 bit for bit, the compact and batched mode filters match the
original one-hot filter, the crop window samples the same values as the full
array, the per-image stats cache and the optimistic blank test leave every crop
and the random stream unchanged.
"""

import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from omnipose.transforms import augment as A
from ocdkit.array import normalize99

DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


def _mode_filter_onehot(lbl_t):
    """The original GPU mode filter: one-hot over every label number up to the max."""
    ndim = lbl_t.ndim
    conv = {2: F.conv2d, 3: F.conv3d}[ndim]
    kernel = torch.ones(1, 1, *([3] * ndim), dtype=torch.float32, device=lbl_t.device)
    lbl_long = lbl_t.long()
    m = int(lbl_long.max())
    if m == 0:
        return lbl_t
    uniq = torch.arange(0, m + 1, device=lbl_t.device)
    masks = (lbl_long.unsqueeze(0) == uniq.view(-1, *([1] * ndim))).float()
    counts = conv(masks.unsqueeze(1), kernel, padding=1).squeeze(1)
    mode_map = uniq[counts.argmax(dim=0)].float()
    fg = lbl_t > 0
    return torch.where(fg, torch.where(mode_map > 0, mode_map, lbl_t), lbl_t)


def _random_labels(rng, shape, n, spread=50):
    lbl = np.zeros(shape, np.int32)
    for i in range(1, n + 1):
        c = [rng.integers(0, s) for s in shape]
        sl = tuple(slice(max(0, ci - 3), ci + 3) for ci in c)
        lbl[sl] = i * spread                         # sparse label numbers
    noise = rng.random(shape) < 0.05                 # speckle creates ties and fragments
    lbl[noise] = rng.integers(0, n + 1, int(noise.sum())) * spread
    return lbl


@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_normalize99_tails_bitwise(device):
    g = torch.Generator().manual_seed(0)
    for shape in [(224, 224), (12, 12, 12), (7, 300), (64, 64, 64)]:
        for kind in ("uniform", "ties", "skewed"):
            x = torch.rand(shape, generator=g)
            if kind == "ties":
                x = (x * 20).floor() / 20
            if kind == "skewed":
                x = x ** 6
            x = x.to(device)
            for lo, hi in [(0.0, 100.0), (0.05, 99.93), (0.1, 99.9), (0.0137, 99.981)]:
                assert torch.equal(normalize99(x, lower=lo, upper=hi), A._normalize99_tails(x, lower=lo, upper=hi))


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("shape", [(40, 52), (14, 18, 16)])
def test_mode_filters_match_original(device, shape):
    rng = np.random.default_rng(3)
    batch = [torch.from_numpy(_random_labels(rng, shape, 12)).float().to(device) for _ in range(5)]
    batch.append(torch.zeros(shape, device=device))                     # blank
    batch.append(torch.full(shape, 7.0, device=device))                 # one label everywhere
    ref = [_mode_filter_onehot(b) for b in batch]
    for b, r in zip(batch, ref):
        assert torch.equal(A._mode_filter_gpu(b), r)
    assert torch.equal(A._mode_filter_batched(torch.stack(batch)), torch.stack(ref))


@pytest.mark.parametrize("mode", ["constant", "nearest", "mirror"])
@pytest.mark.parametrize("dim", [2, 3])
def test_crop_window_samples_same_values(mode, dim):
    """Sampling the window gives the full-array result up to float32 rounding."""
    rng = np.random.default_rng(11)
    device = torch.device("cpu")
    pad = A._SCIPY_TO_TORCH_PAD[mode]
    for trial in range(12):
        s_in = tuple(int(v) for v in rng.integers(10, 90, dim))
        tyx = tuple(int(v) for v in rng.integers(6, 40, dim))
        src = torch.from_numpy(rng.random(s_in).astype(np.float32))[None, None]
        lbl = torch.from_numpy(_random_labels(rng, s_in, 8).astype(np.float32))[None, None]
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        M_inv = q * rng.uniform(0.5, 2.0, dim)
        offset = rng.uniform(-30, 120, dim)
        win, origin, s_win = A._crop_window(M_inv, offset, s_in, tyx, mode)
        g_full = A._build_grid_nd(M_inv, offset, s_in, tyx, device)
        g_win = A._build_grid_nd(M_inv, offset, s_win, tyx, device, origin=origin)
        sl = (slice(None), slice(None)) + win
        a = F.grid_sample(src, g_full, mode="bilinear", padding_mode=pad, align_corners=True)
        b = F.grid_sample(src[sl], g_win, mode="bilinear", padding_mode=pad, align_corners=True)
        assert torch.allclose(a, b, atol=2e-4), (trial, float((a - b).abs().max()))
        la = F.grid_sample(lbl, g_full, mode="nearest", padding_mode=pad, align_corners=True)
        lb = F.grid_sample(lbl[sl], g_win, mode="nearest", padding_mode=pad, align_corners=True)
        assert (la != lb).float().mean() < 1e-3


def _call(X, Y, seed, device, nimg, stats=None, blank=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = A.random_rotate_and_resize(X[:nimg], Y[:nimg], tyx=(32, 32), scale_range=1.5, do_flip=True,
                                     nchan=1, allow_blank_masks=blank, device=device, stats=stats,
                                     inds=list(range(nimg)))
    return out[0].cpu(), out[1].cpu(), torch.rand(1).item()


@pytest.fixture
def sparse_set():
    """Few small cells in large fields: most 32 px crops are blank and get redrawn."""
    rng = np.random.default_rng(9)
    X, Y = [], []
    for _ in range(12):
        lbl = np.zeros((160, 160), np.int32)
        for i in range(1, 4):
            y, x = rng.integers(10, 150, 2)
            lbl[y - 4:y + 4, x - 6:x + 6] = i
        X.append((((lbl > 0) * 0.7 + rng.random(lbl.shape) * 0.3)[None]).astype(np.float32))
        Y.append(lbl)
    return X, Y


@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_stats_cache_and_optimistic_blank_test_are_exact(device, sparse_set, monkeypatch):
    X, Y = sparse_set
    monkeypatch.setattr(A, "USE_CROP_WINDOW", False)        # isolate from window rounding
    stats = [A.augment_stats(x, y) for x, y in zip(X, Y)]
    for seed in range(6):
        base = _call(X, Y, seed, device, 12)                          # optimistic (batch >= 8)
        cached = _call(X, Y, seed, device, 12, stats=stats)
        monkeypatch.setattr(A, "OPTIMISTIC_MIN_BATCH", 10 ** 9)       # force sequential
        seq = _call(X, Y, seed, device, 12)
        monkeypatch.setattr(A, "OPTIMISTIC_MIN_BATCH", 8)
        for other in (cached, seq):
            assert torch.equal(base[0], other[0])
            assert torch.equal(base[1], other[1])
            assert base[2] == other[2]                                # same RNG position


def test_numpy_worker_path_unchanged_by_stats(sparse_set):
    X, Y = sparse_set
    stats = [A.augment_stats(x, y) for x, y in zip(X, Y)]
    for seed in range(3):
        torch.manual_seed(seed)
        np.random.seed(seed)
        a = A.random_rotate_and_resize(X[:4], Y[:4], tyx=(32, 32), nchan=1, device=None)
        torch.manual_seed(seed)
        np.random.seed(seed)
        b = A.random_rotate_and_resize(X[:4], Y[:4], tyx=(32, 32), nchan=1, device=None, stats=stats[:4])
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
