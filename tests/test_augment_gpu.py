"""Tests for the batched GPU augmentation (transforms/augment_gpu.py). NVIDIA or Apple GPU."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gpu_device import DEV, needs_gpu, needs_noise

pytestmark = needs_gpu

from omnipose.transforms import augment_gpu as ag  # noqa: E402



def _blobs(shape, n, rng, r=6):
    """Label image with n balls of radius r (later ones overwrite earlier ones)."""
    lbl = np.zeros(shape, np.int32)
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    for k in range(1, n + 1):
        c = [rng.integers(r, s - r) for s in shape]
        d2 = sum((g - ci) ** 2 for g, ci in zip(grids, c))
        lbl[d2 <= r * r] = 3 * k + 1          # sparse label values
    return lbl


def _dataset(dim, nimg=6, nchan=1, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for i in range(nimg):
        shape = tuple(int(s) for s in (rng.integers(60, 90, dim) if dim == 3 else rng.integers(150, 300, dim)))
        lbl = _blobs(shape, 25 if dim == 2 else 15, rng)
        img = (lbl > 0).astype(np.float32)[None].repeat(nchan, 0) + 0.1 * rng.random((nchan,) + shape, np.float32)
        X.append(img)
        Y.append(lbl)
    return X, Y


def _run(X, Y, tyx, nchan=1, seed=0, **kw):
    torch.manual_seed(seed)
    return ag.random_rotate_and_resize_batched(X, Y, scale_range=1.5, tyx=tyx, nchan=nchan, device=DEV, **kw)


@needs_noise
@pytest.mark.parametrize("nchan", [1, 2])
def test_shapes_dtypes_labels_2d(nchan):
    X, Y = _dataset(2, nchan=nchan)
    res = _run(X, Y, (128, 128), nchan=nchan)
    assert res.images.shape == (len(X), nchan, 128, 128) and res.images.dtype == torch.float32
    assert res.labels.shape == (len(X), 128, 128) and res.labels.dtype == torch.float32
    assert res.images.device.type == DEV.type and res.labels.device.type == DEV.type
    assert torch.isfinite(res.images).all()
    assert res.images.min() >= 0 and res.images.max() <= 1
    lab = res.labels.cpu().numpy()
    for n in range(len(X)):
        vals = set(np.unique(lab[n]).astype(int))
        assert vals <= set(np.unique(Y[n]).astype(int)) | {0}
        assert len(vals) > 1, "blank crop"


@needs_noise
def test_3d():
    X, Y = _dataset(3, nimg=4)
    res = _run(X, Y, (32, 48, 48))
    assert res.images.shape == (4, 1, 32, 48, 48) and res.labels.shape == (4, 32, 48, 48)
    lab = res.labels.cpu().numpy()
    for n in range(4):
        vals = set(np.unique(lab[n]).astype(int))
        assert vals <= set(np.unique(Y[n]).astype(int)) | {0} and len(vals) > 1


@needs_noise
def test_determinism_and_cache_equivalence():
    X, Y = _dataset(2)
    a = _run(X, Y, (96, 96), seed=3)
    b = _run(X, Y, (96, 96), seed=3)
    assert torch.equal(a.images, b.images) and torch.equal(a.labels, b.labels)
    # persistent cache, then a call with everything cached (no arrays), then an over-budget cache
    cache = ag.GpuSourceCache(DEV)
    inds = list(range(len(X)))
    c = _run(X, Y, (96, 96), seed=3, cache=cache, inds=inds)
    d = _run(None, None, (96, 96), seed=3, cache=cache, inds=inds)
    small = ag.GpuSourceCache(DEV, budget_bytes=X[0].nbytes * 3)
    e = _run(X, Y, (96, 96), seed=3, cache=small, inds=inds)
    assert 0 < len(small.entries) < len(X)
    for r in (c, d, e):
        assert torch.equal(a.images, r.images) and torch.equal(a.labels, r.labels)
    c2 = _run(X, Y, (96, 96), seed=4)
    assert not torch.equal(a.images, c2.images)


@needs_noise
@pytest.mark.parametrize("big_label", [False, True])
def test_int16_label_cache_is_exact(big_label):
    """Labels are cached as int16, widened to int32 the first time a label exceeds 32767; both give the same crops
    as the uncached path (budget 0, labels uploaded per batch as int32)."""
    X, Y = _dataset(2)
    if big_label:
        Y[3] = np.where(Y[3] > 0, Y[3] + 40000, 0).astype(np.int32)
    inds = list(range(len(X)))
    ref = _run(X, Y, (96, 96), seed=5, cache=ag.GpuSourceCache(DEV, budget_bytes=0), inds=inds)
    cache = ag.GpuSourceCache(DEV)
    got = _run(X, Y, (96, 96), seed=5, cache=cache, inds=inds)
    assert len(cache.entries) == len(X)
    assert cache.lbl.dtype == (torch.int32 if big_label else torch.int16)
    assert torch.equal(ref.images, got.images) and torch.equal(ref.labels, got.labels)
    again = _run(None, None, (96, 96), seed=5, cache=cache, inds=inds)     # everything served from the cache
    assert torch.equal(ref.labels, again.labels)


def test_parameter_statistics():
    n, sr = 20000, 1.5
    S = torch.full((n, 2), 300.0, device=DEV)
    torch.manual_seed(0)
    g = ag._draw_geometry(n, S, torch.ones(n, device=DEV), torch.tensor([128., 128.], device=DEV), sr, True, DEV)
    flip = g["flip"].float().mean(0).cpu().numpy()
    assert np.all(np.abs(flip - 0.5) < 0.02)
    sc = g["scale"].cpu().numpy()
    assert sc.min() >= 1 / sr - 1e-6 and sc.max() <= sr + 1e-6
    assert abs(sc.mean() - 1.0) < 0.02                       # beta distribution with mean 1
    from omnipose.transforms.augment import PAD_MODES
    code = {'constant': 0, 'nearest': 1, 'mirror': 2}
    mode = np.bincount(g["mode"].cpu().numpy(), minlength=3) / n
    for m in PAD_MODES:                                   # each allowed mode equally often, nothing else
        assert abs(mode[code[m]] - 1 / len(PAD_MODES)) < 0.02
    assert sum(mode[code[m]] for m in PAD_MODES) == 1
    gam = ag._tri(0.75, 1.0, 2.5, (n,), DEV).cpu().numpy()
    assert gam.min() >= 0.75 and gam.max() <= 2.5 and abs(gam.mean() - (0.75 + 1 + 2.5) / 3) < 0.02
    # rescale_factor divides the scale
    g2 = ag._draw_geometry(n, S, torch.full((n,), 2.0, device=DEV), torch.tensor([128., 128.], device=DEV),
                           sr, True, DEV)
    assert abs(g2["scale"].mean().item() - 0.5) < 0.01


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("mode,pad", [(0, "zeros"), (1, "reflection"), (2, "reflection")])
def test_warp_matches_grid_sample(mode, pad, resident):
    """The coordinate-mapped gather equals grid_sample (align_corners=True) for each padding mode, from the GPU
    cache and from uploaded source windows (images over the cache budget)."""
    rng = np.random.default_rng(1)
    shape = (70, 90)
    img = rng.random((2,) + shape).astype(np.float32)
    lbl = rng.integers(0, 50, shape).astype(np.int32)
    cache = ag.GpuSourceCache(DEV, budget_bytes=None if resident else 0)
    st = {"fg": True, "mn": [0.0, 0.0], "mx": [1.0, 1.0], "nv": [None, None]}
    recs = cache.lookup([0], [img], [lbl], [st], 2, 2) * 3
    assert recs[0][0] == ("res" if resident else "host")
    tyx = (64, 64)
    torch.manual_seed(0)
    g = ag._draw_geometry(3, torch.tensor(shape).float().expand(3, 2), torch.ones(3), torch.tensor(tyx).float(),
                          1.8, True, "cpu")
    g["mode"][:] = mode
    gd = ag._geo_to(g, DEV)
    out = ag._out_coords(tyx, DEV)
    if resident:
        src_l = src_i = ag._arena_src(cache, recs, [0, 1, 2], DEV)
    else:
        src_l = ag._window_src(recs, [0, 1, 2], g, tyx, DEV, False)
        src_i = ag._window_src(recs, [0, 1, 2], g, tyx, DEV, True)
    ours = ag._warp_images(src_i, ag._source_coords(out, gd, src_i), 2).view(3, 2, *tyx)
    lab = ag._warp_labels(src_l, ag._source_coords(out, gd, src_l)).view(3, *tyx)
    # unmapped full-image coordinates; float64, which TF32 (left on by any test that builds a network) does not touch
    xr = (torch.matmul(out.cpu().double(), gd["M"].cpu().double().transpose(1, 2)) + gd["off"].cpu()[:, None, :]).float().to(DEV)
    norm = 2 * xr / (torch.tensor(shape, device=DEV).float() - 1) - 1
    grid = norm.flip(-1).view(3, *tyx, 2)
    ref = F.grid_sample(torch.as_tensor(img, device=DEV)[None].expand(3, -1, -1, -1), grid, mode="bilinear",
                        padding_mode=pad, align_corners=True)
    assert (ours - ref).abs().max() < 1e-4
    labref = F.grid_sample(torch.as_tensor(lbl, device=DEV).float()[None, None].expand(3, -1, -1, -1), grid,
                           mode="nearest", padding_mode=pad, align_corners=True)[:, 0]
    # nearest rounding differs only at exact half-pixel ties
    assert (lab.float() != labref).float().mean() < 1e-3


@pytest.mark.parametrize("shape", [(3, 50, 61), (2, 17, 20, 23)])
def test_mode_filter_matches_reference(shape):
    from omnipose.transforms.augment import _mode_filter_batched
    torch.manual_seed(0)
    lbl = torch.randint(0, 4, shape, device=DEV, dtype=torch.int32) * torch.randint(0, 2, shape, device=DEV,
                                                                                   dtype=torch.int32)
    assert torch.equal(ag._mode_filter(lbl), _mode_filter_batched(lbl))


@needs_noise
@pytest.mark.parametrize("num_workers", [0, 1])
def test_train_with_gpu_augment(num_workers, monkeypatch):
    """train(..., gpu_augment=True) runs the batched augmentation in the loop (workers only fetch)."""
    from omnipose.models import OmniModel
    calls = []
    orig = ag.BatchedAugment.__call__

    def counting(self, inds, images=None, labels=None):
        calls.append((len(inds), images is None))
        return orig(self, inds, images, labels)
    monkeypatch.setattr(ag.BatchedAugment, "__call__", counting)
    rng = np.random.default_rng(0)
    Y = [_blobs((120, 130), 20, rng) for _ in range(8)]
    X = [(y > 0).astype(np.float32) + 0.1 * rng.random(y.shape, np.float32) for y in Y]
    torch.manual_seed(0)
    model = OmniModel(gpu=True, pretrained_model=False, model_type=None, net_avg=False, use_torch=True,
                      dim=2, nchan=1, nclasses=4, omni=True, logits=True)
    model.train(X, Y, [None] * len(Y), channels=None, channel_axis=None, normalize=True, save_path=None, n_epochs=2,
                batch_size=4, num_workers=num_workers, min_train_masks=0, tyx=(64, 64), do_rescale=False,
                gpu_augment=True)
    assert len(calls) == 4 and all(n == 4 for n, _ in calls)
    assert all(none for _, none in calls)          # in-memory data: the loader passes indices only
    assert model._gpu_augment is None
