"""Graph route on the GPU (transforms/augment_gpu.py with reach_K) against the host route. NVIDIA or Apple GPU."""
import numpy as np
import pytest
import torch

from gpu_device import DEV, needs_cuda, needs_gpu

pytestmark = needs_gpu

from omnipose.core import affinity_warp as aw  # noqa: E402
from omnipose.data.train import _GraphedFlows, train_set  # noqa: E402
from omnipose.transforms import augment_gpu as ag  # noqa: E402

TYX = (128, 112)
K = 4


def _scene(rng, shape):
    """Touching discs plus a hairpin made of three linked pieces (its arms touch without being connected)."""
    lab = np.zeros(shape, np.int32)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for i in range(4, 34):
        cy, cx, r = rng.integers(0, shape[0]), rng.integers(0, shape[1]), rng.integers(3, 12)
        lab[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = i
    y, x = rng.integers(20, shape[0] - 40), rng.integers(20, shape[1] - 70)
    lab[y:y + 5, x:x + 45] = 1
    lab[y + 5:y + 10, x:x + 45] = 3
    lab[y:y + 10, x + 45:x + 50] = 2
    return lab, {(1, 2), (2, 3)}


def _data(n=6, seed=0):
    rng = np.random.default_rng(seed)
    labs, links = zip(*[_scene(rng, tuple(rng.integers(150, 260, 2))) for _ in range(n)])
    imgs = [((lab > 0) + 0.1 * rng.random(lab.shape)).astype(np.float32)[None] for lab in labs]
    return imgs, list(labs), list(links), [aw.build_reach(lab, ln, K=K) for lab, ln in zip(labs, links)]


def _run(X, Y, R, seed=0, **kw):
    torch.manual_seed(seed)
    return ag.random_rotate_and_resize_batched(X, Y, scale_range=1.5, tyx=TYX, device=DEV, reach=R, reach_K=K, **kw)


@pytest.fixture(autouse=True)
def _keep_precision():
    prev = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(prev)


def _record_geometry(monkeypatch):
    seen = []
    orig = ag._geo_to
    monkeypatch.setattr(ag, "_geo_to", lambda g, device: (seen.append({k: v.clone() for k, v in g.items()}), orig(g, device))[1])
    return seen


@pytest.mark.parametrize("tf32", [False, True])
def test_same_graph_as_the_host_route(monkeypatch, tf32):
    """Every crop of the GPU batch, redone by the host path (crop_sources_numpy and the listed cleanup on the CPU) with the
    same affine map: same foreground and connections, before and after the cleanup. The host samples in float64, so a pixel
    whose coverage is within rounding of one half may differ."""
    torch.set_float32_matmul_precision("high" if tf32 else "highest")        # training runs with TF32 on; the sampling points must not care
    X, Y, _, R = _data()
    total = diff = conn = cdiff = 0
    for seed in range(4):
        with monkeypatch.context() as m:
            seen = _record_geometry(m)
            got = _run(X, Y, R, seed)
        g = seen[-1]
        host = aw.GraphSources.stack([aw.crop_sources_numpy(R[i], g["M"][i].double().numpy(), TYX, g["off"][i].double().numpy(), "mirror", K=K)
                                      for i in range(len(X))], K).to("cpu")
        s = got.labels.sources()
        for clean in (False, True):
            if clean:
                ha, hf, _ = aw.complete_rule(host.Rp, host.yp, host.xp, K, host.uy, host.ux)
                ga, gf = aw.complete_rule_dense(s.Rp, s.yp, s.xp, K, s.uy, s.ux)
            else:
                ha, hf = aw.warp_affinity(host.Rp, host.yp, host.xp, K)
                ga, gf = aw.warp_affinity(s.Rp, s.yp, s.xp, K)
            total += hf.numel(); diff += int((hf != gf.cpu()).sum()); conn += int(ha.sum()); cdiff += int((ha != ga.cpu()).sum())
    print(f"pixels {diff} of {total}, connections {cdiff} of {conn}")
    assert diff <= 1e-5 * total and cdiff <= 5e-5 * conn


def test_identical_vote_for_identical_coordinates():
    """Fed the very same sampling points, the vote on cached sources and the host vote agree on every word."""
    X, Y, _, R = _data(n=3)
    s = _run(X, Y, R).labels.sources()
    cache = ag.GpuSourceCache(DEV, budget_bytes=2 ** 28, reach_K=K)
    st = [ag.augment_stats(x, y) for x, y in zip(X, Y)]
    recs = cache.lookup([0, 1, 2], X, Y, st, 1, 2, R)
    src = ag._arena_src(cache, recs, [0, 1, 2], DEV)
    x = torch.stack([s.uy.flatten(1), s.ux.flatten(1)], -1)
    g = ag._warp_graph(cache.words.view(-1, cache.nw), cache.local, src, x, TYX, K, "vote").sources()
    g = (g.Rp, g.yp, g.xp, g.uy, g.ux)
    for i, r in enumerate(R):
        t = lambda v: torch.tensor(v).view(1, 1, 1)
        h = aw._vote(torch.from_numpy(r).reshape(r.shape[0], -1), t(0), t(r.shape[1]), t(r.shape[2]), s.uy[i:i + 1].cpu(), s.ux[i:i + 1].cpu(), ["zeros"], K, coords=True)
        assert all(torch.equal(a[i].cpu(), b[0]) for a, b in zip(g, h))


@pytest.mark.parametrize("budget", ["all", "some", "none"])
def test_cached_and_windowed_sources_agree(budget):
    """The crops do not depend on what fits in the GPU cache (cached, uploaded windows, or a mix)."""
    X, Y, _, R = _data()
    ref = _run(X, Y, R)
    full = ag.GpuSourceCache(DEV, budget_bytes=2 ** 30, reach_K=K)
    _run(X, Y, R, cache=full, inds=list(range(6)))
    need = full._bytes_needed(0, 0)
    c = ag.GpuSourceCache(DEV, budget_bytes={"all": 2 ** 30, "some": need // 2, "none": 0}[budget], reach_K=K)
    st = [ag.augment_stats(x, y) for x, y in zip(X, Y)]
    kw = dict(cache=c, inds=list(range(6)), stats=st)
    _run(X, Y, R, **kw)
    got = _run(X, Y, R, **kw)
    assert len(c.entries) == {"all": 6, "none": 0}.get(budget, len(c.entries)) and (budget != "some" or 0 < len(c.entries) < 6)
    held = sum(b.numel() * b.element_size() for b in (c.img, c.lbl, c.words, c.local))
    assert held <= c.budget
    (a, fa), (b, fb) = [aw.warp_affinity(s.Rp, s.yp, s.xp, K) for s in (ref.labels.sources(), got.labels.sources())]
    assert (fa != fb).float().mean() < 1e-5 and (a != b).float().mean() < 1e-5
    if budget == "all":
        assert torch.equal(ref.images, got.images) and torch.equal(fa, fb) and torch.equal(a, b)


def test_same_crops_as_the_label_route(monkeypatch):
    X, Y, _, R = _data()
    with monkeypatch.context() as m:
        seen = _record_geometry(m)
        _run(X, Y, R)
        g = seen[-1]
        torch.manual_seed(0)
        ag.random_rotate_and_resize_batched(X, Y, scale_range=1.5, tyx=TYX, device=DEV)
        assert all(torch.equal(g[k], seen[-1][k]) for k in g)


@needs_cuda
def test_graphed_flow_labels_are_exact():
    X, Y, links, R = _data()
    cache = ag.GpuSourceCache(DEV, budget_bytes=2 ** 28, reach_K=K)
    ds = train_set(X, Y, links, dim=2, nchan=1, nclasses=4, omni=True, device=DEV, tyx=TYX, scale_range=1.5, graph_aug=True,
                   affinity_field=False, allow_blank_masks=False, timing=False, do_rescale=False)
    gf = _GraphedFlows(ds)
    for seed in range(6):
        res = _run(X, Y, R, seed, cache=cache, inds=list(range(6)))
        s = res.labels
        assert isinstance(s, aw.SourceBatch)
        ref = s.sources()
        _, a = ds.compute_flows_gpu(res.images, ref, links, DEV)
        _, b = gf(res.images, s, links, DEV)
        assert torch.equal(a, b)
    assert len(gf.graphs) == 1


@pytest.mark.parametrize("kw, batched", [({"graph_aug": True}, True), ({"graph_aug": True, "cuda_graph": True}, True), ({"graph_aug": True, "gpu_augment": False}, False),
                                         ({}, True), ({"graph_aug": False}, False)])
def test_training_defaults(kw, batched, monkeypatch):
    """2D training takes the graph route by default, and on a GPU the batched path, with linked cells."""
    from omnipose.models import OmniModel
    kinds = []
    orig = ag.BatchedAugment.__call__

    def spy(self, inds, images=None, labels=None):
        out = orig(self, inds, images, labels)
        kinds.append(type(out[1]).__name__)
        return out
    monkeypatch.setattr(ag.BatchedAugment, "__call__", spy)
    X, Y, links, _ = _data(n=8)
    model = OmniModel(gpu=True, pretrained_model=False, model_type=None, net_avg=False, use_torch=True, dim=2, nchan=1, nclasses=4,
                      omni=True, logits=True)
    model.train([x[0] for x in X], Y, links, channels=None, channel_axis=None, normalize=True, save_path=None, n_epochs=4, batch_size=4,
                num_workers=0, min_train_masks=0, tyx=(64, 64), **kw)
    assert kinds == (["SourceBatch"] * 8 if batched else [])


def test_default_list_size_loses_nothing():
    """On ordinary crops the fixed-length lists of the cleanup hold every flagged pixel: same result as with room for all."""
    X, Y, _, R = _data(n=16)
    for seed in range(3):
        s = _run(X, Y, R, seed).labels.sources()
        a, b = [[t.clone() for t in (s.Rp, s.yp, s.xp)] for _ in range(2)]
        size = 4 * max(4096, s.yp.numel() // aw.LIST_SHARE)        # a list of every pixel would take 5 GB
        spurs, bridges = aw.spurs_and_bridges(*aw.warp_affinity(*a, K))
        assert 0 < int((spurs | bridges).sum()) < size // 4         # so this list has room for all, several times over
        x = aw.complete_rule_dense(*a, K, s.uy, s.ux)
        y = aw.complete_rule_dense(*b, K, s.uy, s.ux, size=size)
        assert all(torch.equal(u, v) for u, v in zip((*x, *a), (*y, *b)))


@needs_cuda
def test_captured_graph_follows_the_growing_cache():
    """The captured graph reads the source cache in place. Images added later move the cache: no stale reads."""
    X, Y, links, R = _data(n=12)
    ds = train_set(X, Y, links, dim=2, nchan=1, nclasses=4, omni=True, device=DEV, tyx=TYX, scale_range=1.5, graph_aug=True,
                   affinity_field=False, allow_blank_masks=False, timing=False, do_rescale=False)
    st = [ag.augment_stats(x, y) for x, y in zip(X, Y)]
    cache = ag.GpuSourceCache(DEV, budget_bytes=2 ** 28, reach_K=K)
    grow = cache._grow
    cache._grow = lambda buf, used, need, limit: grow(buf, used, need, need)      # no slack: every new image moves the buffers
    gf = _GraphedFlows(ds)
    seen = set()
    for step in range(16):
        ids = [i % min(12, 4 + 4 * (step // 5)) for i in range(step, step + 4)]
        torch.manual_seed(step)
        res = ag.random_rotate_and_resize_batched([X[i] for i in ids], [Y[i] for i in ids], scale_range=1.5, tyx=TYX, device=DEV, cache=cache, inds=ids,
                                                  stats=[st[i] for i in ids], reach=[R[i] for i in ids], reach_K=K)
        seen.add(res.labels.words.data_ptr())
        _, a = ds.compute_flows_gpu(res.images, res.labels.sources(), None, DEV)
        _, b = gf(res.images, res.labels, None, DEV)
        assert torch.equal(a, b)
    assert len(seen) > 1 and len(gf.graphs) == 1
