"""The kernels of the graph augmentation (core/graph_triton.py) against the torch code they replace: Triton on NVIDIA GPUs, the
Metal translation (core/metal_kernels.py) on Apple GPUs."""
import numpy as np
import pytest
import torch

from omnipose.core import affinity_warp as aw

from gpu_device import DEV, needs_kernels

pytestmark = needs_kernels


def _both(monkeypatch, f):
    """f() with the kernels and with torch."""
    monkeypatch.setenv("OMNI_AFFINITY_FAST", "1")
    a = f()
    monkeypatch.setenv("OMNI_AFFINITY_FAST", "0")
    b = f()
    monkeypatch.setenv("OMNI_AFFINITY_FAST", "1")
    return a, b


def _same(a, b):
    assert len(a) == len(b)
    for i, (u, v) in enumerate(zip(a, b)):
        assert u.dtype == v.dtype and u.shape == v.shape and torch.equal(u, v), f"output {i}: {int((u != v).sum())} differ"


def _sources(seed, K, B=6, H=61, W=83):
    """Source images full of small touching objects, holes, and thin lines, and sampling points around them."""
    rng = np.random.default_rng(seed)
    words, local, base, hh, ww, pts, at = [], [], [], [], [], [], 0
    for _ in range(B):
        h, w = rng.integers(40, 90, 2)
        lab = np.zeros((h, w), np.int32)
        yy, xx = np.mgrid[:h, :w]
        for i in range(1, 40):
            cy, cx, t = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0, np.pi)
            u, v = (yy - cy) * np.sin(t) + (xx - cx) * np.cos(t), (yy - cy) * np.cos(t) - (xx - cx) * np.sin(t)
            lab[(np.abs(u) < rng.uniform(1, 20)) & (np.abs(v) < rng.uniform(0.5, 4))] = i
        lab[rng.random(lab.shape) < 0.03] = 0
        R = torch.from_numpy(aw.build_reach(lab, {(1, 2), (3, 4)}, K=K)).reshape(-1, h * w)
        words.append(R.T); local.append(aw._local9(R, K).to(torch.int16)); base.append(at); hh.append(h); ww.append(w); at += h * w
        a, s = rng.uniform(0, 2 * np.pi), rng.uniform(0.7, 1.6)
        oy, ox = np.mgrid[:H, :W] - np.array([H / 2, W / 2])[:, None, None]
        p = np.stack([s * (np.cos(a) * oy - np.sin(a) * ox) + h / 2, s * (np.sin(a) * oy + np.cos(a) * ox) + w / 2]).astype(np.float32)
        pts.append(np.round(p) if rng.random() < 0.3 else p)               # whole-pixel points too: exact ties
    pts = torch.from_numpy(np.stack(pts)).to(DEV)
    t = lambda v: torch.tensor(v, device=DEV).view(-1, 1, 1)
    return torch.cat(words).contiguous().to(DEV), torch.cat(local).to(DEV), t(base), t(hh), t(ww), pts[:, 0].contiguous(), pts[:, 1].contiguous()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("K", [2, 3, 4, 6])                                 # 1, 1, 2, and 3 words per pixel
def test_every_step(K, seed, monkeypatch):
    s = _sources(seed, K)
    a, b = _both(monkeypatch, lambda: aw._vote(s[0], *s[2:], ["zeros"] * 6, K, coords=True, local=s[1]))
    _same(a, b)
    Rp, yp, xp, uy, ux = b
    a, b = _both(monkeypatch, lambda: aw.warp_affinity(Rp, yp, xp, K))
    _same(a, b)
    aff, fg = b
    (sp, br, r), (sp0, br0, c) = _both(monkeypatch, lambda: aw._flags(aff, fg))
    _same((sp, br), (sp0, br0))
    assert torch.equal(r, sum(ci.to(torch.uint8) << i for i, ci in enumerate(c)))
    assert sp.any() and br.any()
    bad = sp | br
    a, b = _both(monkeypatch, lambda: aw._join_from(aff, fg & ~bad, bad))
    _same(a, b)
    rng = torch.Generator(DEV).manual_seed(seed)
    cand = (sp & ~br) & (torch.rand(fg.shape, device=DEV, generator=rng) < 0.7)
    x = aw._erasable(aff, fg, sp, br, r, cand)
    monkeypatch.setenv("OMNI_AFFINITY_FAST", "0")
    y = aw._erasable(aff, fg, sp, br, c, cand)
    monkeypatch.setenv("OMNI_AFFINITY_FAST", "1")
    _same(x, y)
    assert x[0].any() and x[1].any()

    def erase():
        R = Rp.clone()
        return aw._erase(aff, fg, R, x[0]) + (R,)
    _same(*_both(monkeypatch, erase))
    mm = ~fg & (torch.rand(fg.shape, device=DEV, generator=rng) < 0.1)
    a, b = _both(monkeypatch, lambda: (aw._new_insets(fg, fg | mm, mm),))
    _same(a, b)
    assert a[0].any()


@pytest.mark.parametrize("seed", range(4))
def test_whole_operation(seed, monkeypatch):
    s = _sources(seed + 10, 4, B=8, H=128, W=112)
    _same(*_both(monkeypatch, lambda: aw.resample_graph(*s, 4)))
