"""The Triton eikonal step (core/eikonal_triton.py) against the torch step it replaces, and the full solve
with and without it. Needs an NVIDIA GPU with Triton."""
import pytest
import torch

from omnipose import utils
from omnipose.core import eikonal_triton as ET
from omnipose.core import fields as FL

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and ET.available()), reason="needs CUDA and Triton")


def _setup(nd, shape, L, seed=0, dev="cuda"):
    dev = torch.device(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    steps_np, inds, _, fact, _ = utils.kernel_setup(nd)
    steps = [tuple(int(s) for s in row) for row in steps_np]
    nsample = shape[0] // L
    ends = [i * L - 1 for i in range(1, nsample)]
    starts = [i * L for i in range(1, nsample)]
    T = torch.rand(shape, device=dev, generator=g) * 10
    aff = torch.rand((3 ** nd,) + shape, device=dev, generator=g) < 0.85
    aff[:, torch.rand(shape, device=dev, generator=g) < 0.2] = False
    consts = (torch.tensor(nd), tuple(torch.tensor(i, device=dev) for i in inds),
              torch.tensor(fact, device=dev, dtype=torch.float32))
    return T, aff, steps, ends, starts, consts


@pytest.mark.parametrize("nd,shape,L", [(2, (3 * 40, 37), 40), (2, (50, 61), 50), (3, (2 * 20, 17, 23), 20), (3, (9, 12, 7), 9)])
def test_step_matches_torch(nd, shape, L):
    T, aff, steps, ends, starts, (d, inds, fact) = _setup(nd, shape, L)
    seam = FL._make_seam_mask(len(steps), shape, steps, ends, starts, T.device) if ends else None
    ref = FL._eikonal_step(T, aff, seam, aff.any(0).float(), d, inds, fact, steps)
    assert ET.supported(T, aff, ends, starts)
    got = ET.step(T, ET.pack_affinity(aff), ends, starts)
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("nd,shape,L", [(2, (2 * 48, 48), 48), (3, (2 * 24, 24, 24), 24)])
def test_full_solve_matches_torch(nd, shape, L, monkeypatch):
    T, aff, steps, ends, starts, (d, inds, fact) = _setup(nd, shape, L, seed=1)
    T0 = (aff.any(0)).float()
    center = len(steps) // 2
    args = (aff, steps, center, d, inds, fact, 50, True)
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "0")
    monkeypatch.setattr(FL, "_GRID_EPS", -1.0)     # the torch path's early stop off: 50 iterations, like Triton
    ref = FL._iterate_grid(T0.clone(), *args, seam_ends=ends, seam_starts=starts)
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "1")
    got = FL._iterate_grid(T0.clone(), *args, seam_ends=ends, seam_starts=starts)
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_irregular_seams_fall_back():
    T, aff, *_ = _setup(2, (100, 30), 100)
    assert not ET.supported(T, aff, [39], [40, 70])


# ── First step of _iterate_grid and _gradient_grid (Triton kernels that read the bool affinity) ──────────────
_SHAPES = [(2, (3 * 40, 37), 40), (2, (50, 61), 50), (2, (3 * 4, 1), 4), (3, (2 * 20, 17, 23), 20),
           (3, (9, 12, 7), 9), (3, (2 * 6, 2, 3), 6)]


class _highest:
    """Full float32 matmuls for the torch reference (training sets 'high', which allows TF32)."""
    def __enter__(self):
        self.prev = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")

    def __exit__(self, *exc):
        torch.set_float32_matmul_precision(self.prev)


def _first_step_torch(T, aff, steps, ends, starts, d, inds, fact):
    """The t = 0 block of fields._iterate_grid as it was written in torch."""
    seam = FL._make_seam_mask(len(steps), T.shape, steps, ends, starts, T.device) if ends else None
    Tn = FL._pad_and_stack_neighbors(T, steps)
    if seam is not None:
        Tn = torch.where(seam, T.unsqueeze(0), Tn)
    Tn.mul_(aff)
    T_new = FL.eikonal_update_torch(Tn, None, d, inds, fact)
    Tn2 = FL._pad_and_stack_neighbors(T_new, steps)
    if seam is not None:
        Tn2 = torch.where(seam, T_new.unsqueeze(0), Tn2)
    Tn2.mul_(aff)
    return Tn2.mean(dim=0).mul_(aff.any(0).float())


def _gradient_torch(T, aff, steps, ends, starts, inds, fact, monkeypatch):
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "0")
    steps_t = torch.tensor(steps, device=T.device)
    out = FL._gradient_grid(T, aff, steps_t, fact, inds, seam_ends=ends, seam_starts=starts, steps_list=steps)
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "1")
    return out


def _assert_flows_close(got, ref, rel=1e-5, max_deg=1e-3):
    """Components within rel of the largest flow; angle (float64, stable formula) below max_deg wherever the
    flow is not negligible; exactly the same zero vectors."""
    scale = ref.norm(dim=0).max().item()
    assert (got - ref).abs().max().item() <= rel * scale
    g, r = got.double(), ref.double()
    gn, rn = g.norm(dim=0), r.norm(dim=0)
    assert torch.equal(gn == 0, rn == 0)
    sel = rn > 1e-3 * scale
    gu, ru = g[:, sel] / gn[sel], r[:, sel] / rn[sel]
    angle = torch.rad2deg(2 * torch.atan2((gu - ru).norm(dim=0), (gu + ru).norm(dim=0)))
    assert angle.max().item() < max_deg


@pytest.mark.parametrize("nd,shape,L", _SHAPES)
def test_first_step_matches_torch(nd, shape, L):
    T, aff, steps, ends, starts, (d, inds, fact) = _setup(nd, shape, L, seed=2)
    ref = _first_step_torch(T, aff, steps, ends, starts, d, inds, fact)
    assert ET.supported(T, aff, ends, starts) and ET.reads_affinity(aff)
    got, bits = ET.first_step(T, aff, ends, starts)
    assert torch.equal(bits, ET.pack_affinity(aff))
    assert torch.allclose(got, ref, rtol=2e-6, atol=1e-6 * ref.abs().max().item())


@pytest.mark.parametrize("nd,shape,L", _SHAPES)
def test_gradient_matches_torch(nd, shape, L, monkeypatch):
    T, aff, steps, ends, starts, (d, inds, fact) = _setup(nd, shape, L, seed=3)
    with _highest():
        ref = _gradient_torch(T, aff, steps, ends, starts, inds, fact, monkeypatch)
    got = ET.gradient(T, aff, ends, starts)
    assert got.shape == ref.shape
    _assert_flows_close(got, ref)
    # _gradient_grid takes the Triton path by default on this device
    steps_t = torch.tensor(steps, device=T.device)
    assert torch.equal(FL._gradient_grid(T, aff, steps_t, fact, inds, seam_ends=ends, seam_starts=starts,
                                         steps_list=steps), got)


def _rect_labels(nd, side, nsample, seed):
    rng = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(nsample):
        lab = torch.zeros((side,) * nd, dtype=torch.int32)
        for k in range(1, 9):
            lo = torch.randint(0, side - 4, (nd,), generator=rng)
            ext = torch.randint(3, 9, (nd,), generator=rng)
            lab[tuple(slice(int(a), int(a + e)) for a, e in zip(lo, ext))] = k
        out.append(lab.numpy())
    return out


@pytest.mark.parametrize("nd,side,nsample", [(2, 48, 3), (3, 20, 2)])
def test_flows_end_to_end_match_torch(nd, side, nsample, monkeypatch):
    """flows_from_concatenated_gpu (affinity, eikonal solve, gradient) with and without the Triton kernels."""
    import numpy as np
    from omnipose.core import flows as F
    batch = np.stack(_rect_labels(nd, side, nsample, seed=4))
    flat, _, _, shape, dL = F.concatenate_labels(batch, [None] * nsample, nsample, compute_indices=False)
    cl = torch.tensor(flat.reshape(shape).astype(np.int32), device="cuda")
    with _highest():
        monkeypatch.setenv("OMNI_EIKONAL_TRITON", "0")
        monkeypatch.setattr(FL, "_GRID_EPS", -1.0)     # fixed 50 iterations on the torch path too
        _, T0, mu0 = F.flows_from_concatenated_gpu(cl, nsample, dL, nd, links=set(), n_iter=50)
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "1")
    _, T1, mu1 = F.flows_from_concatenated_gpu(cl, nsample, dL, nd, links=set(), n_iter=50)
    assert torch.allclose(T1, T0, rtol=1e-5, atol=1e-5)
    _assert_flows_close(mu1, mu0, rel=2e-5, max_deg=1e-2)


@pytest.mark.parametrize("nd,side", [(2, 48), (3, 20)])
def test_torch_path_stops_early(nd, side, monkeypatch):
    """The torch path keeps Omnipose's early stop (Triton runs all n_iter): with the stop off, the torch
    solve differs from its early-stopped result; with it on, it matches a fixed-count run of the iteration
    count the stop picked."""
    import numpy as np
    from omnipose.core import affinity as A
    _, _, steps, ends, starts, (d, inds, fact) = _setup(nd, (2 * side,) + (side,) * (nd - 1), side, seed=5)
    lab = np.zeros((2 * side,) + (side,) * (nd - 1), np.int32)
    lab[(slice(3, side - 3),) + (slice(3, side - 3),) * (nd - 1)] = 1      # one big square per crop
    lab[(slice(side + 5, 2 * side - 2),) + (slice(2, side - 8),) * (nd - 1)] = 2
    cl = torch.tensor(lab, device="cuda")
    aff = A.compute_affinity_gpu(cl, np.array(steps), seam_ends=ends, seam_starts=starts)
    T0 = aff.any(0).float()
    center = len(steps) // 2
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "0")
    checks = list(range(10, 200, 10))
    runs = {}
    for n in checks + [200]:
        monkeypatch.setattr(FL, "_GRID_EPS", -1.0)
        runs[n] = FL._iterate_grid(T0.clone(), aff, steps, center, d, inds, fact, n, True,
                                   seam_ends=ends, seam_starts=starts)
    monkeypatch.setattr(FL, "_GRID_EPS", 1e-3)
    early = FL._iterate_grid(T0.clone(), aff, steps, center, d, inds, fact, 200, True,
                             seam_ends=ends, seam_starts=starts)
    assert not torch.equal(early, runs[200])
    assert any(torch.equal(early, runs[n]) for n in checks)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_kernels_run_on_the_tensors_device(monkeypatch):
    """Triton launches on the current device; every launch must switch to the tensors' device (cuda:1 here,
    with the current device 0) and give the torch path's result."""
    import numpy as np
    from omnipose.core import affinity as A
    torch.cuda.set_device(0)
    dev = torch.device("cuda:1")
    for nd, shape, L in [(2, (2 * 40, 37), 40), (3, (2 * 12, 13, 11), 12)]:
        T, aff, steps, ends, starts, (d, inds, fact) = _setup(nd, shape, L, seed=6, dev=dev)
        # first_step
        ref = _first_step_torch(T, aff, steps, ends, starts, d, inds, fact)
        got, bits = ET.first_step(T, aff, ends, starts)
        torch.cuda.synchronize(dev)
        assert got.device == dev and torch.cuda.current_device() == 0
        assert torch.allclose(got, ref, rtol=2e-6, atol=1e-6 * ref.abs().max().item())
        # step
        seam = FL._make_seam_mask(len(steps), shape, steps, ends, starts, dev)
        ref = FL._eikonal_step(T, aff, seam, aff.any(0).float(), d, inds, fact, steps)
        got = ET.step(T, ET.pack_affinity(aff), ends, starts)
        assert torch.allclose(got, ref, rtol=1e-5, atol=1e-5)
        # gradient
        with _highest():
            ref = _gradient_torch(T, aff, steps, ends, starts, inds, fact, monkeypatch)
        _assert_flows_close(ET.gradient(T, aff, ends, starts), ref)
        # compute_affinity_gpu and affinity_to_boundary_gpu
        rng = np.random.default_rng(nd)
        cl = torch.tensor(rng.integers(0, 6, shape), dtype=torch.int32, device=dev)
        st = np.array(steps)
        ref = A._compute_affinity_gpu_torch(cl, st, ends, starts, None)
        got, bd = A.compute_affinity_gpu(cl, st, seam_ends=ends, seam_starts=starts, return_boundary=True)
        assert got.device == dev and torch.equal(got, ref)
        csum = ref.sum(0)
        bd_ref = (csum < ref.shape[0] - 1) & (csum > 0) & (cl > 0)
        assert torch.equal(bd, bd_ref) and torch.equal(A.affinity_to_boundary_gpu(ref, cl > 0), bd_ref)
    assert torch.cuda.current_device() == 0
