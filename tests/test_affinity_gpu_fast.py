"""The Triton affinity / boundary kernels (core/affinity_triton.py) against the torch code they replace.

Every comparison is exact (boolean tensors, torch.equal). CUDA only.
"""
import itertools

import numpy as np
import pytest
import torch

from omnipose.core import affinity as A
from omnipose.core import affinity_triton as AT

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and AT.available() and torch.version.hip is None),
    reason="needs an NVIDIA GPU and Triton")

DEV = torch.device("cuda")


def steps_for(nd):
    return np.array(list(itertools.product((-1, 0, 1), repeat=nd)))


def regular_seams(n0, L):
    return [i * L - 1 for i in range(1, n0 // L)], [i * L for i in range(1, n0 // L)]


def blob_labels(shape, n, rng, bg=0.3):
    """Piecewise-constant labels: nearest of n random seeds, some set to background."""
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    pts = np.stack([g.ravel() for g in grids], 1).astype(np.float32)
    seeds = rng.uniform(0, 1, (n, len(shape))) * np.array(shape)
    d = ((pts[:, None, :] - seeds[None]) ** 2).sum(-1)
    lab = d.argmin(1).reshape(shape) + 1
    drop = rng.random(n + 1) < bg
    drop[0] = True
    lab[drop[lab]] = 0
    return lab


def check(cl, seam_ends=(), seam_starts=(), links=None, fast_expected=True):
    steps = steps_for(cl.dim())
    assert AT.affinity_supported(cl, steps) == fast_expected
    ref = A._compute_affinity_gpu_torch(cl, steps, seam_ends, seam_starts, links)
    new = A.compute_affinity_gpu(cl, steps, seam_ends=seam_ends, seam_starts=seam_starts, links=links)
    assert new.dtype == torch.bool and new.shape == ref.shape
    assert torch.equal(new, ref), f"{int((new != ref).sum())} of {ref.numel()} entries differ"
    new2, bd = A.compute_affinity_gpu(cl, steps, seam_ends=seam_ends, seam_starts=seam_starts, links=links,
                                      return_boundary=True)
    nsteps = ref.shape[0]
    csum = ref.sum(0)
    bd_ref = (csum < nsteps - 1) & (csum > 0) & (cl > 0)
    assert torch.equal(new2, ref) and torch.equal(bd, bd_ref)
    assert torch.equal(A.affinity_to_boundary_gpu(ref, cl > 0), bd_ref)
    return ref


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(64, 48), (37, 23), (1, 50), (50, 1), (2, 2), (24, 20, 16), (13, 9, 17),
                                   (1, 7, 5), (6, 1, 9), (5, 8, 1)])
def test_random_no_seams(shape, dtype):
    rng = np.random.default_rng(hash(shape) % 2 ** 32)
    lab = blob_labels(shape, max(2, int(np.prod(shape)) // 40), rng)
    check(torch.tensor(lab, dtype=dtype, device=DEV))
    # salt-and-pepper: every pixel its own neighbor problem
    check(torch.tensor(rng.integers(0, 4, shape), dtype=dtype, device=DEV))


@pytest.mark.parametrize("nd,L,n", [(2, 16, 4), (2, 1, 9), (2, 7, 3), (3, 8, 4), (3, 1, 5), (3, 5, 3)])
def test_regular_seams(nd, L, n):
    rng = np.random.default_rng(nd * 100 + L)
    shape = (L * n,) + ((19, 11) if nd == 3 else (29,))
    lab = blob_labels(shape, max(2, int(np.prod(shape)) // 30), rng)
    se, ss = regular_seams(shape[0], L)
    assert AT.seam_spec(shape[0], se, ss)[0] == "regular"
    cl = torch.tensor(lab, dtype=torch.int32, device=DEV)
    check(cl, se, ss)
    check(cl, tuple(se), tuple(ss))


@pytest.mark.parametrize("nd", [2, 3])
def test_irregular_seams(nd):
    rng = np.random.default_rng(7 + nd)
    shape = (23,) + ((9, 12) if nd == 3 else (31,))
    cl = torch.tensor(blob_labels(shape, 40, rng), dtype=torch.int64, device=DEV)
    cases = [
        ([4, 10], [5, 11]),            # uneven tiles
        ([5], []),                     # only ends
        ([], [3, 17]),                 # only starts
        ([0, 22], [0, 22]),            # first / last rows
        ([-1, -5], [-23, 4]),          # negative indices (torch wraps them)
        ([3, 3, 3], [8, 8]),           # duplicates
        ([6, 13], [2, 19]),            # ends and starts unrelated
        (list(range(23)), list(range(23))),
    ]
    for se, ss in cases:
        assert AT.seam_spec(shape[0], se, ss)[0] in ("flags", "regular")
        check(cl, se, ss)


def test_out_of_range_seam_falls_back_and_raises_like_torch():
    cl = torch.ones((8, 8), dtype=torch.int32, device=DEV)
    assert AT.seam_spec(8, [8], [])[0] is None
    with pytest.raises(IndexError):
        A._compute_affinity_gpu_torch(cl, steps_for(2), [8], [])
    with pytest.raises(IndexError):
        A.compute_affinity_gpu(cl, steps_for(2), seam_ends=[8])


@pytest.mark.parametrize("nd", [2, 3])
def test_float32_rounding_of_large_labels(nd):
    """The torch code reads neighbor labels through float32: above 2^24 neighbors round, so a voxel can
    disagree with an identically labeled neighbor (and agree with a different one). The kernel must too."""
    rng = np.random.default_rng(11)
    shape = (16, 12, 10) if nd == 3 else (40, 30)
    base = blob_labels(shape, 30, rng, bg=0.2)
    for offset in (2 ** 24 - 3, 2 ** 24, 2 ** 25 + 1, 2 ** 31 - 40, 2 ** 40 + 7):
        lab = np.where(base > 0, base + offset, 0)
        # neighboring labels differ by small amounts, so float32 rounding merges or splits them
        for dtype in (torch.int64,) + ((torch.int32,) if offset + 40 < 2 ** 31 else ()):
            cl = torch.tensor(lab, dtype=dtype, device=DEV)
            check(cl)
            se, ss = regular_seams(shape[0], 4 if nd == 3 else 8)
            check(cl, se, ss)
            check(cl, [1, 7], [3])
    # the rounding matters: a constant 2^24+1 volume is NOT self-affine away from seams
    cl = torch.full(shape, 2 ** 24 + 1, dtype=torch.int64, device=DEV)
    ref = check(cl)
    assert not ref.any()
    se, ss = regular_seams(shape[0], 4 if nd == 3 else 8)
    ref = check(cl, se, ss)
    assert ref.any()


@pytest.mark.parametrize("nd", [2, 3])
def test_negative_labels(nd):
    rng = np.random.default_rng(3)
    shape = (14, 10, 8) if nd == 3 else (30, 22)
    lab = blob_labels(shape, 25, rng) - 5
    cl = torch.tensor(lab, dtype=torch.int32, device=DEV)
    check(cl)
    check(cl, [6], [7])


@pytest.mark.parametrize("nd", [2, 3])
def test_links(nd):
    rng = np.random.default_rng(21 + nd)
    shape = (24, 12, 10) if nd == 3 else (48, 40)
    lab = blob_labels(shape, 60, rng)
    cl = torch.tensor(lab, dtype=torch.int32, device=DEV)
    m = int(lab.max())
    se, ss = regular_seams(shape[0], 8)
    link_sets = [
        {(1, 2), (3, 4), (2, 5)},
        {(a, b) for a, b in rng.integers(1, m + 1, (40, 2))},
        {(k, k) for k in range(1, m + 1)},                 # self links
        {(0, 3), (5, 0)},                                  # links to background
        {(1, m + 5), (m + 1, m + 2), (2, 3)},              # pairs beyond max_label are dropped
        [(1, 2), (2, 1), (1, 2)],                          # list with duplicates
    ]
    for links in link_sets:
        check(cl, links=links)
        check(cl, se, ss, links=links)
        check(cl, [3, 10], [11, -2], links=links)
    # empty links take the no-link path
    check(cl, se, ss, links=set())
    check(cl, se, ss, links=[])


def test_links_outside_float_range_fall_back():
    rng = np.random.default_rng(5)
    lab = blob_labels((20, 20), 12, rng)
    cl = torch.tensor(np.where(lab > 0, lab - 3, 0), dtype=torch.int64, device=DEV)   # negative labels
    check(cl, links={(1, 2)})


def test_noncontiguous_input():
    rng = np.random.default_rng(9)
    lab = torch.tensor(blob_labels((20, 30, 16), 50, rng), dtype=torch.int32, device=DEV)
    for cl in (lab.transpose(0, 2), lab[:, ::2], lab.flip(0)[2:]):
        check(cl)
        check(cl, [4], [5], links={(1, 2)})


def test_unsupported_inputs_use_torch():
    cl = torch.tensor([[0, 1, 1], [2, 2, 0]], dtype=torch.int16, device=DEV)
    check(cl, fast_expected=False)
    cl = torch.tensor([[0, 1, 1], [2, 2, 0]], dtype=torch.int32, device=DEV)
    steps = steps_for(2)[::-1].copy()                      # non-standard step order
    assert not AT.affinity_supported(cl, steps)
    assert torch.equal(A.compute_affinity_gpu(cl, steps), A._compute_affinity_gpu_torch(cl, steps))


@pytest.mark.parametrize("nsteps,shape", [(9, (31, 17)), (27, (9, 10, 11)), (5, (40,)), (27, (1, 1, 1))])
def test_boundary_on_arbitrary_affinity(nsteps, shape):
    g = torch.Generator(device=DEV).manual_seed(nsteps)
    for p in (0.02, 0.5, 0.97):
        aff = torch.rand((nsteps,) + shape, generator=g, device=DEV) < p
        fg = torch.rand(shape, generator=g, device=DEV) < 0.7
        assert AT.boundary_supported(aff, fg)
        csum = aff.sum(0)
        ref = (csum < nsteps - 1) & (csum > 0) & fg
        assert torch.equal(A.affinity_to_boundary_gpu(aff, fg), ref)


def test_cuda_graph_capture():
    """No host syncs on the regular-seam, no-link path: capturable and replayable."""
    rng = np.random.default_rng(1)
    shape = (64, 20, 20)
    se, ss = regular_seams(64, 16)
    steps = steps_for(3)
    cl = torch.tensor(blob_labels(shape, 80, rng), dtype=torch.int32, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        A.compute_affinity_gpu(cl, steps, seam_ends=se, seam_starts=ss, links=set())
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out, bd = A.compute_affinity_gpu(cl, steps, seam_ends=se, seam_starts=ss, links=set(),
                                         return_boundary=True)
    cl.copy_(torch.tensor(blob_labels(shape, 50, np.random.default_rng(2)), dtype=torch.int32, device=DEV))
    g.replay()
    ref = A._compute_affinity_gpu_torch(cl, steps, se, ss, set())
    assert torch.equal(out, ref)
    assert torch.equal(bd, (ref.sum(0) < 26) & (ref.sum(0) > 0) & (cl > 0))


def test_flows_from_concatenated_gpu_unchanged(monkeypatch):
    """End to end: flow labels with the fast affinity equal those with the torch affinity."""
    from omnipose.core import flows as F
    monkeypatch.setenv("OMNI_EIKONAL_TRITON", "0")   # isolate the affinity change from the eikonal kernels
    rng = np.random.default_rng(4)
    batch = np.stack([blob_labels((32, 32, 32), 30, rng) for _ in range(3)])
    flat, _, _, shape, dL = F.concatenate_labels(batch, [None] * 3, 3, compute_indices=False)
    cl = torch.tensor(flat.reshape(shape).astype(np.int32), device=DEV)
    with torch.no_grad():
        fast = F.flows_from_concatenated_gpu(cl, 3, dL, 3, links=set(), n_iter=20)
        monkeypatch.setenv("OMNI_AFFINITY_FAST", "0")
        slow = F.flows_from_concatenated_gpu(cl, 3, dL, 3, links=set(), n_iter=20)
    for a, b in zip(fast, slow):
        assert torch.equal(a, b)
