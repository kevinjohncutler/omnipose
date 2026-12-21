"""concatenate_labels_to_device must give exactly what concatenate_labels + astype(np.int32) + upload gives:
same int32 labels (background kept, per-crop shifts, int32 wrap) and the same links set."""
import zlib

import numpy as np
import pytest
import torch

from omnipose.core.flows import concatenate_labels, concatenate_labels_to_device

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
DEV = torch.device('cuda')


def _reference(masks, links):
    n = len(masks)
    lnks = list(links) if links is not None else [None] * n
    r = concatenate_labels(masks, lnks, n, compute_indices=False)
    return r.flat.reshape(r.shape).astype(np.int32), r.links, r.dL


def _check(masks, links=None):
    ref, ref_links, ref_dL = _reference(masks, links)
    got, got_links, n, dL = concatenate_labels_to_device(masks, links, DEV)
    assert got.device.type == 'cuda' and got.dtype == torch.int32
    assert n == len(masks) and dL == ref_dL
    assert tuple(got.shape) == ref.shape
    np.testing.assert_array_equal(got.cpu().numpy(), ref)
    assert got_links == ref_links
    return got


def _blobs(rng, shape, ncell, fg=0.5, dtype=np.int32, maxlab=None):
    """Voronoi-ish labels: each pixel takes a random seed's label, background where the noise is high."""
    seeds = rng.integers(0, np.array(shape), size=(ncell, len(shape)))
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing='ij'), -1).reshape(-1, len(shape))
    d = ((grid[:, None, :] - seeds[None]) ** 2).sum(-1)
    lab = d.argmin(1) + 1
    lab[rng.random(lab.size) > fg] = 0
    lab = lab.reshape(shape)
    if maxlab is not None:              # spread labels up to maxlab, keeping 0 as background
        perm = rng.choice(np.arange(1, maxlab + 1), size=ncell, replace=False)
        lab = np.where(lab > 0, perm[np.maximum(lab - 1, 0)], 0)
    return lab.astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.int64, np.uint16, np.uint8, np.int16, np.uint32])
@pytest.mark.parametrize("dims", [(8, (32, 40)), (4, (12, 16, 10))])
def test_random_batches(dtype, dims):
    n, shape = dims
    rng = np.random.default_rng(zlib.crc32(f"{np.dtype(dtype).str}{n}".encode()))
    for _ in range(3):
        masks = np.stack([_blobs(rng, shape, int(rng.integers(1, 40)), dtype=dtype) for _ in range(n)])
        _check(masks)


def test_empty_crops():
    rng = np.random.default_rng(1)
    masks = np.stack([_blobs(rng, (24, 24), 10) for _ in range(6)])
    masks[0] = 0
    masks[3] = 0
    masks[5] = 0
    _check(masks)
    _check(np.zeros((5, 16, 16), np.float32))        # all empty


def test_large_label_values():
    rng = np.random.default_rng(2)
    _check(np.stack([_blobs(rng, (20, 20), 30, maxlab=2**20) for _ in range(8)]))
    # float labels near 2^24 (exact in float32), as the augmentation produces them
    _check(np.stack([_blobs(rng, (20, 20), 30, dtype=np.float32, maxlab=2**24 - 1) for _ in range(4)]))
    # shifts that overflow int32: both routes wrap the same way
    big = np.stack([_blobs(rng, (16, 16), 12, dtype=np.int64, maxlab=2**30) for _ in range(6)])
    _check(big)
    # uint16 labels above int16 range
    _check(np.stack([_blobs(rng, (16, 16), 12, dtype=np.uint16, maxlab=65535) for _ in range(5)]))


def test_negative_and_fractional_float_labels():
    """Float crops truncate toward zero before the shift, exactly like astype(np.int64)."""
    rng = np.random.default_rng(3)
    masks = np.stack([_blobs(rng, (16, 16), 10, dtype=np.float32) for _ in range(4)])
    masks += rng.choice([0.0, 0.3, 0.9], size=masks.shape).astype(np.float32) * (masks > 0)
    masks[1, 0, :4] = [-0.7, -1.0, 0.5, -3.2]
    _check(masks)


def test_links():
    rng = np.random.default_rng(4)
    n = 6
    masks = np.stack([_blobs(rng, (24, 24), 15) for _ in range(n)])
    links = []
    for i in range(n):
        if i in (1, 4):
            links.append(None)
        elif i == 2:
            links.append([])
        else:
            labs = np.unique(masks[i])[1:]
            pairs = rng.choice(labs, size=(4, 2))
            links.append([tuple(p) for p in pairs] + [(int(labs[0]), int(labs[-1]))])
    got = _check(masks, links)
    assert len(concatenate_labels_to_device(masks, links, DEV)[1]) > 0
    _check(masks, None)
    _check(masks, [None] * n)
    with pytest.raises(ValueError):
        concatenate_labels_to_device(masks, links[:-1], DEV)
    assert got.is_contiguous()


def test_tensor_input_and_list_input():
    rng = np.random.default_rng(5)
    masks = np.stack([_blobs(rng, (16, 16), 8, dtype=np.float32) for _ in range(4)])
    ref, _, _ = _reference(masks, None)
    got = concatenate_labels_to_device(torch.from_numpy(masks).to(DEV), None, DEV)[0]
    np.testing.assert_array_equal(got.cpu().numpy(), ref)
    got = concatenate_labels_to_device(list(masks), None, DEV)[0]
    np.testing.assert_array_equal(got.cpu().numpy(), ref)


def test_masks_to_flows_batch_gpu_path_matches_reference_labels():
    from omnipose.core.flows import masks_to_flows_batch
    rng = np.random.default_rng(6)
    masks = np.stack([_blobs(rng, (32, 32), 12, dtype=np.float32) for _ in range(4)])
    out = masks_to_flows_batch(masks, device=DEV, dim=2)
    ref, ref_links, _ = _reference(masks, None)
    assert out.labels.dtype == torch.int32
    np.testing.assert_array_equal(out.labels.cpu().numpy(), ref)
    assert out.links == ref_links
    assert len(out.slices) == 4 and out.slices[1][0] == slice(32, 64)
