"""eval(return_net_output=True) / eval(net_output=...): a mask-threshold sweep runs the network once and
gets the masks of separate full calls, bit for bit. Plus the device graph labeling used by compute_masks."""
import numpy as np
import pytest
import torch

from omnipose.models import OmniModel
from omnipose import utils
from omnipose.core.affinity import affinity_to_masks, affinity_to_masks_torch, get_neighbors_torch

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(dim):
    torch.manual_seed(0)
    return OmniModel(gpu=torch.cuda.is_available(), pretrained_model=False, model_type=None, net_avg=False,
                     dim=dim, nchan=1, nclasses=2, omni=True)


@pytest.mark.parametrize("dim,affinity", [(2, False), (2, True), (3, True)])
def test_threshold_sweep_reuses_network_output(dim, affinity):
    model = _model(dim)
    rng = np.random.default_rng(0)
    shape = (24, 40, 40) if dim == 3 else (96, 96)
    imgs = [rng.random(shape).astype(np.float32) for _ in range(2)]
    kw = dict(channels=None, omni=True, flow_threshold=0.0, tile=False, show_progress=False,
              affinity_seg=affinity, cluster=affinity, niter=None)
    calls = []
    run_network = model.run_network
    model.run_network = lambda *a, **k: (calls.append(1), run_network(*a, **k))[1]

    first = model.eval(imgs, mask_threshold=-1.0, return_net_output=True, **kw)
    masks, flows = first                      # still unpacks as two fields
    assert len(first.net_output) == len(imgs) and len(calls) == len(imgs)
    for mt in (-1.0, -3.0, 0.5):
        n0 = len(calls)
        reused = model.eval(imgs, mask_threshold=mt, net_output=first.net_output, **kw)
        assert len(calls) == n0                # no network
        fresh = model.eval(imgs, mask_threshold=mt, **kw)
        for a, b in zip(reused.masks, fresh.masks):
            assert np.array_equal(np.asarray(a), np.asarray(b))
        for fa, fb in zip(reused.flows, fresh.flows):
            assert np.array_equal(fa.dP, fb.dP) and np.array_equal(fa.dist, fb.dist)
    # host copies work too (arch_suite keeps them on the CPU between thresholds)
    host = first.net_output
    host[:] = [t.cpu() for t in host]
    again = model.eval(imgs, mask_threshold=-1.0, net_output=host, **kw)
    for a, b in zip(again.masks, first.masks):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_net_output_length_must_match():
    model = _model(2)
    img = np.zeros((32, 32), np.float32)
    r = model.eval([img], return_net_output=True, show_progress=False)
    with pytest.raises(ValueError):
        model.eval([img, img], net_output=r.net_output, show_progress=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_graph_labels_match_union_find(device, dim):
    """Same labels (same numbers, singletons and dropped pixels included) as the numba union-find path."""
    rng = np.random.default_rng(dim)
    shape = (12, 14, 16)[:dim] if dim == 3 else (30, 34)
    pad = 1
    steps, inds = utils.kernel_setup(dim)[:2]
    for p_fg, p_edge in ((0.6, 0.5), (0.9, 0.8), (0.3, 0.95)):
        fg = np.zeros(shape, bool)
        fg[tuple(slice(pad, -pad) for _ in shape)] = rng.random([s - 2 * pad for s in shape]) < p_fg
        coords = np.array(np.nonzero(fg)).astype(np.int32)
        npix = coords.shape[1]
        neighbors = utils.get_neighbors(tuple(coords), steps, dim, shape, pad=pad)
        ind = -np.ones(shape, int)
        ind[tuple(coords)] = np.arange(npix)
        neigh_inds = ind[tuple(neighbors)]
        aff = rng.random((len(steps), npix)) < p_edge
        ref = affinity_to_masks(aff, neigh_inds, fg, coords)

        ct = torch.as_tensor(coords, dtype=torch.long, device=device)
        nt = get_neighbors_torch(ct, steps, shape, pad=pad)
        assert np.array_equal(nt.cpu().numpy(), neighbors)
        got = affinity_to_masks_torch(torch.as_tensor(aff, device=device),
                                      torch.as_tensor(neigh_inds, device=device), ct, shape)
        assert got.dtype == torch.long
        assert np.array_equal(got.cpu().numpy(), ref)
