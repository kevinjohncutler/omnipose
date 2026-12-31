"""Multi-GPU training (train(..., gpus=N), DistributedDataParallel, one process per GPU).

CPU: the batch sampler's per-rank shards are disjoint, cover every image of an epoch once, and match the
batches of a single process with the total batch size. CUDA (2+ GPUs): a short 2-GPU run completes, the
ranks hold identical parameters afterwards, and the result is close to 1-GPU training with the same
total batch."""
import os

import numpy as np
import pytest
import torch

from omnipose.data.sampler import CyclingRandomBatchSampler


def _epochs(sampler):
    """Batches of the sampler grouped by epoch."""
    it = iter(sampler)
    return [[next(it) for _ in range(len(sampler))] for _ in range(sampler.n_epochs)]


@pytest.mark.parametrize("nimg,batch,world", [(16, 2, 2), (17, 2, 2), (10, 3, 2), (9, 2, 4), (5, 4, 3)])
def test_shards_disjoint_and_complete(nimg, batch, world):
    data = list(range(nimg))
    single = CyclingRandomBatchSampler(data, batch_size=batch * world, n_epochs=3)
    ranks = [CyclingRandomBatchSampler(data, batch_size=batch, n_epochs=3, rank=r, world_size=world)
             for r in range(world)]
    lens = {len(s) for s in ranks}
    assert lens == {-(-nimg // (batch * world))}       # every rank runs the same number of steps
    per_rank = [_epochs(s) for s in ranks]
    ref = _epochs(single)
    for e in range(3):
        epoch_inds = ref[e]
        regular = []                                    # each rank's non-fill indices, step by step
        for k in range(len(ranks[0])):
            step = [per_rank[r][e][k] for r in range(world)]
            assert all(len(b) == batch for b in step)  # always full batches (the collectives need it)
            flat_single = epoch_inds[k]
            # the regular (non-fill) part of each rank's batch is its block of the single-process batch
            for r in range(world):
                block = flat_single[r * batch:(r + 1) * batch]
                assert step[r][:len(block)] == block
                regular += block
        # disjoint across ranks and complete: the epoch's images, each exactly once
        assert sorted(regular) == sorted(single._inds_all[e * nimg:(e + 1) * nimg].tolist())
        assert sorted(regular) == list(range(nimg))


def test_world_size_one_unchanged():
    data = list(range(11))
    a = _epochs(CyclingRandomBatchSampler(data, batch_size=4, n_epochs=2))
    b = _epochs(CyclingRandomBatchSampler(data, batch_size=4, n_epochs=2, rank=0, world_size=1))
    assert a == b and len(a[0][-1]) == 3              # the short last batch stays short without full_batches


def test_shards_deterministic():
    data = list(range(13))
    s1 = _epochs(CyclingRandomBatchSampler(data, batch_size=2, n_epochs=2, rank=1, world_size=3))
    s2 = _epochs(CyclingRandomBatchSampler(data, batch_size=2, n_epochs=2, rank=1, world_size=3))
    assert s1 == s2


def test_resolve_gpus_cpu_model_falls_back():
    from omnipose.models import train as train_mod

    class M:
        device = torch.device("cpu")
    assert train_mod._resolve_gpus(M(), None) is None
    assert train_mod._resolve_gpus(M(), 2) is None    # warns, trains in one process


def test_parse_gpus():
    from omnipose.cli.runner import parse_gpus
    assert parse_gpus(None) is None and parse_gpus("") is None
    assert parse_gpus("2") == 2
    assert parse_gpus("0,1") == [0, 1]


# ------------------------------------------------------------------------------------------------------ #
# CUDA: real 2-GPU training
# ------------------------------------------------------------------------------------------------------ #

two_gpus = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2
                              or not torch.distributed.is_nccl_available(), reason="needs 2 NVIDIA GPUs + NCCL")


def _synthetic(n=16, size=96, seed=0):
    """Images of bright rectangles and their label masks."""
    rng = np.random.default_rng(seed)
    imgs, lbls = [], []
    for _ in range(n):
        lbl = np.zeros((size, size), np.int32)
        k = 0
        for _ in range(12):
            h, w = rng.integers(6, 16, 2)
            y, x = rng.integers(0, size - h), rng.integers(0, size - w)
            if lbl[y:y + h, x:x + w].any():
                continue
            k += 1
            lbl[y:y + h, x:x + w] = k
        img = (lbl > 0).astype(np.float32) + 0.2 * rng.standard_normal((size, size)).astype(np.float32)
        imgs.append(img[None])
        lbls.append(lbl)
    return imgs, lbls


def _run(gpus, batch, cuda_graph, epochs=6):
    from omnipose.models import OmniModel
    torch.manual_seed(0)
    model = OmniModel(gpu=True, device=torch.device("cuda", 0), pretrained_model=False, model_type=None,
                      net_avg=False, use_torch=True, dim=2, nchan=1, nclasses=4, omni=True, logits=True)
    w0 = torch.cat([p.detach().reshape(-1).cpu() for p in model.net.parameters()])
    imgs, lbls = _synthetic()
    model.train(imgs, lbls, [None] * len(imgs), channels=None, channel_axis=0, normalize=True, save_path=None,
                learning_rate=[0.05] * epochs, n_epochs=epochs, batch_size=batch, num_workers=0, min_train_masks=0,
                SGD=True, do_rescale=False, tyx=(64, 64), symmetry_weight=1.0, cuda_graph=cuda_graph, gpus=gpus)
    w1 = torch.cat([p.detach().reshape(-1).cpu() for p in model.net.parameters()])
    return model, w0, w1


@two_gpus
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_two_gpu_training_in_sync_and_close_to_one_gpu(cuda_graph):
    m2, w0, w2 = _run(gpus=2, batch=2, cuda_graph=cuda_graph)
    assert m2.device == torch.device("cuda", 0)                  # the caller's model, back on its device
    assert not isinstance(m2.net, torch.nn.parallel.DistributedDataParallel)
    assert next(m2.net.parameters()).device == torch.device("cuda", 0)
    assert m2.ddp_param_drift == 0.0                              # ranks identical after training
    assert len(m2.loss_history["epoch"]) == 6
    m1, w0b, w1 = _run(gpus=1, batch=4, cuda_graph=cuda_graph)
    assert torch.equal(w0, w0b)
    d1, d2 = w1 - w0, w2 - w0
    cos = float(torch.nn.functional.cosine_similarity(d1, d2, dim=0))
    rel = abs(m2.loss_history["epoch_loss"][-1] - m1.loss_history["epoch_loss"][-1]) / m1.loss_history["epoch_loss"][-1]
    print(f"cuda_graph={cuda_graph}: update cosine {cos:.3f}, losses 1 GPU "
          f"{np.round(m1.loss_history['epoch_loss'], 4)} vs 2 GPUs {np.round(m2.loss_history['epoch_loss'], 4)}")
    # same total batch and images per step; the augmentation streams and per-GPU BatchNorm statistics differ,
    # so the comparison is on the loss curve (measured: within 4% at every epoch), not bit-exact
    l1, l2 = np.asarray(m1.loss_history["epoch_loss"]), np.asarray(m2.loss_history["epoch_loss"])
    assert rel < 0.1 and np.all(np.abs(l1 - l2) / l1 < 0.1)
    assert l2[-1] < 0.85 * l2[0]                                   # and it trains


@two_gpus
def test_two_gpu_eager_allreduce_graph(monkeypatch):
    monkeypatch.setenv("OMNIPOSE_DDP_GRAPH", "eager_allreduce")
    m2, _, _ = _run(gpus=2, batch=2, cuda_graph=True, epochs=4)   # 16 steps: capture after 11
    assert m2.ddp_param_drift == 0.0
