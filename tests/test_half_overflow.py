"""Mixed-precision training when values inside the network pass 65504, the largest number in half precision.

A long 2D run stopped at epoch 359 of 960 with "Non-finite loss": the values in the last decoder block had grown from 7 to over
60000. Such a step is now repeated in full precision."""
import copy
import os

import pytest
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from omnipose.models import OmniModel  # noqa: E402
from omnipose.models import train as train_mod  # noqa: E402

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def deterministic():
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(prev)


def make_model(dev, amp=True, gain=1.0, fused=False):
    """gain: factor on the last decoder convolution. The batch norm after it takes the factor out again."""
    torch.manual_seed(0)
    m = OmniModel(gpu=False, pretrained_model=False, model_type=None, dim=2, nchan=1, nclasses=4, omni=True)
    m.device = torch.device(dev); m.gpu = dev != "cpu"; m.net.to(dev)
    with torch.no_grad():
        m.net.upsample.up.res_up_0.conv.conv_3.conv[2].weight.mul_(gain)
    m.autocast = amp
    if amp:
        m.scaler = torch.amp.GradScaler(dev, init_scale=1024.0)
    m._set_criterion(); m._set_optimizer(0.01, 0.9, 1e-5, SGD=True, fused=fused)
    return m


def batch(dev, seed=1, size=32):
    g = torch.Generator().manual_seed(seed); r = lambda c=1: torch.rand(2, c, size, size, generator=g)
    noise = torch.nn.functional.avg_pool2d(r(), 9, 1, 4); cell = (noise > noise.mean()).float()
    lbl = torch.cat([cell, cell, cell * 0.1, cell * r() * 5, 1 + cell, (r(2) - 0.5) * cell], 1)
    return (cell + 0.1 * r()).to(dev), lbl.to(dev)


def state(m):
    momentum = [v["momentum_buffer"] for v in m.optimizer.state.values()]
    return [t.detach().float().cpu().clone() for t in [*m.net.state_dict().values(), *momentum]]


same = lambda a, b: len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b))
HUGE = 1e6


@pytest.mark.parametrize("dev", DEVICES)
def test_an_overflowing_step_is_repeated_in_full_precision(dev, caplog):
    half, full = make_model(dev, gain=HUGE), make_model(dev, amp=False, gain=HUGE)
    x, lbl = batch(dev)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
        assert not torch.isfinite(half.net.eval()(x)[0]).all()             # this network does overflow
    for i in range(3):
        a, b = (train_mod._train_step(m, x, lbl) for m in (half, full))
        assert torch.isfinite(a) and torch.equal(a, b)
    assert same(state(half), state(full))                                  # weights, running statistics, and momentum
    assert all(torch.isfinite(t).all() for t in state(half))
    assert half._overflows == 3 and half.autocast and half.scaler.get_scale() == 1024.0


@pytest.mark.parametrize("dev", DEVICES)
def test_ordinary_steps_are_not_repeated(dev):
    m = make_model(dev); x, lbl = batch(dev); before = state(m)
    m._overflows = 0
    assert torch.isfinite(train_mod._train_step(m, x, lbl))
    assert m._overflows == 0 and not same(before, state(m)[:len(before)])


def test_a_loss_that_is_bad_in_full_precision_still_stops_training():
    m = make_model("cpu"); x, lbl = batch("cpu"); x[0, 0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        train_mod._train_step(m, x, lbl)
    assert m.autocast


def test_without_memory_for_full_precision_the_step_is_skipped(monkeypatch):
    m = make_model("cpu", gain=HUGE); x, lbl = batch("cpu"); before = state(m); step = train_mod._eager_step

    def no_memory(self, *a, **k):
        if not self.autocast:
            raise torch.OutOfMemoryError("full")
        return step(self, *a, **k)
    monkeypatch.setattr(train_mod, "_eager_step", no_memory)
    monkeypatch.setattr(train_mod, "_MAX_SKIPPED_IN_A_ROW", 3)
    assert train_mod._train_step(m, x, lbl) is None and train_mod._train_step(m, x, lbl) is None
    assert same(before, state(m)) and m.autocast
    with pytest.raises(RuntimeError, match="do_autocast=False"):
        train_mod._train_step(m, x, lbl)


@needs_cuda
@pytest.mark.parametrize("fused", [False, True])
def test_overflow_inside_a_captured_step(fused):
    """With fused SGD, the update is in the CUDA graph too, and must be skipped there before the repeat."""
    m = make_model("cuda", fused=fused); m.cuda_graph = True; m._graphed_steps = train_mod._GraphedStep(m)
    x, lbl = batch("cuda"); m._overflows = 0
    for _ in range(5):
        train_mod._train_step(m, x, lbl)
    assert len(m._graphed_steps.graphs) == 1 and m._overflows == 0
    scale = m.scaler.get_scale(); full = make_model("cuda", amp=False, fused=fused)
    with torch.no_grad():
        m.net.upsample.up.res_up_0.conv.conv_3.conv[2].weight.mul_(HUGE)
    full.net.load_state_dict(m.net.state_dict()); full.optimizer.load_state_dict(copy.deepcopy(m.optimizer.state_dict()))
    for _ in range(2):
        a, b = (train_mod._train_step(k, x, lbl) for k in (m, full))
        assert torch.equal(a, b)
    assert m._overflows == 2 and same(state(m), state(full)) and m.scaler.get_scale() == scale
    with torch.no_grad():
        m.net.upsample.up.res_up_0.conv.conv_3.conv[2].weight.div_(HUGE)
    assert torch.isfinite(train_mod._train_step(m, x, lbl)) and m._overflows == 2      # and the captured step goes on


@pytest.mark.parametrize("dev", DEVICES)
def test_training_goes_on_after_overflows(dev, monkeypatch, tmp_path):
    """The whole trainer, in mixed precision, from a network that overflows."""
    import numpy as np
    m = make_model(dev, gain=HUGE); yy, xx = np.mgrid[:64, :64]
    lab = ((yy - 20) ** 2 + (xx - 20) ** 2 < 120).astype(np.int32) + 2 * ((yy - 45) ** 2 + (xx - 42) ** 2 < 150)
    imgs = [(lab > 0).astype(np.float32) + 0.1 * np.random.default_rng(i).random(lab.shape, np.float32) for i in range(4)]
    m.train(imgs, [lab.copy() for _ in imgs], [None] * 4, channels=None, normalize=True, save_path=None, learning_rate=0.01, n_epochs=3, batch_size=2,
            num_workers=0, min_train_masks=0, tyx=(48, 48), do_autocast=True, compile=False)
    assert m._overflows > 0 and np.isfinite(m.loss_history["train_loss"]).all() and all(torch.isfinite(t).all() for t in state(m))


def _one_rank(rank, port, out, backend, graphed):
    """Two processes train together. In half precision, only the second one overflows, at two of the steps."""
    import torch.distributed as dist
    dev = "cpu" if backend == "gloo" else f"cuda:{rank}"
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    res = {}
    for amp in (True, False):
        m = make_model(dev.split(":")[0] if backend == "gloo" else dev, amp=amp, fused=graphed); m._overflows = 0
        flag = torch.zeros((), device=dev)                                 # a tensor, so that a captured step reads it too
        last = m.net.upsample.up.res_up_0.conv.conv_3.conv[2]
        last.register_forward_hook(lambda mod, i, o: o * torch.where(flag > 0, float("inf"), 1.0).to(o.dtype) if m.autocast else o)
        m.net = torch.nn.parallel.DistributedDataParallel(m.net, device_ids=None if backend == "gloo" else [rank])
        m.cuda_graph = graphed; m._graphed_steps = train_mod._GraphedStep(m) if graphed else None
        if graphed:
            m._graphed_steps.warmup = train_mod._GraphedStep.DDP_WARMUP
        n = 16 if graphed else 4
        for i in range(n):
            flag.fill_(float(rank == 1 and i in (n - 3, n - 2)))
            loss = train_mod._train_step(m, *batch(dev, seed=10 * i + rank))
            assert torch.isfinite(loss)
        res[amp] = dict(state=state(m), overflows=m._overflows, scale=m.scaler.get_scale() if amp else None, graphs=len(m._graphed_steps.graphs) if graphed else 0)
    torch.save(res, f"{out}/{rank}.pt")
    dist.barrier(); dist.destroy_process_group()


def _two_ranks(out, backend, graphed):
    from omnipose.models.train import _free_port
    torch.multiprocessing.spawn(_one_rank, args=(_free_port(), str(out), backend, graphed), nprocs=2)
    a, b = (torch.load(f"{out}/{r}.pt") for r in (0, 1))
    assert a[True]["overflows"] == b[True]["overflows"] == 2                # both repeated the same two steps
    assert a[True]["scale"] == b[True]["scale"] and a[True]["graphs"] == b[True]["graphs"] == int(graphed)
    weights = lambda r: [t for (k, _), t in zip(make_model("cpu").net.state_dict().items(), r["state"]) if "running" not in k]
    assert same(weights(a[True]), weights(b[True])) and all(torch.isfinite(t).all() for t in a[True]["state"] + b[True]["state"])
    far = max(float((u - v).abs().max()) for u, v in zip(weights(a[True]), weights(a[False])))
    assert far < 0.01                                                      # close to training in full precision throughout


@pytest.mark.skipif(os.name == "nt", reason="two processes with gloo are not checked on Windows")
def test_all_processes_repeat_a_step_that_overflowed_on_one(tmp_path):
    _two_ranks(tmp_path, "gloo", False)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs 2 NVIDIA GPUs")
@pytest.mark.parametrize("graphed", [False, True])
def test_all_gpus_repeat_a_step_that_overflowed_on_one(tmp_path, graphed):
    _two_ranks(tmp_path, "nccl", graphed)
