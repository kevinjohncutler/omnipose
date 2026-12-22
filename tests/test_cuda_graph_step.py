"""The training step as a CUDA graph (train(..., cuda_graph=True)): the same training as the eager step,
one graph per input shape, and eager fallbacks. Needs an NVIDIA GPU."""
import os

import pytest
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from omnipose.models import OmniModel  # noqa: E402
from omnipose.models import train as train_mod  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def make_model(amp=False, fused=False):
    torch.manual_seed(0)
    model = OmniModel(gpu=True, pretrained_model=False, model_type=None, net_avg=False, use_torch=True,
                      dim=2, nchan=1, nclasses=4, omni=True, logits=True)
    model.autocast = amp
    if amp:
        model.scaler = torch.amp.GradScaler("cuda")
    model._set_criterion()
    model._set_optimizer(0.01, 0.9, 1e-5, SGD=True, fused=fused)
    return model


def batch(b=2, size=64, seed=1):
    """Synthetic (x, lbl) with the channels core_loss reads: cell mask, boundary, distance, weight, flows."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.nn.functional.avg_pool2d(torch.rand(b, 1, size, size, generator=g), 9, 1, 4)
    cell = (noise > noise.mean()).float()
    dist = cell * torch.rand(b, 1, size, size, generator=g) * 5
    flows = torch.randn(b, 2, size, size, generator=g) * cell
    lbl = torch.cat([cell, cell, cell * 0.1, dist, 1 + cell, flows], 1).cuda()
    x = (cell + 0.1 * torch.randn(b, 1, size, size, generator=g)).cuda()
    return x, lbl


def train(model, steps, shapes, graphed, lr_at=None):
    """lr_at: {step: learning rate} set before that step (as the trainer's schedule does, per epoch)."""
    model.cuda_graph = graphed
    model._graphed_steps = train_mod._GraphedStep(model) if graphed else None
    losses = []
    for i in range(steps):
        if lr_at and i in lr_at:
            model._set_learning_rate(lr_at[i])
        x, lbl = shapes[i % len(shapes)]
        losses.append(float(train_mod._train_step(model, x, lbl, symmetry_weight=1.0)))
    torch.cuda.synchronize()
    return losses, torch.cat([p.detach().flatten() for p in model.net.state_dict().values()])


@pytest.fixture
def deterministic():
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(prev)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("amp", [False, True])
def test_graphed_training_matches_eager(deterministic, amp, fused):
    """Three warm-up steps, then replays: bit-identical losses and weights to the eager step. With fused
    SGD the update is inside the graph too, and a learning-rate change after capture reaches it."""
    shapes = [batch()]
    lr_at = {5: 0.003, 7: 0.02}
    l_eager, w_eager = train(make_model(amp, fused), 8, shapes, graphed=False, lr_at=lr_at)
    model = make_model(amp, fused)
    l_graph, w_graph = train(model, 8, shapes, graphed=True, lr_at=lr_at)
    assert len(model._graphed_steps.graphs) == 1
    (g,) = model._graphed_steps.graphs.values()
    assert (g[-1] is not None) == fused          # flags: the update was captured
    assert l_graph == l_eager
    assert torch.equal(w_graph, w_eager)


def channels_last_model(amp, fused, ndtorch_layers):
    """make_model switched to channels-last the way _train_net does it (network first, then the optimizer)."""
    torch.manual_seed(0)
    model = OmniModel(gpu=True, pretrained_model=False, model_type=None, net_avg=False, use_torch=True,
                      dim=2, nchan=1, nclasses=4, omni=True, logits=True)
    if ndtorch_layers:
        import ndtorch
        ndtorch.convert(model.net)
    model.autocast = amp
    if amp:
        model.scaler = torch.amp.GradScaler("cuda")
    model.channels_last = train_mod._use_channels_last(model, True)
    model.net.to(memory_format=torch.channels_last)
    model._set_criterion()
    model._set_optimizer(0.01, 0.9, 1e-5, SGD=True, fused=fused)
    return model


@pytest.mark.parametrize("ndtorch_layers", [False, True])
@pytest.mark.parametrize("amp", [False, True])
def test_channels_last_graphed_matches_eager_and_channels_first(deterministic, amp, ndtorch_layers):
    """Channels-last training (train(channels_last=True)): the graphed step is bit-identical to the eager one,
    the network stays channels-last, and the result is close to channels-first training (other kernels)."""
    pytest.importorskip("ndtorch") if ndtorch_layers else None
    shapes = [batch()]
    l_eager, w_eager = train(channels_last_model(amp, True, ndtorch_layers), 6, shapes, graphed=False)
    model = channels_last_model(amp, True, ndtorch_layers)
    l_graph, w_graph = train(model, 6, shapes, graphed=True)
    assert l_graph == l_eager
    assert torch.equal(w_graph, w_eager)
    conv = next(p for p in model.net.parameters() if p.dim() == 4 and p.shape[1] > 1)
    assert conv.is_contiguous(memory_format=torch.channels_last) and not conv.is_contiguous()
    ref = make_model(amp, True)
    if ndtorch_layers:
        import ndtorch
        ndtorch.convert(ref.net)
    l_ref, _ = train(ref, 6, shapes, graphed=False)
    assert l_eager[0] == pytest.approx(l_ref[0], rel=1e-3 if amp else 1e-5)
    # later steps: other kernels (and, here, no-gradient symmetry passes through PyTorch's convolution), so the
    # trajectories drift apart; at batch 2 under fp16 the sixth loss differed by 4% (1.651 vs 1.582) with ndtorch
    assert l_eager[-1] == pytest.approx(l_ref[-1], rel=1e-1 if amp else 2e-2)


def test_channels_last_auto_choice():
    """None picks the measured order: channels-last for autocast, channels-first for fp32; never off CUDA."""
    model = make_model(amp=True)
    assert train_mod._use_channels_last(model, None) is (torch.cuda.get_device_capability() >= (8, 0))      # Turing: channels-first in 2D
    model.autocast = False
    assert train_mod._use_channels_last(model, None) is False
    assert train_mod._use_channels_last(model, True) is True
    x = torch.randn(2, 1, 8, 8, device="cuda")
    y = train_mod._to_channels_last(x)
    assert torch.equal(x, y) and y.stride(1) == 1


def test_one_graph_per_shape(deterministic):
    """Two input sizes alternating: each gets its own graph, and training still matches eager."""
    shapes = [batch(size=64), batch(b=3, size=48, seed=2)]
    l_eager, w_eager = train(make_model(), 10, shapes, graphed=False)
    model = make_model()
    l_graph, w_graph = train(model, 10, shapes, graphed=True)
    assert len(model._graphed_steps.graphs) == 2
    assert l_graph == l_eager and torch.equal(w_graph, w_eager)


def test_past_max_graphs_runs_eager(monkeypatch):
    monkeypatch.setattr(train_mod._GraphedStep, "MAX_GRAPHS", 1)
    model = make_model()
    shapes = [batch(size=64), batch(size=48, seed=2)]
    losses, _ = train(model, 10, shapes, graphed=True)
    assert len(model._graphed_steps.graphs) == 1 and all(map(torch.isfinite, map(torch.tensor, losses)))


def test_cleared_grads_are_reattached(deterministic):
    """Something calling zero_grad(set_to_none=True) between steps does not stop the update."""
    shapes = [batch()]
    model = make_model()
    train(model, 4, shapes, graphed=True)          # 3 warm-up steps, then capture and one replay
    before = [p.detach().clone() for p in model.net.parameters()]
    model.optimizer.zero_grad(set_to_none=True)
    x, lbl = shapes[0]
    train_mod._train_step(model, x, lbl, symmetry_weight=1.0)
    assert any(not torch.equal(b, p) for b, p in zip(before, model.net.parameters()))


# ---- flow labels as a CUDA graph (data.train._GraphedFlows) ----------------------------------------------
import types  # noqa: E402

import numpy as np  # noqa: E402

from omnipose.data import train as data_train  # noqa: E402


class _DS(types.SimpleNamespace):
    compute_flows_gpu = data_train.train_set.compute_flows_gpu


def _dataset(size):
    return _DS(omni=True, dim=2, tyx=(size, size), nclasses=4, graph_aug=False, affinity_field=False)


def _masks(b, size, seed):
    """Random non-overlapping rectangles as label images, a different number of cells per crop."""
    rng = np.random.default_rng(seed)
    out = np.zeros((b, size, size), np.int32)
    for i in range(b):
        lab = 0
        for y in range(2, size - 12, 14):
            for x in range(2, size - 12, 14):
                if rng.random() < 0.7:
                    lab += 1
                    h, w = rng.integers(5, 12, 2)
                    out[i, y:y + h, x:x + w] = lab
    return out


def test_graphed_flows_match_eager():
    size, b = 64, 4
    ds = _dataset(size)
    flows = data_train._GraphedFlows(ds)
    dev = torch.device("cuda")
    imgs = np.random.default_rng(0).random((b, 1, size, size)).astype(np.float32)
    for seed in range(6):                         # 2 warm-up batches, capture, then replays
        m = _masks(b, size, seed)
        x_e, lbl_e = ds.compute_flows_gpu(imgs, m, [None] * b, dev)
        x_g, lbl_g = flows(imgs, m, [None] * b, dev)
        assert torch.equal(x_e, x_g) and torch.equal(lbl_e, lbl_g), seed
    assert len(flows.graphs) == 1


def test_graphed_flows_linked_labels_run_eager():
    size, b = 64, 2
    ds = _dataset(size)
    flows = data_train._GraphedFlows(ds)
    dev = torch.device("cuda")
    imgs = np.zeros((b, 1, size, size), np.float32)
    m = _masks(b, size, 0)
    links = [[(1, 2)], None]
    for _ in range(4):
        _, lbl_g = flows(imgs, m, links, dev)
    _, lbl_e = ds.compute_flows_gpu(imgs, m, links, dev)
    assert torch.equal(lbl_g, lbl_e) and not flows.graphs


@pytest.mark.parametrize("amp", [False, True])
def test_captured_update_skips_and_raises_on_non_finite(deterministic, amp, monkeypatch):
    """A non-finite loss after capture: the captured update is skipped on the GPU and the step raises,
    leaving the weights as they were (as the eager step raises before updating). The loss is a stand-in
    scaled by a GPU tensor the graph reads, set to infinity after capture (a NaN input would instead trip
    binary_cross_entropy's device assert, which kills an eager step too)."""
    scale = torch.ones((), device="cuda")

    def fake_loss(self, lbl, y, ext_loss=None):
        loss = (y.float() ** 2).mean() * scale
        return loss, loss.detach(), {}
    monkeypatch.setattr(train_mod, "core_loss", fake_loss)
    shapes = [batch()]
    model = make_model(amp, fused=True)
    train(model, 5, shapes, graphed=True)
    (g,) = model._graphed_steps.graphs.values()
    assert g[-1] is not None
    before = [p.detach().clone() for p in model.net.parameters()]
    scale.fill_(float("inf"))
    x, lbl = shapes[0]
    with pytest.raises(RuntimeError, match="Non-finite"):
        train_mod._train_step(model, x, lbl, symmetry_weight=1.0)
    assert all(torch.equal(b, p) for b, p in zip(before, model.net.parameters()))


def test_fused_sgd_skipped_first_step_keeps_zero_momentum():
    """Fused SGD's momentum buffers exist (as zeros) before the first step: a first step skipped on the GPU
    (GradScaler overflow, or the found_inf flag) leaves weights and momentum untouched, and the first real
    update is bit-identical to PyTorch's own first step (buffer = gradient)."""
    model = make_model(fused=True)
    params = list(model.net.parameters())
    ref = torch.optim.SGD([torch.nn.Parameter(p.detach().clone()) for p in params],
                          lr=torch.tensor(0.01, device="cuda"), momentum=0.9, weight_decay=1e-5, fused=True)
    assert not ref.state                       # PyTorch's default: no buffers until the first step
    g = torch.Generator(device="cuda").manual_seed(0)
    grads = [torch.randn(p.shape, device="cuda", generator=g) for p in params]
    before = [p.detach().clone() for p in params]
    opt = model.optimizer
    for p in params:
        p.grad = torch.full_like(p, float("inf"))
    opt.found_inf = torch.ones((), device="cuda")
    opt.step()                                 # skipped on the GPU
    del opt.found_inf
    assert all(torch.equal(b, p) for b, p in zip(before, params))
    assert all(not opt.state[p]["momentum_buffer"].any() for p in params)
    for step in range(3):
        for p, q, gr in zip(params, ref.param_groups[0]["params"], grads):
            p.grad, q.grad = gr * (step + 1), gr.clone() * (step + 1)
        opt.step()
        ref.step()
        assert all(torch.equal(p, q) for p, q in zip(params, ref.param_groups[0]["params"]))
