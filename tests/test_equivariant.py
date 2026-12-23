import importlib.util

import numpy as np
import pytest
import torch

from omnipose.networks.equivariant import (EqConv, EquivariantUnetND, _GroupBuffers, cayley, group_matrices,
                                           read_arch, transform_field, transform_regular, transform_vector_field)

@pytest.fixture(autouse=True)
def exact_fp32():
    """cuDNN convolutions default to TF32 (10-bit mantissa), which rounds orientations differently."""
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


needs_ndtorch = pytest.mark.skipif(importlib.util.find_spec('ndtorch') is None, reason='needs ndtorch')


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else []) + \
          (['mps'] if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else [])


@pytest.mark.parametrize('name,dim,size', [('d4', 2, 8), ('flips', 2, 4), ('trivial', 2, 1), ('d4', 3, 8),
                                           ('d4z2', 3, 16), ('oh', 3, 48), ('flips', 3, 8)])
def test_group_sizes_and_closure(name, dim, size):
    mats = group_matrices(name, dim)
    assert len(mats) == size
    assert (mats[0] == np.eye(dim)).all()
    mult, inv = cayley(mats)          # raises KeyError if not closed
    assert (mult[np.arange(size), inv] == 0).all()


def test_transform_field_composes():
    mats = group_matrices('oh', 3)
    f = torch.randn(2, 3, 4, 6, 5)
    for a in range(0, 48, 7):
        for b in range(0, 48, 5):
            lhs = transform_field(transform_field(f, mats[a]), mats[b])
            assert torch.equal(lhs, transform_field(f, mats[b] @ mats[a]))


def test_vector_transform_of_radial_field():
    # a radial field about the center maps to itself under every element
    n = 9
    c = torch.stack(torch.meshgrid(*[torch.arange(n) - (n - 1) / 2] * 2, indexing='ij'))[None]
    for M in group_matrices('d4', 2):
        assert torch.allclose(transform_vector_field(c, M), c)


def _check_net(net, x, mats, atol):
    net_dim = net.dim
    with torch.no_grad():
        y, s = net(x)
        for M in mats:
            yg, sg = net(transform_field(x, M))
            want_flow = transform_vector_field(y[:, :net_dim], M)
            want_scal = transform_field(y[:, net_dim:], M)
            scale = y.abs().max()
            assert (yg[:, :net_dim] - want_flow).abs().max() <= atol * scale, M
            assert (yg[:, net_dim:] - want_scal).abs().max() <= atol * scale, M
            assert torch.allclose(sg, s, atol=1e-5)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('train_mode', [False, True])
def test_unet_2d_d4_equivariant(device, train_mode):
    torch.manual_seed(0)
    net = EquivariantUnetND([2, 16, 32, 64], 4, 3, dim=2, group='d4').to(device)
    net.train(train_mode)
    if not train_mode:   # give the running stats something other than identity
        net.train()
        with torch.no_grad():
            net(torch.randn(4, 2, 32, 32, device=device))
        net.eval()
    x = torch.randn(3, 2, 32, 32, device=device)
    _check_net(net, x, group_matrices('d4', 2), 1e-4)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('group', ['d4z2', 'flips'])
def test_unet_3d_equivariant(device, group):
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 32, 32, 64], 5, 3, dim=3, group=group).to(device).eval()
    x = torch.randn(2, 1, 8, 16, 16, device=device)
    _check_net(net, x, group_matrices(group, 3), 1e-4)


def test_unet_3d_oh_equivariant():
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 48, 96], 5, 3, dim=3, group='oh').eval()
    x = torch.randn(1, 1, 8, 8, 8)
    _check_net(net, x, group_matrices('oh', 3)[::5], 1e-4)


def test_group_conv_layer_equivariant():
    torch.manual_seed(0)
    gb = _GroupBuffers('d4', 2, [3])
    conv = EqConv(gb, 3, 4, 3, 2, in_regular=True)
    x = torch.randn(2, 3 * 8, 10, 10)
    mats = gb.mats
    mult, _ = cayley(mats)
    with torch.no_grad():
        y = conv(x)
        for g in range(8):
            assert torch.allclose(conv(transform_regular(x, g, mats, mult)), transform_regular(y, g, mats, mult),
                                  atol=1e-5)


def test_trivial_group_is_a_plain_unet_shape():
    net = EquivariantUnetND([1, 32, 64], 3, 3, dim=2, group='trivial')
    y, s = net(torch.randn(2, 1, 16, 16))
    assert y.shape == (2, 3, 16, 16) and s.shape == (2, 64)


@pytest.mark.parametrize('width,expect', [('same-channels', [4, 8]), ('between', [8, 16]), (3, [12, 24])])
def test_widths(width, expect):
    net = EquivariantUnetND([1, 32, 64], 4, 3, dim=2, group='d4', eq_width=width)
    assert net.features == expect


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4').eval()
    p = tmp_path / 'm.pth'
    net.save_model(p)
    arch = read_arch(p)
    assert arch['arch'] == 'eq-unet' and arch['group'] == 'd4'
    net2 = EquivariantUnetND(arch['nbase'], arch['nout'], arch['sz'], dim=arch['dim'], group=arch['group'],
                             eq_width=arch['eq_width'])
    net2.load_model(p, cpu=True)
    net2.eval()
    x = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        assert torch.equal(net(x)[0], net2(x)[0])


def test_backward_runs_and_params_get_grads():
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4')
    y, _ = net(torch.randn(2, 1, 16, 16))
    y.square().mean().backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)      # all but the input scale


def test_untied_parameters_train_at_the_full_rate():
    from types import SimpleNamespace
    from omnipose.models import train
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4')
    me = SimpleNamespace(net=net, device=torch.device('cpu'))
    train._set_optimizer(me, 0.1 * net.lr_scale, 0.9, 0.0, SGD=True)
    for lr in (0.1, 0.02):
        train._set_learning_rate(me, lr * net.lr_scale)
        rate = {id(p): g['lr'] for g in me.optimizer.param_groups for p in g['params']}
        assert set(rate) == {id(p) for p in net.parameters()}
        full = [k for k, p in net.named_parameters() if abs(rate[id(p)] - lr) < 1e-9]
        assert full == ['down.0.proj.norm.weight', 'down.0.proj.norm.bias', 'down.0.conv.0.norm.bias', 'output.bs']
        assert sum(abs(r - lr / 8) < 1e-9 for r in rate.values()) == len(rate) - 4


def test_omnimodel_builds_saves_and_reloads_eq_unet(tmp_path):
    from omnipose import models
    m = models.OmniModel(gpu=False, pretrained_model=False, nclasses=3, nchan=1, dim=2, omni=True,
                         arch='eq-unet', group='d4')
    assert isinstance(m.net, EquivariantUnetND) and m.net_type.endswith('_eq-d4')
    p = str(tmp_path / 'eq.pth')
    m.net.save_model(p)
    m2 = models.OmniModel(gpu=False, pretrained_model=p, nclasses=3, nchan=1, dim=2, omni=True)
    assert m2.arch == 'eq-unet' and m2.group == 'd4'
    x = torch.randn(1, 1, 32, 32)
    m.net.eval()
    m2.net.eval()
    with torch.no_grad():
        assert torch.equal(m.net(x)[0], m2.net(x)[0])
    plain = models.OmniModel(gpu=False, pretrained_model=False, nclasses=3, nchan=1, dim=2, omni=True)
    assert plain.arch == 'unet' and not isinstance(plain.net, EquivariantUnetND)


def test_new_3d_models_are_equivariant_and_saved_unets_still_load(tmp_path):
    from omnipose import models
    kw = dict(gpu=False, nclasses=2, nchan=1, dim=3, omni=True)
    m = models.OmniModel(pretrained_model=False, **kw)
    assert m.arch == 'eq-unet' and m.group == 'd4z2'
    assert models.OmniModel(pretrained_model=False, dropout=True, **kw).arch == 'unet'      # only UnetND has dropout
    plain = models.OmniModel(pretrained_model=False, arch='unet', **kw)
    p = str(tmp_path / 'plain3d.pth')
    plain.net.save_model(p)
    loaded = models.OmniModel(pretrained_model=p, **kw)                                      # no architecture header
    assert loaded.arch == 'unet' and not isinstance(loaded.net, EquivariantUnetND)
    assert all(torch.equal(a, b) for a, b in zip(plain.net.state_dict().values(), loaded.net.state_dict().values()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA kernels')
@pytest.mark.parametrize('ndim', [4, 5])
def test_tied_batchnorm_cuda_matches_reference(ndim):
    from omnipose.networks.equivariant import EqBatchNorm
    torch.manual_seed(0)
    C, G = 3, 8
    shape = (2, C * G) + (6,) * (ndim - 2)
    ref, fast = EqBatchNorm(C, G).double(), EqBatchNorm(C, G).cuda().double()
    with torch.no_grad():
        for bn in (ref, fast):
            bn.weight.copy_(torch.linspace(0.5, 2, C))
            bn.bias.copy_(torch.linspace(-1, 1, C))
    x = (torch.randn(shape, dtype=torch.float64) * 3 + 1).requires_grad_()
    xc = x.detach().cuda().requires_grad_()
    g = torch.randn(shape, dtype=torch.float64)
    y_ref, y = ref(x), fast(xc)          # ref runs the plain-reduction path on CPU
    (y_ref * g).sum().backward()
    (y * g.cuda()).sum().backward()
    assert torch.allclose(y.cpu(), y_ref, atol=1e-10)
    assert torch.allclose(xc.grad.cpu(), x.grad, atol=1e-10)
    assert torch.allclose(fast.weight.grad.cpu(), ref.weight.grad, atol=1e-9)
    assert torch.allclose(fast.bias.grad.cpu(), ref.bias.grad, atol=1e-9)
    assert torch.allclose(fast.running_mean.cpu(), ref.running_mean, atol=1e-12)
    assert torch.allclose(fast.running_var.cpu(), ref.running_var, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# N-dimensional generalization: same groups as before in 2D/3D, torch and ndtorch backends equivalent, 4D exact
# ---------------------------------------------------------------------------------------------------------------

def _old_group_matrices(name, dim):
    """The 2D/3D definitions before the N-D generalization (element order matters for saved weights)."""
    from omnipose.networks.equivariant import _signed_permutations
    keep = {
        'trivial': lambda M: (M == np.eye(dim, dtype=np.int64)).all(),
        'flips': lambda M: (np.abs(M) == np.eye(dim, dtype=np.int64)).all(),
        'oh': lambda M: True,
        'd4': (lambda M: True) if dim == 2 else (lambda M: M[0, 0] == 1),
        'd4z2': lambda M: abs(M[0, 0]) == 1,
    }[name]
    mats = [M for M in _signed_permutations(dim) if keep(M)]
    mats.sort(key=lambda M: (not (M == np.eye(dim, dtype=np.int64)).all()))
    return np.stack(mats)


@pytest.mark.parametrize('name,dim', [('d4', 2), ('flips', 2), ('oh', 2), ('trivial', 2), ('d4', 3), ('d4z2', 3),
                                      ('oh', 3), ('flips', 3), ('trivial', 3)])
def test_groups_unchanged_in_2d_and_3d(name, dim):
    assert np.array_equal(group_matrices(name, dim), _old_group_matrices(name, dim))


@pytest.mark.parametrize('name,fixed,size', [('d4', (), 8), ('d4z2', (), 16), ('flips', (0,), 8), ('oh', (0,), 48),
                                             ('oh', (), 384)])
def test_4d_groups(name, fixed, size):
    mats = group_matrices(name, 4, fixed)
    assert len(mats) == size
    cayley(mats)
    if name in ('d4', 'd4z2') or fixed:
        assert (mats[:, 0] == np.eye(4)[0]).all()        # the leading (time) axis is left alone




@needs_ndtorch
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dim,group', [(2, 'd4'), (3, 'd4z2')])
def test_torch_and_ndtorch_backends_match(device, dim, group):
    torch.manual_seed(0)
    nb = [1, 16, 32] if dim == 2 else [1, 32, 32]
    a = EquivariantUnetND(nb, dim + 2, 3, dim=dim, group=group, backend='torch').to(device).train()
    b = EquivariantUnetND(nb, dim + 2, 3, dim=dim, group=group, backend='ndtorch').to(device).train()
    b.load_state_dict(a.state_dict())
    x = torch.randn((2, 1) + ((32, 32) if dim == 2 else (8, 16, 16)), device=device)
    ya, yb = a(x)[0], b(x)[0]
    assert torch.allclose(ya, yb, atol=1e-5, rtol=1e-5)
    ya.square().mean().backward()
    yb.square().mean().backward()
    for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
        assert not pa.requires_grad or torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-4), n


@needs_ndtorch
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('group,fixed', [('d4z2', ()), ('flips', (0,))])
def test_unet_4d_equivariant(device, group, fixed):
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 32, 32], 6, 3, dim=4, group=group, fixed_axes=fixed).to(device).eval()
    assert net.backend == 'ndtorch'
    x = torch.randn(1, 1, 4, 8, 8, 8, device=device)
    _check_net(net, x, group_matrices(group, 4, fixed), 1e-4)


@needs_ndtorch
@pytest.mark.parametrize('device', DEVICES)
def test_unet_4d_trains(device):
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 32, 32], 6, 3, dim=4, group='d4z2').to(device).train()
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    x = torch.randn(2, 1, 4, 8, 8, 8, device=device)
    target = torch.randn(2, 6, 4, 8, 8, 8, device=device)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = (net(x)[0] - target).square().mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses)) and losses[-1] < losses[0]


@needs_ndtorch
@pytest.mark.skipif(not torch.cuda.is_available(), reason='layout and autocast path')
@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('backend', ['torch', 'ndtorch'])
def test_channels_last_and_autocast_match_reference(dim, backend):
    """Filters built directly in fp16 channels-last order give the same result as the plain fp32 channels-first path,
    and a channels-last network really runs channels-last (its activations keep the order)."""
    torch.manual_seed(0)
    nb = [1, 16, 32] if dim == 2 else [1, 32, 32]
    fmt = torch.channels_last if dim == 2 else torch.channels_last_3d
    ref = EquivariantUnetND(nb, dim + 2, 3, dim=dim, group='d4' if dim == 2 else 'd4z2', backend=backend).cuda().eval()
    net = EquivariantUnetND(nb, dim + 2, 3, dim=dim, group='d4' if dim == 2 else 'd4z2', backend=backend).cuda().eval()
    net.load_state_dict(ref.state_dict())
    net = net.to(memory_format=fmt)
    assert net.gb.channels_last
    x = torch.randn((2, 1) + ((32, 32) if dim == 2 else (8, 16, 16)), device='cuda')
    xcl = torch.empty_like(x, memory_format=fmt).copy_(x)
    seen = []
    h = net.down[0].conv[1].register_forward_hook(lambda m, i, o: seen.append(o))
    with torch.no_grad():
        y_ref = ref(x)[0]
        y = net(xcl)[0]
        with torch.autocast('cuda', dtype=torch.float16):
            y16 = net(xcl)[0]
    h.remove()
    assert seen[0].is_contiguous(memory_format=fmt) and not seen[0].is_contiguous()
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y16.float(), y_ref, atol=5e-2, rtol=5e-2)
    assert net.to(memory_format=torch.contiguous_format).gb.channels_last is False


@needs_ndtorch
@pytest.mark.skipif(not torch.cuda.is_available(), reason='atomics are a CUDA concern')
@pytest.mark.parametrize('dim', [2, 3])
def test_gradients_bit_identical_across_runs(dim):
    """Filter assembly and repeats back-propagate without atomics, so identical steps give identical bits (with
    cuDNN in deterministic mode, as Omnipose training sets it; ndtorch's padding backward is atomic-free too)."""
    saved = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.manual_seed(0)
    nb = [1, 32, 64] if dim == 2 else [1, 32, 32]
    net = EquivariantUnetND(nb, dim + 2, 3, dim=dim, group='d4' if dim == 2 else 'd4z2', backend='ndtorch').cuda()
    x = torch.randn((4, 1) + ((64, 64) if dim == 2 else (8, 32, 32)), device='cuda')
    grads = []
    for _ in range(3):
        net.zero_grad(set_to_none=True)
        net(x)[0].square().mean().backward()
        grads.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.requires_grad]))
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved
    assert torch.equal(grads[0], grads[1]) and torch.equal(grads[0], grads[2])


def test_inference_cache_follows_parameter_updates():
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4')
    x = torch.randn(2, 1, 32, 32)
    net.eval()
    with torch.no_grad():
        y0 = net(x)[0]
        assert torch.equal(net(x)[0], y0)                    # cached filters reused
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    net(x)[0].square().mean().backward()
    opt.step()
    net.eval()
    with torch.no_grad():
        y1 = net(x)[0]
        fresh = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4').eval()
        fresh.load_state_dict(net.state_dict())
        assert not torch.equal(y1, y0)
        assert torch.allclose(y1, fresh(x)[0], atol=1e-6)    # the cache was rebuilt after the step


@needs_ndtorch
@pytest.mark.skipif(not torch.cuda.is_available(), reason='layout path')
def test_lifting_layer_runs_channels_last():
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4', backend='ndtorch').cuda().train()
    net = net.to(memory_format=torch.channels_last)
    out = []
    net.down[0].conv[0].conv.register_forward_hook(lambda m, i, o: out.append(o))
    x = torch.randn(2, 1, 32, 32, device='cuda')
    net(torch.empty_like(x, memory_format=torch.channels_last).copy_(x))
    assert out[0].is_contiguous(memory_format=torch.channels_last) and not out[0].is_contiguous()


def test_inference_caches_refresh_after_training_mode_without_version_bumps():
    """Parameters changed without a version bump (as an optimizer step replayed in a CUDA graph does) must still
    refresh the eval caches once the network has been back in training mode."""
    torch.manual_seed(0)
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4').eval()
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        net(x)                                          # builds the caches
        for p in net.parameters():
            p.data.mul_(1.01)                           # .data: no version bump, like a graph replay
        for b in net.buffers():
            if b.dtype.is_floating_point and b.ndim == 1:
                b.data.mul_(1.01)
    net.train(); net.eval()
    fresh = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4').eval()
    fresh.load_state_dict(net.state_dict())
    with torch.no_grad():
        y, y_ref = net(x)[0], fresh(x)[0]
        assert torch.allclose(y, y_ref, rtol=1e-5, atol=1e-6)


def test_lr_scale_is_one_over_group_size():
    """Tied weights take lr / |G| in training (a learning-rate factor, not a gradient hook: the trainer's global-norm
    gradient clip must see the true gradients)."""
    assert EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4').lr_scale == 1 / 8
    assert EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4', lr_compensation=False).lr_scale == 1.0
    assert EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='trivial').lr_scale == 1.0
    net = EquivariantUnetND([1, 16, 32], 4, 3, dim=2, group='d4')
    assert all(not p._backward_hooks for p in net.parameters())
