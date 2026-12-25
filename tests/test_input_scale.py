"""The scale of a one-channel input's first batch norm is not trained: crossing zero inverted the image contrast."""
import pytest
import torch

from omnipose.networks.equivariant import EquivariantUnetND
from omnipose.networks.network import UnetND

NETS = {"unet": lambda n, **k: UnetND([n, 4, 8], 3, 3, dim=2, **k), "eq-unet": lambda n: EquivariantUnetND([n, 8, 16], 3, 3, dim=2, backend="torch"),
        "unet, no residuals": lambda n: UnetND([n, 4, 8], 3, 3, dim=2, residual_on=False)}


def first_norm(net):
    if isinstance(net, UnetND):
        return net.downsample.down[0].conv[0][0]
    return net.down[0].conv[0].norm


@pytest.mark.parametrize("name", NETS)
def test_only_the_one_channel_scale_is_fixed(name):
    net = NETS[name](1)
    frozen = [k for k, p in net.named_parameters() if not p.requires_grad]
    assert len(frozen) == 1 and first_norm(net).weight is dict(net.named_parameters())[frozen[0]]
    assert all(p.requires_grad for p in NETS[name](2).parameters())


@pytest.mark.parametrize("name", NETS)
def test_training_leaves_it_alone_and_loading_keeps_its_value(name):
    torch.manual_seed(0)
    net = NETS[name](1).train()
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-2)
    x = torch.randn(2, 1, 16, 16)
    for _ in range(3):
        opt.zero_grad()
        net(x)[0].square().mean().backward()
        opt.step()
    assert float(first_norm(net).weight.detach().flatten()[0]) == 1.0
    old = {k: v.clone() for k, v in net.state_dict().items()}      # a model saved before the change has any value here
    key = next(k for k, p in net.named_parameters() if not p.requires_grad)
    old[key].fill_(0.3)
    new = NETS[name](1)
    new.load_state_dict(old)
    assert float(first_norm(new).weight.detach().flatten()[0]) == pytest.approx(0.3)


def test_why_its_size_is_redundant_but_its_sign_is_not():
    """Scale and bias times any positive factor give the same output, so nothing holds the scale away from zero."""
    torch.manual_seed(0)
    net = NETS["unet"](1).double().train()
    norm, x = first_norm(net), torch.randn(2, 1, 32, 32, dtype=torch.float64)

    def out(f, sign=1.0):
        with torch.no_grad():
            norm.weight.fill_(sign * f)
            norm.bias.fill_(1.5 * f)
            return net(x)[0]
    want = out(1.0)
    assert (out(0.1) - want).abs().max() < 2e-2 * want.abs().max()
    assert (out(0.1, -1.0) - want).abs().max() > 0.2 * want.abs().max()
