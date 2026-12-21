import pytest
import torch

from omnipose.core import loss as loss_mod


class _LossHarness:
    def __init__(self, dim=2, nclasses=4, device="cpu"):
        self.dim = dim
        self.nclasses = nclasses
        self.device = device
        self.MSELoss = torch.nn.MSELoss()
        self.BCELoss = torch.nn.BCELoss()

    def WeightedMSE(self, pred, target, weight):
        return ((pred - target) ** 2 * weight).mean()

    def AffinityLoss(self, flow, dt, veci, dist, mode="all", seed=0):
        return flow.mean(), dt.mean(), veci.mean()

    def DerivativeLoss(self, dt, dist, w, cellmask):
        return (dt - dist).abs().mean()

    def SSNLoss(self, flow, veci, dist, w, boundary):
        return flow.abs().mean(), dist.abs().mean()


def test_scale_to_tenths_limits_gain():
    x = torch.tensor([1e-6, 1.0, 1e6])
    scaled = loss_mod.scale_to_tenths(x, max_gain=10)
    assert scaled.shape == x.shape
    assert torch.all(torch.isfinite(scaled))


def test_loss_nclasses_one_branch():
    model = _LossHarness(dim=2, nclasses=1)
    lbl = torch.zeros((1, 2, 4, 4))
    lbl[:, 1] = 1.0
    y = torch.sigmoid(torch.randn((1, 1, 4, 4)))
    total, raw, raw_losses = loss_mod.loss(model, lbl, y)
    assert torch.is_tensor(total)
    assert torch.is_tensor(raw)
    assert isinstance(raw_losses, dict)


def test_loss_full_branch():
    dim = 2
    model = _LossHarness(dim=dim, nclasses=dim + 2)
    lbl = torch.zeros((1, 5 + dim, 4, 4))
    lbl[:, 1] = 1.0
    y = torch.randn((1, dim + 2, 4, 4))
    y[:, dim + 1] = torch.sigmoid(y[:, dim + 1])
    total, raw, raw_losses = loss_mod.loss(model, lbl, y, ext_loss=torch.tensor(0.0))
    assert torch.is_tensor(total)
    assert torch.is_tensor(raw)
    assert isinstance(raw_losses, dict)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_flow_sampler_survives_nan_positions(device):
    """A non-finite flow prediction makes NaN positions in the Euler integration; the sampler must not index out of
    range (on CUDA that is a device-side assert that kills training). The step is then skipped as non-finite."""
    from omnipose.metrics.loss import nearest_interp_batched
    vf = torch.randn(2, 2, 8, 9, device=device)
    pts = torch.rand(2, 2, 8, 9, device=device) * 8
    pts[0, 0, 3, 3] = float("nan")
    pts[1, 1, 5, 2] = float("inf")
    pts[1, 0, 0, 0] = -float("inf")
    out = nearest_interp_batched(vf, pts)
    if device == "cuda":
        torch.cuda.synchronize()
    assert out.shape == vf.shape and torch.isfinite(out).all()
