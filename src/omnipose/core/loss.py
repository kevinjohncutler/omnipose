"""The Omnipose training loss and optional flow penalties."""
import os

import torch
import torch.fft as fft
import torch.nn.functional as F
from .fields import divergence_torch

# Experimental background weighting (off by default). OMNI_BG_WEIGHT selects a rule for the per-pixel
# loss weight in background, and when set EVERY per-pixel term uses the weight map (by default the norm,
# Euler, and divergence terms are plain means over all pixels, background included):
#   ratio:<r>     rescale background weight per batch so total background weight = r x total cell weight
#                 (the default (1 + cell) / 2 weight gives about 1.8 on 2D phase crops and 15 on 3D crops)
#   decay:<lam>   background weight exp(-d / lam), d = pixel distance to the nearest cell (chessboard),
#                 so far background counts for almost nothing; cells keep weight 1
_BG_WEIGHT = os.environ.get("OMNI_BG_WEIGHT", "")


def _background_weight(cellmask, w, rule):
    kind, _, val = rule.partition(":")
    val = float(val)
    fg = cellmask
    if kind == "ratio":
        sf, sb = w[fg].sum(), w[~fg].sum()
        if sf > 0 and sb > 0:
            w = torch.where(fg, w, w * (val * sf / sb))
        return w
    if kind == "decay":
        dim = fg.ndim - 1
        pool = F.max_pool2d if dim == 2 else F.max_pool3d
        reach = fg.float().unsqueeze(1)
        d = torch.zeros_like(w)
        steps = int(5 * val) + 1
        for k in range(1, steps + 1):           # d = first dilation step that reaches the pixel
            reach_next = pool(reach, 3, 1, 1)
            d = torch.where((reach_next[:, 0] > 0) & (reach[:, 0] == 0), torch.full_like(d, float(k)), d)
            reach = reach_next
        d = torch.where(reach[:, 0] > 0, d, torch.full_like(d, float(steps + 1)))
        return torch.where(fg, torch.ones_like(w), torch.exp(-d / val))
    raise ValueError(f"unknown OMNI_BG_WEIGHT rule {rule!r}")


def scale_to_tenths(x, max_gain=10):
    eps = 1e-12
    sf = 10 ** (-torch.floor(torch.log10(torch.abs(x) + eps)) - 1)
    sf = torch.clamp(sf, 1 / max_gain, max_gain)
    return x * sf


def loss(self, lbl, y, ext_loss=None):
    """Loss function for Omnipose."""

    cellmask = lbl[:, 1] > 0
    if self.nclasses == 1:
        cm = cellmask.float()
        flow_mse = self.MSELoss(y[:, 0], cm)
        BCE = self.BCELoss(y[:, 0], cm)
        total = flow_mse + BCE / 20
        raw_losses = {'flow_mse': flow_mse.detach(), 'BCE': BCE.detach()}
        return total, total.detach(), raw_losses

    else:
        veci = lbl[:, -self.dim:]
        dist = lbl[:, 3]
        boundary = lbl[:, 2]
        w = lbl[:, 4].detach()
        if _BG_WEIGHT:
            w = _background_weight(cellmask, w, _BG_WEIGHT).detach()
        wt = torch.stack([w] * self.dim, dim=1).detach()

        flow = y[:, :self.dim]
        dt = y[:, self.dim]

        # nclasses == dim + 2: the network also predicts a boundary channel. Its cross-entropy used to be
        # stored in bd_loss and then overwritten by the distance-derivative loss below, so the boundary
        # channel was never trained. It is now its own term.
        bd_bce = None
        if self.nclasses == (self.dim + 2):
            bd = torch.sigmoid(y[:, self.dim + 1])
            bd_bce = self.BCELoss(bd, boundary)

        dist_loss = self.WeightedMSE(dt, dist, w)

        # Only the Euler term trains: the hard affinity graph terms (lossA, lossB) have exactly zero
        # gradient, so they are no longer computed or added (AffinityLoss(..., hard_graph=True) still
        # returns them for inspection).
        _, lossE, _ = self.AffinityLoss(flow, dt, veci, dist,
                                        mode='all',
                                        seed=0,
                                        **({'weight': w} if _BG_WEIGHT else {}),
                                        )
        div = divergence_torch(veci)
        div_flow = divergence_torch(flow)

        bd_loss = self.DerivativeLoss(dt.unsqueeze(1), dist.unsqueeze(1), w.unsqueeze(1), cellmask.unsqueeze(1))
        SSL, norm_loss = self.SSNLoss(flow, veci, dist, w, boundary)

        if _BG_WEIGHT:
            # the shipped norm and divergence terms are unweighted means over all pixels; weight them too
            mag_pred = ((flow ** 2).sum(dim=1) + 1e-12).sqrt()
            mag_gt = ((veci ** 2).sum(dim=1) + 1e-12).sqrt()
            norm_loss = self.MSELoss(mag_pred, mag_gt, w)
            lossDC = self.MSELoss(div, div_flow, w)
        else:
            lossDC = self.MSELoss(div, div_flow)

        flow_mse = self.WeightedMSE(flow, veci, wt)

        # Individual raw losses (before scaling) for visualization
        raw_losses = {
            'flow_mse': flow_mse.detach(),
            'SSL': SSL.detach(),
            'bd_loss': bd_loss.detach(),
            'norm_loss': norm_loss.detach(),
            'dist_loss': dist_loss.detach(),
            'lossE': lossE.detach(),
            'lossDC': lossDC.detach(),
        }

        losses = [flow_mse, SSL, bd_loss, norm_loss, dist_loss,
                  lossE,
                  lossDC,
                  ]
        if bd_bce is not None:
            raw_losses['bd_bce'] = bd_bce.detach()
            losses.append(bd_bce)
        raw_loss = sum(losses).detach() / len(losses)

        if ext_loss is not None:
            losses += ext_loss if isinstance(ext_loss, list) else [ext_loss]

        losses = [scale_to_tenths(l, max_gain=1e12) for l in losses]
        return sum(losses), raw_loss, raw_losses


def bg_flow_corr_penalty(flow, cellmask, eps=1e-6):  # pragma: no cover
    bg = flow * (~cellmask).unsqueeze(1)
    B, C, H, W = bg.shape
    f = bg.flatten(2)
    mu = f.mean(-1, keepdim=True)
    f -= mu

    var = (f.pow(2).mean(-1, keepdim=True) + eps)
    std = var.sqrt()
    f_norm = f / std

    corr = f_norm @ f_norm.transpose(-1, -2) / f.shape[-1]
    off_diag = corr - torch.diag_embed(torch.diagonal(corr, dim1=-2, dim2=-1))
    return off_diag.pow(2).mean()


def bg_flow_spectral_penalty(flow_pred, cellmask,
                             fc=0.10,
                             dim=2):  # pragma: no cover
    """Penalty on low spatial frequencies of the predicted flow in the background (2D).

    Parameters
    ----------
    flow_pred : torch.Tensor
        predicted flow, ``(B, dim, H, W)``
    cellmask : torch.Tensor
        ``(B, H, W)`` bool tensor, True on cell pixels
    fc : float, default 0.10
        relative cutoff; 0.10 penalizes the first 10% of the frequency band
    dim : int, default 2
        not used

    Returns
    -------
    penalty : torch.Tensor
        scalar penalty
    """

    bgmask = (~cellmask).float()
    B, C, H, W = flow_pred.shape
    eps = 1e-6

    flow_bg = flow_pred * bgmask.unsqueeze(1)

    spec = fft.rfftn(flow_bg, dim=(-2, -1), norm='forward')
    power = spec.real.pow(2) + spec.imag.pow(2)

    fy = torch.fft.fftfreq(H, d=1. / H, device=flow_pred.device)
    fx = torch.fft.rfftfreq(W, d=1. / W, device=flow_pred.device)
    fy2, fx2 = torch.meshgrid(fy, fx, indexing='ij')
    f_radius = torch.sqrt(fy2 ** 2 + fx2 ** 2)
    lowpass = (f_radius < fc).float()

    low_energy = (power * lowpass).sum(dim=(-2, -1))
    bg_pix = bgmask.sum(dim=(-2, -1)).clamp_min(1.0).unsqueeze(1)
    penalty = (low_energy / bg_pix).mean()
    return penalty


def bg_flow_spec_penalty(flow, cellmask, fc=0.1, eps=1e-6):  # pragma: no cover
    bg = flow * (~cellmask).unsqueeze(1)
    power = torch.fft.rfftn(bg, dim=(-2, -1), norm='forward').abs().pow(2)

    fy = torch.fft.fftfreq(bg.size(-2), device=bg.device)
    fx = torch.fft.rfftfreq(bg.size(-1), device=bg.device)
    fy2, fx2 = torch.meshgrid(fy, fx, indexing='ij')
    rad = torch.sqrt(fy2 ** 2 + fx2 ** 2)

    lp_mask = (rad < fc).float()
    low = (power * lp_mask).sum(dim=(-2, -1))
    total = power.sum(dim=(-2, -1)) + eps
    frac = low / total
    return frac.mean()
