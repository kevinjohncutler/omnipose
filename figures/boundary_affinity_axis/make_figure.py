"""Figure: what the boundary-affinity loss term (lossB) computes versus what was intended, and why
neither it nor the affinity term (lossA) has a gradient. Uses real 2D phase labels and the same
functions the loss calls.

    CUDA_VISIBLE_DEVICES=1 python -u figures/boundary_affinity_axis/make_figure.py
"""
import base64
import glob
import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

from omnipose import core, utils
from omnipose.core.affinity import _get_affinity_torch
from omnipose.metrics.loss import ivp_euler_batched

HERE = Path(__file__).resolve().parent
DATA = os.path.expanduser(os.environ.get("OMNI_PHASE_TRAIN", "~/omnipose_all/phase/train_sorted"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N, B, DIM = 96, 4, 2
plt.rcParams.update({"figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
                     "axes.edgecolor": "gray", "axes.labelcolor": "gray", "xtick.color": "gray",
                     "ytick.color": "gray", "text.color": "gray", "font.size": 9, "axes.titlesize": 9})


def crops():
    out = []
    for sub in sorted(glob.glob(f"{DATA}/*/")):
        for f in sorted(glob.glob(sub + "*_masks.tif")):
            m = tifffile.imread(f).astype(np.int32)
            if min(m.shape) < N:
                continue
            best, arg = 0, None
            for y in range(0, m.shape[0] - N + 1, 24):       # the crop with the most cell-to-cell contact
                for x in range(0, m.shape[1] - N + 1, 24):
                    c = m[y:y + N, x:x + N]
                    fg = (c > 0).mean()
                    if 0.25 < fg < 0.7 and len(np.unique(c)) > best:
                        best, arg = len(np.unique(c)), c
            if arg is not None:
                out.append(np.ascontiguousarray(arg)); break
        if len(out) == B:
            break
    return out


def graph(flow, dist):
    """Affinity graph exactly as AffinityLoss builds it (mode='all'): (S, B, H, W) bool."""
    steps, inds, idx, fact, sign = utils.kernel_setup(DIM)
    sup = utils.get_supporting_inds(steps)
    mesh = torch.meshgrid([torch.arange(N, device=dev)] * DIM, indexing="ij")
    init = torch.stack(mesh).repeat([flow.shape[0], 1, 1, 1]).float()
    fp = ivp_euler_batched(flow, init, dx=np.sqrt(DIM) / 5, n_steps=2)
    fg = torch.ones_like(dist, dtype=torch.bool)
    return _get_affinity_torch(init, fp, flow / 5., dist, fg, steps, fact, inds, sup, 10, device=dev), steps


def boundary(csum):
    return (csum < 3 ** DIM - 1) & (csum >= DIM)


def bce01(a, b):
    """BCE between two 0/1 maps as torch.nn.BCELoss computes it (log clamped at -100)."""
    return 100.0 * float((a != b).float().mean())


def main():
    labs = crops()
    flows, dists = [], []
    for lb in labs:
        r = core.masks_to_flows(lb, use_gpu=dev.type == "cuda", device=dev, omni=True, dim=DIM)
        T = r.T if getattr(r, "T", None) is not None else r.dists
        flows.append(torch.as_tensor(np.asarray(r.mu.detach().cpu() if torch.is_tensor(r.mu) else r.mu), dtype=torch.float32))
        dists.append(torch.as_tensor(np.asarray(T.detach().cpu() if torch.is_tensor(T) else T), dtype=torch.float32))
    flow_gt = 5 * torch.stack(flows).to(dev)
    dist_gt = torch.stack(dists).to(dev)
    g = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.randn(flow_gt.shape, generator=g).to(dev)
    flow_pred = (flow_gt + 0.6 * noise).requires_grad_(True)

    G_gt, steps = graph(flow_gt, dist_gt)
    G_pred, _ = graph(flow_pred, dist_gt)
    grad_note = f"affinity graph: dtype {G_pred.dtype}, requires_grad {G_pred.requires_grad}"

    # intended: count connected NEIGHBORS at each pixel of each image -> (B, H, W)
    n_gt, n_pred = G_gt.sum(0), G_pred.sum(0)
    bd_gt, bd_pred = boundary(n_gt), boundary(n_pred)
    # as coded: count IMAGES IN THE BATCH that have each edge -> (S, H, W)
    b_gt, b_pred = G_gt.sum(1), G_pred.sum(1)
    cd_gt, cd_pred = boundary(b_gt), boundary(b_pred)
    k = int(np.flatnonzero((np.asarray(steps) == [0, 1]).all(1))[0])      # the "right neighbor" direction

    vals = {"intended": bce01(bd_pred, bd_gt), "coded": bce01(cd_pred, cd_gt)}
    by_batch = {nb: bce01(boundary(G_pred[:, :nb].sum(1)), boundary(G_gt[:, :nb].sum(1))) for nb in (1, 2, 3, 4)}

    # no gradient: losses along a line in prediction space, flow_gt + eps * noise
    eps = np.linspace(0.6, 0.9, 241)
    la, lb, lm = [], [], []
    with torch.no_grad():
        for e in eps:
            fpred = flow_gt + float(e) * noise
            Gp, _ = graph(fpred, dist_gt)
            la.append(float((Gp != G_gt).float().mean()))
            lb.append(bce01(boundary(Gp.sum(0)), bd_gt))
            lm.append(float(((fpred - flow_gt) ** 2).mean()))

    c = lambda t: t.detach().cpu().numpy()  # noqa: E731
    fig = plt.figure(figsize=(15, 11.2))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.72], hspace=0.38, wspace=0.16,
                          left=0.05, right=0.985, top=0.94, bottom=0.06)

    def show(ax, im, title, **kw):
        h = ax.imshow(im, interpolation="nearest", **kw)
        ax.set_title(title, loc="left"); ax.set_xticks([]); ax.set_yticks([])
        return h

    fig.text(0.05, 0.972, "A. Intended: at each pixel, count how many of its 8 neighbors it is connected to "
             "(sum over the neighbor axis). A boundary pixel has 2 to 7 connections.", fontsize=11, color="silver")
    ax = fig.add_subplot(gs[0, 0]); show(ax, np.ma.masked_equal(labs[0] % 19 + 1, 1) if False else labs[0] > 0, "image 1 of the batch: cells", cmap="gray")
    ax = fig.add_subplot(gs[0, 1]); h = show(ax, c(n_gt[0]), "ground truth: connected neighbors (0 to 8)", cmap="viridis", vmin=0, vmax=8)
    fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)
    ax = fig.add_subplot(gs[0, 2]); show(ax, c(bd_gt[0]), "ground truth boundary", cmap="gray")
    ax = fig.add_subplot(gs[0, 3]); show(ax, c(bd_pred[0]), "prediction boundary (flow + noise)", cmap="gray")
    ax = fig.add_subplot(gs[0, 4]); show(ax, c(bd_pred[0] != bd_gt[0]), f"mismatch -> loss {vals['intended']:.1f}", cmap="magma")

    fig.text(0.05, 0.655, "B. As coded: for one neighbor direction, count how many of the 4 IMAGES in the batch have that "
             "connection at each pixel (sum over the batch axis), then apply the same 2-to-7 test.", fontsize=11, color="silver")
    ax = fig.add_subplot(gs[1, 0])
    mosaic = np.concatenate([np.concatenate([labs[0] > 0, labs[1] > 0], 1), np.concatenate([labs[2] > 0, labs[3] > 0], 1)], 0)
    show(ax, mosaic, "the 4 unrelated images in the batch", cmap="gray")
    ax = fig.add_subplot(gs[1, 1]); h = show(ax, c(b_gt[k]), "ground truth: images connected to the\nright neighbor here (0 to 4)", cmap="viridis", vmin=0, vmax=B)
    fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)
    ax = fig.add_subplot(gs[1, 2]); show(ax, c(cd_gt[k]), "ground truth 'boundary' (2 or more images)", cmap="gray")
    ax = fig.add_subplot(gs[1, 3]); show(ax, c(cd_pred[k]), "prediction 'boundary'", cmap="gray")
    ax = fig.add_subplot(gs[1, 4]); show(ax, c(cd_pred[k] != cd_gt[k]), f"mismatch -> loss {vals['coded']:.1f}", cmap="magma")

    fig.text(0.05, 0.285, "C. No gradient: move the prediction smoothly (flow = ground truth + eps x noise, eps on the horizontal axis).\n"
             "The affinity terms count flipped true/false values, so they move in steps and their slope is zero everywhere.",
             fontsize=11, color="silver", va="bottom")
    for j, (y, name, col) in enumerate([(la, "affinity term (lossA)", "#e0a030"), (lb, "boundary-affinity term (lossB, intended form)", "#d05a5a"),
                                         (lm, "flow MSE (for comparison)", "#5aa0d0")]):
        ax = fig.add_subplot(gs[2, j * 2 - (1 if j == 2 else 0): j * 2 + (2 if j < 2 else 1)] if False else gs[2, [slice(0, 2), slice(2, 4), slice(4, 5)][j]])
        ax.plot(eps, y, "-", color=col, lw=1.4, drawstyle="steps-post" if j < 2 else "default")
        ax.set_title(name, loc="left"); ax.set_xlabel("eps")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.ticklabel_format(axis="y", useOffset=False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, transparent=True)
    fig.savefig(HERE / "boundary_affinity_axis.png", dpi=140, transparent=True)
    plt.close(fig)
    png = base64.b64encode(buf.getvalue()).decode()

    rows = "".join(f"<tr><td>{nb}</td><td>{v:.1f}</td></tr>" for nb, v in by_batch.items())
    css = """:root{--bg:#fafafa;--fg:#262626;--mut:#737373;--line:#e5e5e5;--card:#f0f0f0}
@media (prefers-color-scheme: dark){:root{--bg:#171717;--fg:#e5e5e5;--mut:#a3a3a3;--line:#404040;--card:#1f1f1f}}
body{background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,system-ui,sans-serif;margin:2rem auto;max-width:1500px;padding:0 1.5rem}
h1{font-size:1.35rem}h2{font-size:1.05rem;margin-top:1.6rem}p,li{color:var(--mut)}code{color:var(--fg)}
img{width:100%;background:#1a1a1a;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;font-size:13px}th,td{border:1px solid var(--line);padding:4px 12px;text-align:right}th{color:var(--mut)}"""
    html = f"""<!doctype html><meta charset="utf-8"><title>Boundary-affinity loss term: axis error</title><style>{css}</style>
<h1>Boundary-affinity loss term (lossB): what it computes versus what was intended</h1>
<p>Real 2D phase-contrast labels ({B} crops of {N} x {N}), run through the same functions the loss calls. The affinity graph has
shape (9 directions, {B} images, {N}, {N}). The "prediction" is the ground-truth flow plus Gaussian noise.</p>
<img src="data:image/png;base64,{png}">
<h2>What the figure shows</h2>
<ul>
<li><b>Row A, intended.</b> <code>csum = affinity_graph.sum(axis=0)</code> counts connected neighbors per pixel. Interior pixels have 8, background 0
or 8 depending on the flow there, and cell edges 2 to 7, so the 2-to-7 test draws the cell boundaries.</li>
<li><b>Row B, as coded.</b> <code>csum = torch.sum(affinity_graph, axis=1)</code> (<code>src/omnipose/metrics/loss.py</code>) sums over the images in the
batch. The result has one map per direction, and each pixel holds how many of the {B} unrelated images happen to have that connection
there. The 2-to-7 test then marks every pixel where at least 2 images overlap. It is a superposition of the batch, not a boundary.</li>
<li><b>Row C, no gradient.</b> Both affinity terms compare true/false graphs, so they change only when a pixel's connection flips. Along a
smooth path in prediction space they are staircases with zero slope; autograd reports <code>{grad_note}</code> even though the input flow
requires a gradient. The flow MSE on the same path is smooth.</li>
</ul>
<h2>The coded form depends on batch size</h2>
<p>Same data, using only the first n images of the batch. With the batch sum, a count can never reach 2 when n is 1, so the term is exactly 0.
(In 3D the test is 3 to 25, so it is 0 until the batch has 3 images.)</p>
<table><tr><th>images in batch</th><th>lossB as coded</th></tr>{rows}</table>
<p>Intended form on this data: {vals['intended']:.1f}. Values are 100 x the share of mismatched pixels, because the loss is a binary
cross-entropy between 0/1 maps with the logarithm clamped at -100.</p>"""
    (HERE / "boundary_affinity_axis.html").write_text(html)
    print("intended", vals["intended"], "coded", vals["coded"], "by batch", by_batch, grad_note)
    print("distinct values on the path: lossA", len(set(la)), "lossB", len(set(lb)), "MSE", len(set(lm)))
    print("wrote", HERE / "boundary_affinity_axis.html")


if __name__ == "__main__":
    main()
