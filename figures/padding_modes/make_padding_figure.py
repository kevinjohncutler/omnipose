"""What the three augmentation padding modes do when a rotated, zoomed-out crop reaches past the image edge.

Uses scipy.ndimage.affine_transform, which is what the CPU augmentation path calls (ocdkit do_warp), with the
three modes training picked from before PAD_MODES became mirror only: 'constant' (zeros), 'nearest' (repeat the edge pixel), 'mirror' (reflect).
Writes index.html next to this script.
"""
import base64, io, os

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import affine_transform

plt.rcParams.update({"figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
                     "axes.edgecolor": "gray", "text.color": "gray", "axes.titlecolor": "gray", "font.size": 11})
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "docs", "test_files")

img = tifffile.imread(os.path.join(ROOT, "e1t1_crop.tif")).astype(np.float32)
if img.ndim > 2:
    img = img[..., 0] if img.shape[-1] < img.shape[0] else img[0]
lbl = tifffile.imread(os.path.join(ROOT, "masks", "e1t1_crop_cp_masks.tif")).astype(np.int32)
img = (img - np.percentile(img, 0.5)) / (np.percentile(img, 99.5) - np.percentile(img, 0.5))
img = np.clip(img, 0, 1)

# a crop zoomed out by 1.8x and rotated by 25 degrees, centered on the image: it reads well past every edge
S = np.array(img.shape, float)
tyx = tuple(int(s) for s in img.shape)
theta = np.deg2rad(25)
rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
M_inv = rot * 1.8                                  # output pixel -> source pixel
offset = S / 2 - M_inv @ (np.array(tyx) / 2)

# where the source image's border lands in the crop
corners = np.array([[0, 0], [0, S[1] - 1], [S[0] - 1, S[1] - 1], [S[0] - 1, 0], [0, 0]])
border = (np.linalg.inv(M_inv) @ (corners - offset).T).T

rng = np.random.default_rng(3)
colors = np.vstack([[0, 0, 0], rng.uniform(0.25, 1, (int(lbl.max()) + 1, 3))])

modes = [("constant", "zeros"), ("nearest", "repeat the edge pixel"), ("mirror", "reflect")]
fig, axs = plt.subplots(2, 3, figsize=(13, 9))
for j, (mode, what) in enumerate(modes):
    im = affine_transform(img, M_inv, offset=offset, output_shape=tyx, order=1, mode=mode)
    lb = affine_transform(lbl, M_inv, offset=offset, output_shape=tyx, order=0, mode=mode)
    axs[0, j].imshow(im, cmap="gray", vmin=0, vmax=1)
    axs[1, j].imshow(colors[lb])
    for r in range(2):
        axs[r, j].plot(border[:, 1], border[:, 0], color="#e69f00", lw=1.2, ls="--")
        axs[r, j].set_xlim(-0.5, tyx[1] - 0.5); axs[r, j].set_ylim(tyx[0] - 0.5, -0.5)
        axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
    axs[0, j].set_title(f"mode='{mode}': {what}")
axs[0, 0].set_ylabel("image", color="gray"); axs[1, 0].set_ylabel("labels", color="gray")
fig.subplots_adjust(wspace=0.03, hspace=0.06)
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", transparent=True); plt.close(fig)
b64 = base64.b64encode(buf.getvalue()).decode()

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Augmentation padding modes</title><style>
:root{{--bg:#fafafa;--fg:#171717;--mute:#525252;--line:#e5e5e5;--card:#fff}}
@media (prefers-color-scheme: dark){{:root{{--bg:#171717;--fg:#e5e5e5;--mute:#a3a3a3;--line:#404040;--card:#262626}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,system-ui,sans-serif;margin:0;padding:24px;max-width:1300px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:16px 0}}
h1{{font-size:22px;margin:0 0 6px}} p{{margin:6px 0}} .mute{{color:var(--mute)}} img{{max-width:100%}}
table{{border-collapse:collapse;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:4px 12px;text-align:left}}
</style></head><body><h1>What the augmentation padding modes do</h1>
<p class="mute">One crop of a test image (docs/test_files/e1t1_crop.tif), zoomed out 1.8x and rotated 25 degrees so it
reads past the image on every side, warped with scipy's affine_transform as the CPU augmentation does. The dashed
line is the edge of the original image; everything outside it is padding.</p>
<section><img src="data:image/png;base64,{b64}"></section>
<section><table><tr><th>mode</th><th>CPU path (dataloader workers, normal training)</th><th>GPU paths (old per-crop, new batched)</th></tr>
<tr><td>constant</td><td>zeros</td><td>zeros</td></tr>
<tr><td>nearest</td><td>repeats the edge pixel outward: streaks, and cells cut by the edge become long bars</td><td>reflect</td></tr>
<tr><td>mirror</td><td>reflect</td><td>reflect</td></tr></table>
<p class="mute">Training picked one of the three modes per crop with equal odds; it now pads by mirroring only (PAD_MODES).</p></section></body></html>"""
out = os.path.join(HERE, "index.html")
open(out, "w").write(html)
print(out)
