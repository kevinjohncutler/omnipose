"""OpenSimplex illumination field (CPU augmentation path, the opensimplex package) vs the GPU path's field
(transforms/augment_gpu.py, which runs the GPU port in ocdkit.noise.simplex): the per-field maximum difference
for the same seeds and scales, plus pictures and statistics, 2D and 3D, at fixed frequency scales fs and at the
training mix of scales.

    python scripts/compare_illumination_noise.py --out figures/illumination_noise

Both fields are made exactly as training makes them, with the same seed and fs per field:
    CPU: rescale(OpenSimplex(seed).noiseNarray(*[arange(s) / fs ...])), plus the dim > 2 contrast correction
    GPU: augment_gpu._smooth_field(tyx, fs), seeds drawn from the torch host RNG as it draws them
Writes PNGs, stats.json, and a self-contained index.html into --out.
"""
import argparse, base64, io, json, math, os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from opensimplex import OpenSimplex

from omnipose.transforms import augment as A
from omnipose.transforms import augment_gpu as G

plt.rcParams.update({"figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
                     "axes.edgecolor": "gray", "axes.labelcolor": "gray", "xtick.color": "gray",
                     "ytick.color": "gray", "text.color": "gray", "axes.titlecolor": "gray", "font.size": 10,
                     "legend.frameon": False})
C_SIM, C_GPU = "#e69f00", "#56b4e9"
DEV = torch.device("cuda")


# ---------------------------------------------------------------- the two fields, as training makes them
def simplex_fields(tyx, fs_list, seeds):
    dim = len(tyx)
    out = []
    for seed, fs in zip(seeds, fs_list):
        sx = OpenSimplex(seed=int(seed))
        coords = [np.arange(0, s, dtype=np.float32) / np.float64(fs) for s in tyx[::-1]]
        f = A.rescale(getattr(sx, A._SIMPLEX_NOISE[dim])(*coords))
        if dim > 2:
            f = np.clip(0.5 + (f - 0.5) * np.sqrt(dim / 2), 0, 1)
        out.append(np.asarray(f, np.float32))
    return np.stack(out)


def gpu_fields(tyx, fs_list, seed):
    """The GPU path's fields and the seeds it drew (the same host RNG draw as in _smooth_field)."""
    torch.manual_seed(seed)
    seeds = torch.randint(0, 2 ** 31, (len(fs_list),)).tolist()
    torch.manual_seed(seed)
    fs = torch.tensor(fs_list, dtype=torch.float32, device=DEV)[:, None]
    return G._smooth_field(tyx, fs)[:, 0].reshape(len(fs_list), *tyx).cpu().numpy(), seeds


# ---------------------------------------------------------------- per-field statistics
def acf_radial(f):
    """Radially averaged autocorrelation (normalized to 1 at lag 0), lags 0..max."""
    x = torch.as_tensor(f, device=DEV, dtype=torch.float32)
    x = x - x.mean()
    dims = tuple(range(x.dim()))
    pad = [2 * s for s in x.shape]
    X = torch.fft.rfftn(x, s=pad)
    ac = torch.fft.irfftn(X.abs() ** 2, s=pad)
    n = torch.fft.irfftn(torch.fft.rfftn(torch.ones_like(x), s=pad).abs() ** 2, s=pad)   # overlap counts
    ac = ac / n.clamp(min=1)
    ac = ac / ac.flatten()[0]
    grids = torch.meshgrid(*[torch.fft.fftfreq(p, 1 / p, device=DEV) for p in pad], indexing="ij")
    r = torch.sqrt(sum(g ** 2 for g in grids))
    rmax = min(x.shape) // 2
    rb = r.round().long().flatten()
    keep = rb <= rmax
    s = torch.zeros(rmax + 1, device=DEV).index_add_(0, rb[keep], ac.flatten()[keep])
    c = torch.zeros(rmax + 1, device=DEV).index_add_(0, rb[keep], torch.ones_like(ac.flatten()[keep]))
    return (s / c).cpu().numpy()


def axis_acf(f, ax, lag):
    x = f - f.mean()
    a = np.take(x, range(0, x.shape[ax] - lag), axis=ax)
    b = np.take(x, range(lag, x.shape[ax]), axis=ax)
    return float((a * b).mean() / x.var())


def half_width(acf):
    i = np.argmax(acf <= 0.5)
    if acf[i] > 0.5:
        return float("nan")
    return float(i - 1 + (acf[i - 1] - 0.5) / (acf[i - 1] - acf[i]))


def power_radial(f, nbins=40):
    x = torch.as_tensor(f, device=DEV, dtype=torch.float32)
    x = x - x.mean()
    P = torch.fft.fftn(x).abs() ** 2 / x.numel()
    grids = torch.meshgrid(*[torch.fft.fftfreq(s, device=DEV) for s in x.shape], indexing="ij")
    k = torch.sqrt(sum(g ** 2 for g in grids)).flatten()                 # cycles per pixel
    return k.cpu().numpy(), P.flatten().cpu().numpy()


def peaks_per_fs2(f, fs):
    """Bright blobs: connected regions of 3^D local maxima (a clipped plateau at 1 counts once), away from the
    border, per fs^dim."""
    from scipy import ndimage
    x = torch.as_tensor(f, device=DEV)[None, None]
    pool = (F.max_pool2d if x.dim() == 4 else F.max_pool3d)(x, 3, 1, 1)
    m = (x == pool)[0, 0].cpu().numpy()
    lab, n = ndimage.label(m, structure=np.ones((3,) * f.ndim))
    inner = lab[(slice(1, -1),) * f.ndim]
    count = len(np.unique(inner[inner > 0]))
    area = np.prod([s - 2 for s in f.shape]) / fs ** f.ndim
    return float(count / area)


def local_contrast_cv(f, fs):
    """How uneven the local contrast is: coefficient of variation of the SD in fs-sized windows (half-overlapping)."""
    x = torch.as_tensor(f, device=DEV, dtype=torch.float32)[None, None]
    k = int(max(3, min(round(fs), min(f.shape) // 2)))
    pool = F.avg_pool2d if f.ndim == 2 else F.avg_pool3d
    m = pool(x, k, max(1, k // 2)); m2 = pool(x * x, k, max(1, k // 2))
    sd = (m2 - m * m).clamp(min=0).sqrt().flatten()
    return float(sd.std() / sd.mean().clamp(min=1e-8))


def roughness(f, fs):
    g = np.gradient(f)
    gm = np.sqrt(sum(gi ** 2 for gi in g))
    return float(gm.mean() * fs / max(f.std(), 1e-8))


def field_stats(f, fs):
    acf = acf_radial(f)
    hw = half_width(acf)
    return dict(mean=float(f.mean()), sd=float(f.std()), p05=float(np.percentile(f, 5)), p95=float(np.percentile(f, 95)),
                clip=float(((f <= 0) | (f >= 1)).mean()), corr_len_fs=hw / fs, peaks_fs2=peaks_per_fs2(f, fs),
                rough=roughness(f, fs), lcv=local_contrast_cv(f, fs),
                aniso=axis_acf(f, f.ndim - 1, max(1, round(hw))) - axis_acf(f, f.ndim - 2, max(1, round(hw)))
                if not math.isnan(hw) else float("nan"),
                acf=acf)


# ---------------------------------------------------------------- statistics between the two methods
def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    v = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, v, side="right") / len(a)
    cdf_b = np.searchsorted(b, v, side="right") / len(b)
    D = float(np.abs(cdf_a - cdf_b).max())
    n = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * D
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return D, float(min(max(p, 0.0), 1.0))


def boot_diff(a, b, rel, n=4000, seed=0):
    """Paired bootstrap 90% CI of mean(b) - mean(a), or of mean(b) / mean(a) - 1 if rel (TOST at alpha 0.05).
    Field i of both methods has the same seed and fs, so the pairs are resampled together."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ia = rng.integers(0, len(a), (n, len(a)))
    ib = ia
    ma, mb = a[ia].mean(1), b[ib].mean(1)
    d = mb / ma - 1 if rel else mb - ma
    point = b.mean() / a.mean() - 1 if rel else b.mean() - a.mean()
    return float(point), float(np.percentile(d, 5)), float(np.percentile(d, 95))


# Equivalence margins: how different the GPU field may be and still be "the same" for augmentation.
# (relative=True: margin on the ratio of means minus 1)
METRICS = [
    ("corr_len_fs", "correlation half-width / fs", True, 0.10),
    ("sd", "per-field SD", False, 0.03),
    ("mean", "per-field mean", False, 0.03),
    ("peaks_fs2", "bright blobs per fs^2", True, 0.15),
    ("rough", "roughness |grad f| fs / SD", True, 0.15),
    ("lcv", "unevenness of local contrast (CV of SD in fs windows)", True, 0.15),
    ("aniso", "anisotropy (ACF x - ACF y at the half-width)", False, 0.05),
]


def compare(sim, gpu):
    rows = []
    for key, name, rel, margin in METRICS:
        a = np.array([s[key] for s in sim]); b = np.array([s[key] for s in gpu])
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        point, lo, hi = boot_diff(a, b, rel)
        D, p = ks(a, b)
        rows.append(dict(metric=name, key=key, simplex=float(np.median(a)), gpu=float(np.median(b)),
                         sim_mean=float(a.mean()), gpu_mean=float(b.mean()), diff=point, ci_lo=lo, ci_hi=hi,
                         margin=margin, relative=rel, equivalent=bool(-margin < lo and hi < margin), ks_D=D, ks_p=p))
    return rows


# ---------------------------------------------------------------- pictures
def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def gallery(sim, gpu, title, k=5):
    fig, axs = plt.subplots(2, k, figsize=(2.1 * k, 4.4))
    for j in range(k):
        for r, (arr, name) in enumerate(((sim, "OpenSimplex"), (gpu, "GPU port"))):
            a = arr[j] if arr.ndim == 3 else arr[j][arr.shape[1] // 2]
            axs[r, j].imshow(a, cmap="gray", vmin=0, vmax=1)
            axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
            if j == 0:
                axs[r, j].set_ylabel(name)
    fig.suptitle(title)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    return png(fig)


def curves(sim_st, gpu_st, fs, sim, gpu, title):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    # autocorrelation vs lag / fs
    for st, c, name in ((sim_st, C_SIM, "OpenSimplex"), (gpu_st, C_GPU, "GPU port")):
        acf = np.stack([s["acf"] for s in st])
        lag = np.arange(acf.shape[1]) / fs
        m, sd = acf.mean(0), acf.std(0)
        axs[0].plot(lag, m, color=c, label=name); axs[0].fill_between(lag, m - sd, m + sd, color=c, alpha=0.2, lw=0)
    axs[0].axhline(0.5, color="gray", lw=0.6, ls=":")
    axs[0].set_xlim(0, min(3, lag[-1])); axs[0].set_xlabel("lag / fs"); axs[0].set_ylabel("autocorrelation"); axs[0].legend()
    axs[0].set_title("spatial correlation (mean and SD)")
    # power spectrum, normalized
    for arr, c, name in ((sim, C_SIM, "OpenSimplex"), (gpu, C_GPU, "GPU port")):
        ks_, Ps = [], []
        for f in arr:
            k, P = power_radial(f)
            ks_.append(k * fs); Ps.append(P / P.sum())
        k = np.concatenate(ks_); P = np.concatenate(Ps)
        bins = np.logspace(np.log10(0.05), np.log10(min(5, k.max())), 30)
        idx = np.digitize(k, bins)
        y = np.array([P[idx == i].mean() if (idx == i).any() else np.nan for i in range(1, len(bins))])
        xc = np.sqrt(bins[1:] * bins[:-1])
        axs[1].loglog(xc, y, color=c, label=name)
    axs[1].set_xlabel("frequency (cycles per fs)"); axs[1].set_ylabel("share of variance per mode")
    axs[1].set_title("power spectrum (variance-normalized)"); axs[1].legend()
    # pixel values
    bins = np.linspace(0, 1, 51)
    axs[2].hist(sim.ravel(), bins, density=True, histtype="step", color=C_SIM, lw=1.5, label="OpenSimplex")
    axs[2].hist(gpu.ravel(), bins, density=True, histtype="step", color=C_GPU, lw=1.5, label="GPU port")
    axs[2].set_xlabel("field value"); axs[2].set_ylabel("density"); axs[2].set_title("pixel values (pooled)"); axs[2].legend()
    fig.suptitle(title)
    fig.subplots_adjust(wspace=0.3)
    return png(fig)


def on_image(img, sim, gpu, title):
    """A training crop times the illumination multiplier, as augmentation applies it (min_factor 0.5)."""
    mf = 0.5
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.4))
    for ax, arr, name in zip(axs, (None, sim, gpu), ("crop", "x OpenSimplex field", "x GPU port field")):
        a = img if arr is None else (img + mf) / (img.max() + mf) * (mf + (1 - mf) * arr)
        ax.imshow(a, cmap="gray"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(name)
    fig.suptitle(title)
    return png(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/illumination_noise")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    cases = []
    # 2D: fixed scales across the training range (object diameter ~7 to 20 px x jitter 1 to 10), and the training mix
    tri = lambda n, d: d * rng.triangular(1, 1, 10, n)                    # noqa: E731
    specs = [("2D, fs = 12 px", (224, 224), np.full(a.n, 12.0)),
             ("2D, fs = 40 px", (224, 224), np.full(a.n, 40.0)),
             ("2D, fs = 120 px", (224, 224), np.full(a.n, 120.0)),
             ("2D, training mix (diameter 14 px x triangular(1, 1, 10))", (224, 224), tri(2 * a.n, 14.0)),
             ("3D, fs = 8 voxels (64^3)", (64, 64, 64), np.full(a.n // 2, 8.0)),
             ("3D, fs = 24 voxels (64^3)", (64, 64, 64), np.full(a.n // 2, 24.0)),
             ("3D, training mix (diameter 8 x triangular(1, 1, 10))", (64, 64, 64), tri(a.n, 8.0))]
    for ci, (title, tyx, fs) in enumerate(specs):
        fs = fs.astype(np.float32).astype(np.float64)                    # the GPU path's fs is float32
        gpu, seeds = [], []
        for i in range(0, len(fs), 50):
            g, s = gpu_fields(tyx, fs[i:i + 50].tolist(), seed=1000 * ci + i)
            gpu.append(g)
            seeds += s
        gpu = np.concatenate(gpu)
        sim = simplex_fields(tyx, fs.tolist(), seeds)
        maxdiff = np.abs(sim - gpu).reshape(len(fs), -1).max(1)          # per field, same seed and fs
        sim_st = [field_stats(f, s) for f, s in zip(sim, fs)]
        gpu_st = [field_stats(f, s) for f, s in zip(gpu, fs)]
        rows = compare(sim_st, gpu_st)
        fixed = np.allclose(fs, fs[0])
        case = dict(title=title, tyx=list(tyx), n=len(fs), rows=rows, max_abs_diff=float(maxdiff.max()),
                    median_max_abs_diff=float(np.median(maxdiff)),
                    gallery=gallery(sim, gpu, title),
                    curves=curves(sim_st, gpu_st, float(fs[0]), sim, gpu, title) if fixed else None)
        if len(tyx) == 2 and ci == 1:
            case["image_sim"], case["image_gpu"] = sim[0], gpu[0]
        cases.append(case)
        print(title, "equivalent on", sum(r["equivalent"] for r in rows), "of", len(rows),
              f"| max |CPU - GPU| per field: max {maxdiff.max():.2e}, median {np.median(maxdiff):.2e}", flush=True)
    # a real-looking crop: synthetic phase-contrast-like rods if no data is given
    yy, xx = np.mgrid[:224, :224]
    img = np.zeros((224, 224), np.float32)
    for k in range(40):
        cy, cx = rng.uniform(10, 214, 2); ang = rng.uniform(0, np.pi); L = rng.uniform(10, 22)
        d = np.abs((yy - cy) * np.cos(ang) - (xx - cx) * np.sin(ang)) + np.clip(np.abs((yy - cy) * np.sin(ang) + (xx - cx) * np.cos(ang)) - L / 2, 0, None)
        img = np.maximum(img, np.clip(1 - d / 4, 0, 1))
    c1 = cases[1]
    image_png = on_image(img, c1.pop("image_sim"), c1.pop("image_gpu"), "illumination applied to a crop (fs = 40 px, min factor 0.5)")
    json.dump([{k: v for k, v in c.items() if k not in ("gallery", "curves")} for c in cases],
              open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    write_html(cases, image_png, os.path.join(a.out, "index.html"))
    print("wrote", os.path.abspath(os.path.join(a.out, "index.html")))


def write_html(cases, image_png, path):
    rows = []
    for c in cases:
        eq = sum(r["equivalent"] for r in c["rows"])
        fails = ", ".join(r["metric"] for r in c["rows"] if not r["equivalent"]) or "none"
        rows.append(f"<tr><td>{c['title']}</td><td>{c['max_abs_diff']:.1e}</td><td>{c['median_max_abs_diff']:.1e}</td>"
                    f"<td>{eq} of {len(c['rows'])}</td><td>{fails}</td></tr>")
    summary = ("<section><h2>Summary</h2><p>The GPU field is OpenSimplex itself (ocdkit.noise.simplex, a port of "
               "the opensimplex package), so with the same seed and fs the two fields are the same function: the table "
               "gives the largest difference between the CPU and GPU field over all pixels of all fields (float32 "
               "rounding of the field and its rescale), and the statistics below are equivalent by construction.</p>"
               "<table><tr><th>case</th><th>max |CPU - GPU|</th><th>median per-field max</th>"
               "<th>equivalent metrics</th><th>not shown equivalent</th></tr>"
               + "".join(rows) + "</table></section>")
    def table(rows):
        h = ["<table><tr><th>metric</th><th>OpenSimplex (median)</th><th>GPU (median)</th><th>difference of means</th>"
             "<th>90% CI</th><th>margin</th><th>equivalent</th><th>KS D</th></tr>"]
        for r in rows:
            fmt = (lambda v: f"{100 * v:+.1f}%") if r["relative"] else (lambda v: f"{v:+.3f}")
            mg = f"&plusmn;{100 * r['margin']:.0f}%" if r["relative"] else f"&plusmn;{r['margin']:.2f}"
            h.append(f"<tr><td>{r['metric']}</td><td>{r['simplex']:.3f}</td><td>{r['gpu']:.3f}</td><td>{fmt(r['diff'])}</td>"
                     f"<td>{fmt(r['ci_lo'])} to {fmt(r['ci_hi'])}</td><td>{mg}</td>"
                     f"<td class='{'ok' if r['equivalent'] else 'no'}'>{'yes' if r['equivalent'] else 'no'}</td>"
                     f"<td>{r['ks_D']:.2f}</td></tr>")
        h.append("</table>")
        return "".join(h)
    parts = []
    for c in cases:
        parts.append(f"<section><h2>{c['title']}</h2><p class='sub'>{c['n']} fields per method</p>"
                     f"<img src='data:image/png;base64,{c['gallery']}'>")
        if c["curves"]:
            parts.append(f"<img src='data:image/png;base64,{c['curves']}'>")
        parts.append(table(c["rows"]) + "</section>")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Illumination noise: OpenSimplex on the CPU vs the GPU port</title><style>
:root{{--bg:#fafafa;--fg:#171717;--mute:#525252;--line:#e5e5e5;--card:#ffffff;--ok:#15803d;--no:#b91c1c}}
@media (prefers-color-scheme: dark){{:root{{--bg:#171717;--fg:#e5e5e5;--mute:#a3a3a3;--line:#404040;--card:#262626;--ok:#4ade80;--no:#f87171}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:24px;max-width:1300px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:18px 0}}
h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:17px;margin:0}} .sub{{color:var(--mute);margin:2px 0 10px}}
img{{max-width:100%;display:block;margin:10px 0}} table{{border-collapse:collapse;font-size:13px;margin-top:8px}}
td,th{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
th{{color:var(--mute);font-weight:600}} .ok{{color:var(--ok);font-weight:600}} .no{{color:var(--no);font-weight:600}}
</style></head><body><h1>Illumination noise: OpenSimplex on the CPU vs the GPU port</h1>
<p class="sub">Both made exactly as training makes them, with the same seed and fs per field. "Equivalent" means the 90% bootstrap confidence interval of the
difference lies inside the margin (two one-sided tests at alpha 0.05, paired bootstrap over fields). KS D: the largest gap between the two
distributions of the per-field statistic (0 = identical).</p>
{summary}<section><img src='data:image/png;base64,{image_png}'></section>{''.join(parts)}</body></html>"""
    open(path, "w").write(html)


if __name__ == "__main__":
    main()
