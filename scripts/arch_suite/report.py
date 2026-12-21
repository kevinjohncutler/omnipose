"""arch_suite/report.py -- collect run results into a markdown table and an HTML report.

    python scripts/arch_suite/report.py --dataset phase --epochs 300
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "arch_suite"


def load(dataset, epochs):
    runs = []
    for p in sorted((OUT / "runs").glob("*/result.json")):
        try:
            r = json.load(open(p))
        except Exception:  # noqa: BLE001
            continue
        a = r.get("args", {})
        if a.get("dataset") != dataset:
            continue
        if not a.get("eval_only") and epochs and a.get("epochs") != epochs:
            continue
        runs.append(r)
    return runs


def label(r):
    a = r["args"]
    if a.get("eval_only"):
        return f"published {Path(a['pretrained']).name}"
    s = a["arch"] + (" +amp" if a.get("amp") else "") + (f" [{a['tag']}]" if a.get("tag") else "")
    return f"{s} s{a['seed']}"


THR = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def ji(d, per_image=None):
    """Jaccard index summary from a validation dict; falls back to the stored per-image
    matrix (older runs) or, for training checkpoints of older runs, to the 0.9 value."""
    if d.get("ji_curve"):
        c = d["ji_curve"]
    elif per_image:
        c = np.asarray(per_image).mean(0).tolist()
    else:
        return dict(ji80=None, ji90=d.get("ap90"), ji_high=None, curve=None)
    return dict(ji80=c[6], ji90=c[8], ji_high=float(np.mean(c[6:])), curve=c)


def f(v, fmt="{:.3f}"):
    return "n/a" if v is None else fmt.format(v)


def table(runs):
    rows = ["| run | status | params M | JI at IoU 0.8 | JI at IoU 0.9 | mean JI IoU 0.8-0.95 | mean JI IoU 0.5-0.95 | mask thr | flow err deg | dist bias | train min | s/epoch | train VRAM GB | infer ms fp32 | infer ms fp16 | infer VRAM MB fp32 | infer VRAM MB fp16 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        fin = r.get("final") or (r["val"][-1] if r.get("val") else {})
        j = ji(fin, (r.get("per_image_ap") or {}).get("ap") if r.get("final") else None)
        t, b = r.get("train", {}), r.get("bench", {})
        par = r.get("params") or b.get("params")
        rows.append("| " + " | ".join([
            label(r), r.get("status", "?") + ("" if r.get("status") == "completed" or not r.get("val")
                                              else f" (ep {r['val'][-1].get('epoch')})"),
            f(par / 1e6 if par else None, "{:.2f}"),
            f(j["ji80"]), f(j["ji90"]), f(j["ji_high"]), f(fin.get("map")),
            f(fin.get("mask_threshold"), "{:g}"), f(fin.get("flow_deg"), "{:.2f}"), f(fin.get("dist_bias"), "{:+.2f}"),
            f(t.get("minutes"), "{:.1f}"), f(t.get("sec_per_epoch"), "{:.2f}"),
            f(t.get("peak_vram_mb") / 1024 if t.get("peak_vram_mb") else None, "{:.1f}"),
            f(b.get("ms_fp32"), "{:.1f}"), f(b.get("ms_fp16"), "{:.1f}"),
            f(b.get("vram_mb_fp32"), "{:.0f}"), f(b.get("vram_mb_fp16"), "{:.0f}"),
        ]) + " |")
    return "\n".join(rows)


def figure(runs, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
                         "axes.edgecolor": "gray", "axes.labelcolor": "gray", "xtick.color": "gray",
                         "ytick.color": "gray", "text.color": "gray", "legend.frameon": False,
                         "font.size": 9})
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.4))
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(runs):
        v = r.get("val", [])
        if not v or r["args"].get("eval_only"):
            continue
        ep = [x["epoch"] for x in v]
        c = cmap(i % 10)
        ls = "--" if r["args"].get("amp") else "-"
        j90 = [ji(x)["ji90"] for x in v]
        fin = r.get("final")
        if fin:
            cur = ji(fin, (r.get("per_image_ap") or {}).get("ap"))["curve"]
            if cur:
                axs[0].plot(THR, cur, ls, color=c, marker="o", ms=3, label=label(r))
        axs[1].plot(ep, j90, ls, color=c, marker="o", ms=3, label=None if fin else label(r))
        axs[2].plot([x.get("train_minutes", np.nan) for x in v], j90, ls, color=c, marker="o", ms=3)
        if r.get("epoch_loss"):
            el = np.asarray(r["epoch_loss"])
            k = max(1, len(el) // 60)
            axs[3].plot(np.arange(len(el))[::k], np.convolve(el, np.ones(k) / k, "same")[::k], ls, color=c)
    for r in ref:
        fin = r.get("final", {})
        jr = ji(fin, (r.get("per_image_ap") or {}).get("ap"))
        if jr["curve"]:
            axs[0].plot(THR, jr["curve"], ":", color="gray", lw=1.2, label=label(r))
        if jr["ji90"] is not None:
            axs[1].axhline(jr["ji90"], color="gray", lw=0.8, ls=":")
            axs[2].axhline(jr["ji90"], color="gray", lw=0.8, ls=":")
    axs[0].axvspan(0.8, 0.95, color="gray", alpha=0.12, lw=0)
    for ax, (xl, yl) in zip(axs, [("IoU matching threshold (final model; shaded: IoU 0.8 and above)", "Jaccard index"),
                                  ("epoch", "Jaccard index at IoU 0.9 (held-out)"),
                                  ("training minutes (validation excluded)", "Jaccard index at IoU 0.9"),
                                  ("epoch", "training loss")]):
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(fontsize=7, loc="lower left")
    fig.subplots_adjust(left=0.04, right=0.995, bottom=0.13, top=0.97, wspace=0.22)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


CSS = """
:root{--bg:#fafafa;--fg:#262626;--mut:#737373;--line:#e5e5e5;--card:#fff}
@media (prefers-color-scheme: dark){:root{--bg:#171717;--fg:#e5e5e5;--mut:#a3a3a3;--line:#404040;--card:#262626}}
body{background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,system-ui,sans-serif;margin:2rem auto;max-width:1500px;padding:0 1.5rem}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}p{color:var(--mut)}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:var(--card)}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--mut);font-weight:600}img{width:100%;background:var(--card);border:1px solid var(--line);border-radius:6px}
"""


def md_to_html(md):
    lines = [ln for ln in md.splitlines() if ln.strip()]
    hdr = [c.strip() for c in lines[0].strip("|").split("|")]
    body = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in hdr) + "</tr>"
    for r in body:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return h + "</table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="phase")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--no_html", action="store_true")
    a = ap.parse_args()
    runs = load(a.dataset, a.epochs)
    ref = [r for r in runs if r["args"].get("eval_only")]
    runs = sorted(runs, key=lambda r: (not r["args"].get("eval_only"), r["args"].get("arch", ""),
                                       r["args"].get("amp", False), r["args"].get("seed", 0)))
    md = table(runs)
    print(md)
    if a.no_html or not runs:
        return
    png = figure(runs, ref)
    html = (f"<!doctype html><meta charset='utf-8'><title>Omnipose architecture suite: {a.dataset}</title>"
            f"<style>{CSS}</style><h1>Omnipose architecture suite: {a.dataset}, {a.epochs} epochs</h1>"
            "<p>Every run uses the real training loop with identical data order and augmentation; only the "
            "network differs. Scores are on the held-out split, segmented with the same settings for every "
            "run. The metric is the Jaccard index, TP / (TP + FP + FN), per image and averaged with equal "
            "weight, against the IoU matching threshold; the high-IoU range (0.8 and above) is what "
            "matters for quantitative work. Dotted gray marks the published weights. Dashed curves are "
            "mixed precision.</p>"
            f"<img src='data:image/png;base64,{png}'><h2>Final results</h2>{md_to_html(md)}")
    out = OUT / f"report_{a.dataset}_e{a.epochs}.html"
    out.write_text(html)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
