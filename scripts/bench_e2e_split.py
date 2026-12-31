"""bench_e2e_split -- how eval() wall time splits between the network and mask reconstruction.

For each test image (and a 2x2 mosaic of it, to see scaling) reports:
  net      : bare model.net forward on the padded tensor (fp32, and fp16 autocast)
  fields   : model.eval(..., compute_masks=False)   (I/O prep + network + field export)
  full     : model.eval(..., compute_masks=True) for two reconstruction settings
Also reports how much fp16 changes the predicted fields on real weights.

    python -u scripts/bench_e2e_split.py --out outputs/bench_arch/e2e_cuda.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from omnipose import io, models, transforms
from omnipose.transforms import normalize99

BASE = dict(channels=None, mask_threshold=-2, flow_threshold=0, transparency=True,
            omni=True, resample=True, verbose=False, tile=False, niter=None,
            augment=False, show_progress=False)
RECON = {
    "affinity_seg": dict(affinity_seg=True, cluster=True),
    "euler+cluster": dict(affinity_seg=False, cluster=True),
    "euler": dict(affinity_seg=False, cluster=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bact_phase_affinity")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev_sync = (torch.cuda.synchronize if torch.cuda.is_available()
                else torch.mps.synchronize if torch.backends.mps.is_available()
                else (lambda: None))

    def best(fn, reps=args.reps):
        fn()
        dev_sync()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            dev_sync()
            ts.append(time.perf_counter() - t)
        return 1e3 * float(np.median(ts))

    model = models.OmniModel(gpu=True, model_type=args.model)
    net, dev = model.net, model.device
    net.eval()

    root = Path(__file__).resolve().parents[1] / "docs" / "test_files"
    files = sorted(p for p in root.iterdir() if p.suffix.lower() in {".tif", ".tiff", ".png"})
    rows = []
    for f in files:
        img = io.imread(str(f))
        img = transforms.move_min_dim(img)
        if img.ndim > 2:
            img = np.mean(img, axis=-1)
        img = normalize99(img).astype(np.float32)
        for tag, im in ((f.stem, img), (f.stem + " x4 mosaic", np.tile(img, (2, 2)))):
            H, W = im.shape
            Hp, Wp = 16 * int(np.ceil(H / 16)) + 16, 16 * int(np.ceil(W / 16)) + 16
            x = torch.zeros(1, model.nchan, Hp, Wp, device=dev)
            x[0, 0, :H, :W] = torch.from_numpy(im).to(dev)
            with torch.inference_mode():
                t_net = best(lambda: net(x))
                dt = dev.type
                try:
                    with torch.autocast(dt, dtype=torch.float16):
                        t_net16 = best(lambda: net(x))
                        y16 = net(x)[0].float()
                    y32 = net(x)[0]
                    d = (y16 - y32)[0, :, :H, :W]
                    D = model.dim
                    fid = dict(
                        flow_max_abs=float(d[:D].abs().max()),
                        flow_rms=float(d[:D].pow(2).mean().sqrt()),
                        flow_scale_rms=float(y32[0, :D, :H, :W].pow(2).mean().sqrt()),
                        dist_max_abs=float(d[D].abs().max()),
                        fg_flip_frac=float(((y16[0, D, :H, :W] > -2) != (y32[0, D, :H, :W] > -2)).float().mean()),
                    )
                except Exception as e:  # noqa: BLE001
                    t_net16, fid = None, dict(err=repr(e)[:100])
            t_fields = best(lambda: model.eval(im, compute_masks=False, **BASE))
            row = dict(image=tag, shape=[H, W], net_fp32=t_net, net_fp16=t_net16,
                       fields=t_fields, fp16_fidelity=fid)
            for name, kw in RECON.items():
                try:
                    res = [None]

                    def run():
                        res[0] = model.eval(im, compute_masks=True, **BASE, **kw)
                    row[name] = best(run)
                    row[name + "_ncells"] = int(np.max(res[0].masks))
                except Exception as e:  # noqa: BLE001
                    row[name] = None
                    row[name + "_err"] = repr(e)[:100]
            rows.append(row)
            print(json.dumps(row), flush=True)

    print("\n| image | H x W | cells | net fp32 | net fp16 | eval, no masks | eval affinity_seg | eval euler+cluster | eval euler | net share of affinity eval |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    f1 = lambda v: "n/a" if v is None else f"{v:.0f}"
    for r in rows:
        full = r.get("affinity_seg")
        share = f"{100 * r['net_fp32'] / full:.0f}%" if full else "n/a"
        print(f"| {r['image']} | {r['shape'][0]} x {r['shape'][1]} | {r.get('affinity_seg_ncells', 'n/a')} | "
              f"{r['net_fp32']:.1f} | {f1(r['net_fp16']) if r['net_fp16'] is None else format(r['net_fp16'], '.1f')} | "
              f"{f1(r['fields'])} | {f1(full)} | {f1(r.get('euler+cluster'))} | {f1(r.get('euler'))} | {share} |")
    if args.out:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(rows, fh, indent=1)
        print("\nwrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
