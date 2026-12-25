"""arch_suite/run.py -- train ONE architecture on ONE dataset and score it on held-out images.

Every run goes through the real `OmniModel.train` loop (same loss, augmentation,
schedule, and per-epoch data order), with only `model.net` swapped. During
training a hook segments the held-out set every `--eval_every` epochs and records
average precision, so architectures can be compared at equal epochs and at equal
wall time. At the end the run records training speed, peak training VRAM, and
inference latency / peak VRAM of the trained network.

    python -u scripts/arch_suite/run.py --dataset phase --arch lite16x2 --epochs 300 --seed 0
    python -u scripts/arch_suite/run.py --dataset phase --eval_only --pretrained bact_phase_affinity

Outputs: outputs/arch_suite/runs/<run name>/{result.json, model_final.pth, log.txt}
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nets  # noqa: E402

ROOT = Path(os.environ.get("OMNI_DATA_ROOT", Path.home() / "DataDrive"))
OUT = Path(os.environ.get("ARCH_SUITE_OUT", HERE.parents[1] / "outputs" / "arch_suite" / "runs"))

_RODS = os.environ.get("OMNI_RODS3D_ROOT", "~/3d_seg_datasets")
_SIM3D = os.environ.get("OMNI_SIM3D_ROOT", "~/sim3d")      # simulated light-sheet exports
DATASETS = {
    # gold standard 2D phase contrast (published bact_phase train/test split)
    "phase": dict(train="omnipose_all/phase/train_sorted", val="omnipose_all/phase/test_sorted",
                  dim=2, nchan=1, nclasses=2, batch_size=32, lr=0.2, symmetry_weight=1.0),
    "fluor": dict(train="omnipose_all/fluor/train_sorted", val="omnipose_all/fluor/test_sorted",
                  dim=2, nchan=1, nclasses=2, batch_size=32, lr=0.2, symmetry_weight=1.0),
    # Same folders after the wiggins duplicates were removed (2026-12-16, see omnipose_all/fluor/README.md).
    # A separate key so runs on the clean split never share a name with the earlier leaked "fluor" runs.
    "fluordd": dict(train="omnipose_all/fluor/train_sorted", val="omnipose_all/fluor/test_sorted",
                    dim=2, nchan=1, nclasses=2, batch_size=32, lr=0.2, symmetry_weight=1.0),
    # true 3D: packed rods, light-sheet (BCM3D 2.0 simulations + experimental volumes).
    # Settings follow the June 2026 run (lr 0.1, batch 2, no symmetry term); the crop is
    # 32 x 128 x 128 instead of 24 x 128 x 128 so half-resolution trunks divide evenly.
    # Validation = 4 volumes held out of the training folder (2 E. coli, 2 S. oneidensis),
    # which share the registered ground truth. The BCM3D "testing" volumes are kept as a
    # second dataset below: the June model scores AP50 0.24 / AP75 0.00 on them, which
    # points at a raw/ground-truth offset there, so they are a weak yardstick.
    "rods3d": dict(train=f"{_RODS}/packed_rod_train_v2", one_level_down=False,
                   holdout=("ec_7_", "ec_9_", "so_9_", "so_10_"),
                   dim=3, nchan=1, nclasses=3, batch_size=2, lr=0.1, symmetry_weight=0.0,
                   tyx=(32, 128, 128)),
    # Simulated light-sheet volumes (sim3d, v3: sparse "wide" + dense monolayer rods,
    # 160 x 224 x 224). Ground truth is exact, so high-IoU Jaccard is meaningful in 3D.
    # Crop/batch follow the earlier 3D training on this data (64^3, batch 4). Validation
    # uses a 64-plane slab around the cells of each test volume so that un-tiled inference
    # of the shipped network fits next to training on one GPU.
    "sim3d": dict(train=f"{_SIM3D}/training_export_488psf_v3/train",
                  val=f"{_SIM3D}/training_export_488psf_v3/test",
                  one_level_down=False, dim=3, nchan=1, nclasses=2, batch_size=4, lr=0.1,
                  symmetry_weight=0.0, tyx=(64, 64, 64), val_slab=64),
    # v4: the same sparse volumes, dense volumes regenerated without carved or fragmented labels
    # (gen_dense_v4.py, 2026-12-16).
    "sim3dv4": dict(train=f"{_SIM3D}/training_export_488psf_v4/train",
                    val=f"{_SIM3D}/training_export_488psf_v4/test",
                    one_level_down=False, dim=3, nchan=1, nclasses=2, batch_size=4, lr=0.1,
                    symmetry_weight=0.0, tyx=(64, 64, 64), val_slab=64),
    # v5: the same sparse volumes, dense volumes with pressed (touching, flat-interface) cells and no
    # carved or fragmented labels (gen_dense_v4.make_dense_masks_pressed).
    "sim3dv5": dict(train=f"{_SIM3D}/training_export_488psf_v5/train",
                    val=f"{_SIM3D}/training_export_488psf_v5/test",
                    one_level_down=False, dim=3, nchan=1, nclasses=2, batch_size=4, lr=0.1,
                    symmetry_weight=0.0, tyx=(64, 64, 64), val_slab=64),
    # WebGPU light-sheet set: physics-settled masks from wgpu_sim.html (collision-checked), re-rendered with the
    # measured sheared 488 PSF. This is the data of the 488 PSF light-sheet model.
    # v3, v4 and v5 above came from a Python prototype with no collision check and should not be used.
    "sim3dwgpu": dict(train=f"{_SIM3D}/training_export_488psf/train",
                      val=f"{_SIM3D}/training_export_488psf/test",
                      one_level_down=False, dim=3, nchan=1, nclasses=2, batch_size=4, lr=0.1,
                      symmetry_weight=0.0, tyx=(64, 64, 64), val_slab=64),
    # Simulated 2D fluorescence (halo simulation), exact ground truth, own holdout.
    "sim2d": dict(train="omnipose_all/VCC_subset/simulated_halo_v1",
                  val="omnipose_all/VCC_subset/simulated_halo_v1_holdout",
                  one_level_down=False, dim=2, nchan=1, nclasses=2, batch_size=32, lr=0.2,
                  symmetry_weight=1.0, allow_blank_masks=True),
    "rods3d_bcmtest": dict(train=f"{_RODS}/packed_rod_train_v2",
                   val=f"{_RODS}/BCM3D_2.0_osf_m4637/Model_simulatedData_and_E.coli/testing/cytosol",
                   val_suffix=("_raw.tif", "_gt.tif"), one_level_down=False,
                   dim=3, nchan=1, nclasses=3, batch_size=2, lr=0.1, symmetry_weight=0.0,
                   tyx=(32, 128, 128)),
}


def dpath(p):
    return Path(p).expanduser() if str(p).startswith("~") else ROOT / p
THRESH = np.round(np.arange(0.5, 1.0, 0.05), 2)

# Ablations of the shipped UnetND itself (to find which ingredient matters)
UNET_VARIANTS = {
    "unet": dict(arch="unet"),
    "unet-nostyle": dict(arch="unet", style_on=False),
    "unet-nores": dict(arch="unet", residual_on=False),
    "unet-zeropad": dict(arch="unet"),
    # symmetry-equivariant U-Net (networks/equivariant.py); width: same-channels, between (2x), same-params
    **{f"eq-{g}{suffix}": dict(arch="eq-unet", group=g, eq_width=w)
       for g in ("d4", "d4z2", "flips")
       for suffix, w in (("", "same-channels"), ("-between", "between"), ("-sameparams", "same-params"))},
}


def make_model(a, cfg):
    """OmniModel with the requested network (shipped variant or nets.py candidate)."""
    from omnipose import models
    kw = dict(UNET_VARIANTS.get(a.arch, {}))
    if kw.get("arch") == "eq-unet" and getattr(a, "eq_backend", None):
        kw["eq_backend"] = a.eq_backend
    model = models.OmniModel(gpu=True, pretrained_model=False, model_type=None, nclasses=cfg["nclasses"],
                             nchan=cfg["nchan"], dim=cfg["dim"], omni=True,
                             allow_blank_masks=cfg.get("allow_blank_masks", False), **kw)
    if a.arch == "unet-zeropad":
        for m in model.net.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)):
                m.padding_mode = "zeros"
    if a.arch not in UNET_VARIANTS:
        model.net = nets.build(a.arch, cfg["nchan"], model.nclasses, cfg["dim"], init=a.init).to(model.device)
    return model


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_name(a):
    if a.eval_only:
        return f"{a.dataset}__ref-{Path(a.pretrained).name}__{a.eval_mode}"
    n = f"{a.dataset}__{a.arch}__e{a.epochs}__b{a.batch_size}__s{a.seed}"
    if a.amp:
        n += "__amp"
    if a.tag:
        n += f"__{a.tag}"
    return n


def load_data(cfg, val_max=None, train_max=None):
    from omnipose import io
    from omnipose.utils import fastremap
    dim = cfg["dim"]
    custom_val = "val_suffix" in cfg or "holdout" in cfg
    out = io.load_train_test_data(str(dpath(cfg["train"])),
                                  test_dir=None if custom_val else str(dpath(cfg["val"])),
                                  image_filter="", mask_filter="_masks",
                                  look_one_level_down=cfg.get("one_level_down", True),
                                  omni=True, do_links=True)
    images, labels, links, names, vimg, vlab, vlinks, vnames = out
    if "holdout" in cfg:
        hold = [i for i, n in enumerate(names) if any(Path(str(n)).name.startswith(h) for h in cfg["holdout"])]
        keep_tr = [i for i in range(len(names)) if i not in set(hold)]
        vimg, vlab, vnames = [images[i] for i in hold], [labels[i] for i in hold], [names[i] for i in hold]
        images, labels = [images[i] for i in keep_tr], [labels[i] for i in keep_tr]
        links, names = [links[i] for i in keep_tr], [names[i] for i in keep_tr]
        assert len(vimg) == len(cfg["holdout"]), f"holdout matched {len(vimg)} volumes"
    elif custom_val:
        import tifffile
        raw_sfx, gt_sfx = cfg["val_suffix"]
        vnames = sorted(str(p) for p in dpath(cfg["val"]).glob("*" + raw_sfx))
        vimg = [tifffile.imread(p) for p in vnames]
        vlab = [tifffile.imread(p[:-len(raw_sfx)] + gt_sfx) for p in vnames]

    def prep(im):
        im = np.squeeze(np.asarray(im))
        while im.ndim > dim:           # drop extra channels: keep the first plane of the smallest axis
            im = np.take(im, 0, axis=int(np.argmin(im.shape)))
        return im.astype(np.float32)

    vimg = [prep(v) for v in vimg]
    vlab = [fastremap.renumber(np.squeeze(np.asarray(v)).astype(np.int32), in_place=False)[0] for v in vlab]
    slab = cfg.get("val_slab")
    if slab:
        for i, (a, b) in enumerate(zip(vimg, vlab)):
            if a.shape == b.shape and a.shape[0] > slab and b.max() > 0:
                w = (b > 0).sum(axis=tuple(range(1, b.ndim))).astype(float)
                c = float((w * np.arange(len(w))).sum() / w.sum())
                z0 = int(np.clip(round(c - slab / 2), 0, a.shape[0] - slab))
                vimg[i] = np.ascontiguousarray(a[z0:z0 + slab])
                vlab[i] = fastremap.renumber(np.ascontiguousarray(b[z0:z0 + slab]), in_place=False)[0]
    keep = [i for i, (a, b) in enumerate(zip(vimg, vlab)) if a.shape == b.shape and b.max() > 0]
    vimg, vlab, vnames = [vimg[i] for i in keep], [vlab[i] for i in keep], [vnames[i] for i in keep]
    if val_max and len(vimg) > val_max:
        idx = np.linspace(0, len(vimg) - 1, val_max).round().astype(int)
        vimg, vlab, vnames = [vimg[i] for i in idx], [vlab[i] for i in idx], [vnames[i] for i in idx]
    if train_max and len(images) > train_max:
        idx = np.linspace(0, len(images) - 1, train_max).round().astype(int)
        images, labels = [images[i] for i in idx], [labels[i] for i in idx]
        links, names = [links[i] for i in idx], [names[i] for i in idx]
    return images, labels, links, names, vimg, vlab, vnames


def eval_kwargs(a):
    kw = dict(channels=None, omni=True, mask_threshold=a.mask_threshold, flow_threshold=0.0,
              tile=False, augment=False, show_progress=False, verbose=False, transparency=False,
              normalize=True, niter=None)
    if a.eval_mode == "affinity":
        kw.update(affinity_seg=True, cluster=True)
    else:
        kw.update(affinity_seg=False, cluster=False)
    return kw


SWEEP_TRAIN = (-2.0, 0.0)                               # mask thresholds scored during training
SWEEP_FINAL = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)  # and at the end
_GT_FIELDS = {}


def gt_fields(model, vlab, dim):
    """Ground-truth flow and distance fields for the held-out labels (computed once)."""
    if "f" not in _GT_FIELDS:
        from omnipose import core
        _np = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)  # noqa: E731
        try:
            out = []
            for lb in vlab:
                r = core.masks_to_flows(lb, use_gpu=True, device=model.device, omni=True, dim=dim)
                T = r.T if getattr(r, "T", None) is not None else r.dists
                out.append((_np(r.mu).astype(np.float32), _np(T).astype(np.float32)))
            _GT_FIELDS["f"] = out
        except Exception as e:  # noqa: BLE001
            print("[val] field ground truth unavailable:", repr(e)[:200], flush=True)
            _GT_FIELDS["f"] = None
    return _GT_FIELDS["f"]


def field_errors(results, vlab, gt):
    """Threshold-free errors of the raw network output against ground-truth fields."""
    deg, bias, mae, fgiou = [], [], [], []
    for r, lb, (mu, T) in zip(results, vlab, gt):
        fl = r.flows[0]
        dP, dist = np.asarray(fl.dP, dtype=np.float32), np.asarray(fl.dist, dtype=np.float32)
        fg = lb > 0
        if dP.shape != mu.shape or not fg.any():
            continue
        d = dist[fg] - T[fg]
        bias.append(float(d.mean()))
        mae.append(float(np.abs(d).mean()))
        g, q = mu[:, fg], dP[:, fg] / 5.0
        gn, qn = np.linalg.norm(g, axis=0), np.linalg.norm(q, axis=0)
        sel = gn > 0.5
        if sel.any():
            cos = (g[:, sel] * q[:, sel]).sum(0) / (gn[sel] * qn[sel] + 1e-6)
            deg.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()))
        pf = dist > 0
        fgiou.append(float((pf & fg).sum() / max(1, (pf | fg).sum())))
    m = lambda x: float(np.mean(x)) if x else None  # noqa: E731
    return dict(flow_deg=m(deg), dist_bias=m(bias), dist_mae=m(mae), fg_iou=m(fgiou))


def validate(model, vimg, vlab, kw, thresholds=(0.0,)):
    """Segment the held-out set at each mask threshold; report the best by the Jaccard
    index at IoU 0.8 (the accuracy cutoff)."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()    # hand cached training blocks back before un-tiled inference
    from omnipose.metrics.scores import average_precision
    t = time.time()
    was_training = model.net.training
    i50, i75, i90 = 0, 5, 8
    hi = THRESH >= 0.8 - 1e-9      # the regime that matters: IoU 0.8 and above
    i80 = int(np.argmin(np.abs(THRESH - 0.8)))
    tot = lambda x: float(x.sum())  # noqa: E731
    sweep, best, best_ap, fields = {}, None, None, {}
    from tolerant import border_filter, ji_curves
    vlab_s = [border_filter(x) for x in vlab]   # paper protocol: small edge masks removed from truth and prediction
    # The network runs once per volume (first threshold); only mask reconstruction depends on the threshold,
    # so the other thresholds reuse that output (eval net_output=; masks bit-identical to separate calls).
    # The outputs wait in host memory: smaller than the masks of every threshold, and off the GPU.
    net_outs = [None] * len(vimg)
    for k, mt in enumerate(thresholds):
        results, preds = [], []
        for j, im in enumerate(vimg):
            r = model.eval(im, **{**kw, "mask_threshold": mt}, net_output=net_outs[j],
                           return_net_output=k == 0 and len(thresholds) > 1)
            if k == 0 and len(thresholds) > 1:
                net_outs[j] = r.net_output
                net_outs[j][:] = [t.cpu() for t in net_outs[j]]   # in place: keeps the batch grouping
            m = np.asarray(r.masks)
            preds.append(np.squeeze(m, 0).astype(np.int32) if m.ndim > im.ndim else m.astype(np.int32))
            if k == 0:
                results.append(r)
        if k == 0:
            gt = gt_fields(model, vlab, vimg[0].ndim)
            if gt is not None:
                try:
                    fields = field_errors(results, vlab, gt)
                except Exception as e:  # noqa: BLE001
                    fields = dict(field_err=repr(e)[:200])
            del results
        preds_s = [border_filter(x) for x in preds]
        ap, tp, fp, fn = average_precision(vlab_s, preds_s, threshold=list(THRESH))
        # `ap` here is TP / (TP + FP + FN) per image: the Jaccard index (JI) at each IoU
        # matching threshold, averaged over images with equal weight, as in the Omnipose paper.
        curve = ap.mean(0)
        v = dict(
            ji80=float(curve[i80]), ji90=float(curve[i90]), ji_high=float(curve[hi].mean()),
            ji_curve=[float(c) for c in curve],
            ap50=float(ap[:, i50].mean()), ap75=float(ap[:, i75].mean()), ap90=float(ap[:, i90].mean()),
            map=float(ap.mean()),
            # pooled over all cells (large images count more), same definition TP/(TP+FP+FN)
            pooled50=tot(tp[:, i50]) / max(1.0, tot(tp[:, i50] + fp[:, i50] + fn[:, i50])),
            pooled75=tot(tp[:, i75]) / max(1.0, tot(tp[:, i75] + fp[:, i75] + fn[:, i75])),
            ncells_pred=int(sum(int(p.max()) for p in preds_s)), ncells_true=int(sum(int(x.max()) for x in vlab_s)),
            border_filter="clean_boundary defaults (3 px, area < 30, half on edge), truth and prediction",
        )
        # boundary-tolerant JI (tolerant.py): one-pixel boundary choices are not charged. band1 = IoU ignoring
        # pixels next to a true boundary; nsd1 = normalized surface Dice at tolerance 1. Same matching rule.
        for name, c in ji_curves(vlab_s, preds_s, THRESH).items():
            cm = c.mean(0)
            v.update({f"{name}_ji80": float(cm[i80]), f"{name}_ji90": float(cm[i90]),
                      f"{name}_ji_high": float(cm[hi].mean()), f"{name}_curve": [float(x) for x in cm]})
        sweep[str(mt)] = v
        if best is None or v["ji80"] > best["ji80"]:
            best, best_ap = dict(v, mask_threshold=mt), ap
    sync()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.net.train(was_training)
    best.update(fields)
    best["sweep"] = {k: dict(ji80=x["ji80"], ji90=x["ji90"], ji_high=x["ji_high"], map=x["map"],
                             ji_curve=x["ji_curve"],
                             **{f"{n}_{m}": x[f"{n}_{m}"] for n in ("band1", "nsd1") for m in ("ji80", "ji90")})
                     for k, x in sweep.items()}
    best["seconds"] = time.time() - t
    return best, best_ap


def dump_preds(model, kw, a, cfg, rdir, vimg, vlab, vnames):
    """Predict the held-out set AND the full training set at mask threshold kw["mask_threshold"]; save images, labels
    and predictions to <run>/preds.npz (keys test/0000/img|lab|pred|name, train/...)."""
    from omnipose.utils import fastremap

    def seg(im):
        m = np.asarray(model.eval(im, **kw).masks)
        return (np.squeeze(m, 0) if m.ndim > im.ndim else m).astype(np.uint16)

    def prep(im):
        im = np.squeeze(np.asarray(im))
        while im.ndim > cfg["dim"]:
            im = np.take(im, 0, axis=int(np.argmin(im.shape)))
        return im.astype(np.float32)
    images, labels, _l, names, *_ = load_data(cfg, a.val_max, None)   # the FULL training set
    timg = [prep(x) for x in images]
    tlab = [fastremap.renumber(np.squeeze(np.asarray(x)).astype(np.int32), in_place=False)[0] for x in labels]
    dump = dict(mask_threshold=kw["mask_threshold"])
    for split, ims, labs, nms in (("test", vimg, vlab, vnames), ("train", timg, tlab, names)):
        for i, (im, lb, nm) in enumerate(zip(ims, labs, nms)):
            dump[f"{split}/{i:04d}/img"] = im.astype(np.float32)
            dump[f"{split}/{i:04d}/lab"] = np.asarray(lb).astype(np.uint16)
            dump[f"{split}/{i:04d}/pred"] = seg(im)
            dump[f"{split}/{i:04d}/name"] = np.array(str(nm))
    np.savez_compressed(rdir / "preds.npz", **dump)
    print("[dump_preds]", rdir / "preds.npz", len(vimg), "test", len(timg), "train", flush=True)


def bench_net(net, dim, nchan, device):
    """Latency and peak VRAM of one forward pass on a fixed input."""
    shape = (1, nchan, 1024, 1024) if dim == 2 else (1, nchan, 128, 128, 128)
    x = torch.randn(shape, device=device)
    net = net.to(device).eval()
    out = dict(input=list(shape), params=int(sum(p.numel() for p in net.parameters())))
    for tag, amp in (("fp32", False), ("fp16", True)):
        try:
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                for _ in range(3):
                    net(x)
                sync()
                ts = []
                for _ in range(10):
                    t = time.perf_counter()
                    net(x)
                    sync()
                    ts.append(time.perf_counter() - t)
                out[f"ms_{tag}"] = 1e3 * float(np.median(ts))
                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    y = net(x)
                    sync()
                    out[f"vram_mb_{tag}"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                    del y
        except Exception as e:  # noqa: BLE001
            out[f"err_{tag}"] = repr(e)[:200]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="phase", choices=sorted(DATASETS))
    ap.add_argument("--arch", default="unet", help="'unet' (shipped UnetND) or a preset in nets.py")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=None, help="default: per dataset")
    ap.add_argument("--lr", type=float, default=None, help="default: per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--cuda_graph", action="store_true", help="training step as a CUDA graph (NVIDIA)")
    ap.add_argument("--eq_backend", default=None, choices=["auto", "torch", "ndtorch"],
                    help="equivariant presets: PyTorch's 2D/3D ops or ndtorch's N-D ops (default auto)")
    ap.add_argument("--gpus", default=None,
                    help="multi-GPU training (DistributedDataParallel): a count (2) or device ids (0,1); "
                         "--batch_size is per GPU")
    ap.add_argument("--graph_aug", action="store_true",
                    help="augment the affinity graph instead of labels + links (core.affinity_warp; 2D, not with "
                         "--gpu_augment)")
    ap.add_argument("--gpu_augment", action="store_true",
                    help="batched GPU augmentation in the main process (transforms.augment_gpu; NVIDIA)")
    ap.add_argument("--symmetry_weight", type=float, default=None, help="default: per dataset")
    ap.add_argument("--tyx", default=None, help="training crop, e.g. 32,128,128 (default: per dataset)")
    ap.add_argument("--num_workers", type=int, default=None,
                    help="data-loader workers (default 0: augmentation on the GPU in the main process)")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--eval_mode", default="affinity", choices=["affinity", "euler"])
    ap.add_argument("--mask_threshold", type=float, default=0.0)
    ap.add_argument("--val_max", type=int, default=None)
    ap.add_argument("--train_max", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--pretrained", default=None, help="model_type name or weights path (eval_only)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--init", default="default", choices=["default", "he"],
                    help="weight init for nets.py candidates (ignored for unet)")
    ap.add_argument("--nclasses", type=int, default=None,
                    help="override the dataset's nclasses (3 = also predict and train a boundary channel)")
    ap.add_argument("--radam", action="store_true",
                    help="RAdam optimizer (betas 0.99, 0.999) instead of SGD, as in the documented 1.x recipe")
    ap.add_argument("--dump_preds", action="store_true",
                    help="with --reeval: also predict every training image at the selected mask threshold and save "
                         "images, labels and predictions (test and train) to <run>/preds.npz")
    ap.add_argument("--reeval", action="store_true",
                    help="rescore a finished run's model_final.pth with the current validation protocol")
    a = ap.parse_args()

    cfg = dict(DATASETS[a.dataset])
    if a.nclasses is not None:
        cfg["nclasses"] = a.nclasses
    dim, nchan = cfg["dim"], cfg["nchan"]
    explicit = {k for k in ("batch_size", "lr", "symmetry_weight", "tyx") if getattr(a, k) is not None}
    for k in ("batch_size", "lr", "symmetry_weight"):
        if getattr(a, k) is None:
            setattr(a, k, cfg[k])
    tyx = tuple(int(v) for v in a.tyx.split(",")) if a.tyx else cfg.get("tyx")
    a.tyx = ",".join(map(str, tyx)) if tyx else None
    # non-default training settings become part of the run name
    extras = [f"{k}{getattr(a, k)}".replace(",", "x") for k in ("lr", "symmetry_weight", "tyx") if k in explicit]
    if a.num_workers:
        extras.append(f"nw{a.num_workers}")
    if a.gpus:
        extras.append(f"g{a.gpus}".replace(",", "x"))
    if a.nclasses is not None:
        extras.append(f"nc{a.nclasses}")
    if a.radam:
        extras.append("radam")
    if a.init != "default" and a.arch not in UNET_VARIANTS:
        extras.append(a.init)
    if extras:
        a.tag = "_".join(([a.tag] if a.tag else []) + extras)
    rdir = OUT / run_name(a)
    rdir.mkdir(parents=True, exist_ok=True)
    res_path = rdir / "result.json"
    if a.reeval:
        from omnipose import models
        res = json.load(open(res_path))
        images, labels, links, names, vimg, vlab, vnames = load_data(cfg, a.val_max, 4)
        model = make_model(a, cfg)
        model.net.load_model(str(rdir / "model_final.pth"))
        model.net.eval()
        v, apm = validate(model, vimg, vlab, eval_kwargs(a), SWEEP_FINAL)
        res.setdefault("final_fixed_threshold", res.get("final"))
        res["final"] = v
        res["per_image_ap"] = dict(names=[str(n) for n in vnames], ap=apm.tolist())
        tmp = res_path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        os.replace(tmp, res_path)
        print("[reeval]", run_name(a), json.dumps({k: v[k] for k in v if k != "sweep"}), flush=True)
        if a.dump_preds:
            dump_preds(model, {**eval_kwargs(a), "mask_threshold": v["mask_threshold"]}, a, cfg, rdir,
                       vimg, vlab, vnames)
        return
    if res_path.exists() and not a.force:
        try:
            if json.load(open(res_path)).get("status") == "completed":
                print("already completed:", rdir)
                return
        except Exception:  # noqa: BLE001
            pass

    from omnipose import models
    import platform
    res = dict(name=run_name(a), args=vars(a), host=platform.node(), status="running",
               torch=torch.__version__, started=time.strftime("%Y-%m-%d %H:%M:%S"),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               thresholds=THRESH.tolist(), val=[])

    def dump():
        tmp = res_path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        os.replace(tmp, res_path)

    try:
        images, labels, links, names, vimg, vlab, vnames = load_data(cfg, a.val_max, a.train_max)
        res.update(n_train=len(images), n_val=len(vimg))
        kw = eval_kwargs(a)

        torch.manual_seed(1000 + a.seed)
        np.random.seed(1000 + a.seed)
        if a.eval_only:
            p = a.pretrained
            if os.path.exists(p):
                model = models.OmniModel(gpu=True, pretrained_model=p, nclasses=cfg["nclasses"],
                                         nchan=nchan, dim=dim, omni=True)
            else:
                model = models.OmniModel(gpu=True, model_type=p)
            v, apm = validate(model, vimg, vlab, kw, SWEEP_FINAL)
            res["val"].append(dict(epoch=-1, **v))
            res["final"] = v
            res["per_image_ap"] = dict(names=[str(n) for n in vnames], ap=apm.tolist())
            res["bench"] = bench_net(model.net, dim, model.nchan, model.device)
            res["status"] = "completed"
            dump()
            print(json.dumps(v))
            if a.dump_preds:
                dump_preds(model, {**kw, "mask_threshold": v["mask_threshold"]}, a, cfg, rdir, vimg, vlab, vnames)
            return

        model = make_model(a, cfg)
        res["params"] = int(sum(p.numel() for p in model.net.parameters()))
        dump()

        state = dict(val_time=0.0, train_peak=0, t0=None, epoch_t=[])

        def cb(m, epoch):
            now = time.time()
            if state["t0"] is None:
                state["t0"] = now
            state["epoch_t"].append(now)
            if (epoch + 1) % a.eval_every and epoch != a.epochs - 1:
                return
            if torch.cuda.is_available():
                state["train_peak"] = max(state["train_peak"], torch.cuda.max_memory_allocated())
            v, _ = validate(m, vimg, vlab, kw, SWEEP_TRAIN)
            state["val_time"] += v["seconds"]
            lh = m.loss_history
            ep = np.asarray(lh["epoch"])
            tl = np.asarray(lh["train_loss"], dtype=float)
            v.update(epoch=epoch + 1, train_loss=float(tl[ep == epoch].mean()),
                     train_minutes=(time.time() - t_start - state["val_time"]) / 60)
            res["val"].append(v)
            net = m.net.module if isinstance(m.net, torch.nn.DataParallel) else m.net
            net.save_model(str(rdir / "model_last.pth"))
            dump()
            print(f"[val] epoch {epoch+1} JI80 {v['ji80']:.4f} JI90 {v['ji90']:.4f} JIhigh {v['ji_high']:.4f} "
                  f"band1 JI80 {v['band1_ji80']:.4f} JI90 {v['band1_ji90']:.4f} nsd1 JI90 {v['nsd1_ji90']:.4f} "
                  f"@thr {v['mask_threshold']} flow_deg {v.get('flow_deg')} dist_bias {v.get('dist_bias')} "
                  f"loss {v['train_loss']:.4f} ({v['seconds']:.0f}s)", flush=True)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            state["epoch_t"].append(time.time())   # so the eval pause is not counted as an epoch

        model._epoch_callback = cb
        from omnipose.cli.runner import parse_gpus
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_start = time.time()
        model.train(images, labels, links, channels=None, channel_axis=None, normalize=True,
                    save_path=None, learning_rate=a.lr, n_epochs=a.epochs, batch_size=a.batch_size,
                    num_workers=a.num_workers or 0, min_train_masks=0, SGD=not a.radam, do_rescale=False, tyx=tyx,
                    do_autocast=a.amp, symmetry_weight=a.symmetry_weight,
                    cuda_graph=a.cuda_graph, gpu_augment=a.gpu_augment, graph_aug=a.graph_aug, gpus=parse_gpus(a.gpus))
        total = time.time() - t_start
        if torch.cuda.is_available():
            state["train_peak"] = max(state["train_peak"], torch.cuda.max_memory_allocated())

        lh = model.loss_history
        ep = np.asarray(lh["epoch"])
        tl = np.asarray(lh["train_loss"], dtype=float)
        res["epoch_loss"] = [float(tl[ep == e].mean()) for e in range(a.epochs)]
        dts = np.diff(np.asarray(state["epoch_t"]))
        dts = dts[dts > 0]
        res["train"] = dict(minutes=(total - state["val_time"]) / 60, val_minutes=state["val_time"] / 60,
                            sec_per_epoch=float(np.median(dts)) if len(dts) else None,
                            peak_vram_mb=state["train_peak"] / 2 ** 20)

        net = model.net
        net.save_model(str(rdir / "model_final.pth"))
        v, apm = validate(model, vimg, vlab, kw, SWEEP_FINAL)
        res["final"] = v
        res["per_image_ap"] = dict(names=[str(n) for n in vnames], ap=apm.tolist())
        infer_net = net if a.arch in UNET_VARIANTS else nets.fuse(net)
        res["bench"] = bench_net(infer_net, dim, nchan, model.device)
        res["status"] = "completed"
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        dump()
        print("[done]", json.dumps(dict(final=v, train=res["train"], bench=res["bench"])), flush=True)
    except Exception:  # noqa: BLE001
        res["status"] = "failed"
        res["error"] = traceback.format_exc()[-3000:]
        dump()
        raise


if __name__ == "__main__":
    main()
