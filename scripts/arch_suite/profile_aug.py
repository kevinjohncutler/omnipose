"""arch_suite/profile_aug.py -- profile the training augmentation alone.

Calls `random_rotate_and_resize` the way `train_set.__getitem__` does (GPU path),
on real training images, and prints the cProfile breakdown. CUDA_LAUNCH_BLOCKING
makes GPU time land on the call that launched it.

    CUDA_LAUNCH_BLOCKING=1 python scripts/arch_suite/profile_aug.py --dataset sim3d --batches 20
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402


def load(dataset, train_max):
    from omnipose import transforms
    from ocdkit.array import normalize99  # noqa: F401
    cfg = R.DATASETS[dataset]
    images, labels, links, names, *_ = R.load_data(cfg, 2, train_max)
    X, Y, *_ = transforms.reshape_train_test(images, labels, None, None, None, None, True, cfg["dim"], True)
    import ncolor
    Y = [ncolor.format_labels(y) for y in Y]
    return cfg, X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sim3d")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--train_max", type=int, default=40)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    from omnipose.transforms.augment import random_rotate_and_resize
    cfg, X, Y = load(a.dataset, a.train_max)
    dim = cfg["dim"]
    tyx = tuple(cfg.get("tyx") or (224,) * dim)
    B = cfg["batch_size"]
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)

    from omnipose.transforms.augment import augment_stats
    cache = {}

    def batch():
        inds = rng.choice(len(X), B, replace=len(X) < B).tolist()
        stats = [cache.setdefault(i, augment_stats(X[i], Y[i])) for i in inds]   # as train_set does
        out = random_rotate_and_resize([X[i] for i in inds], [Y[i] for i in inds], stats=stats,
                                       scale_range=1.5 if dim == 2 else 1.5,
                                       gamma_range=[0.75, 2.5], tyx=tyx, do_flip=True, rescale_factor=None,
                                       inds=inds, nchan=1, allow_blank_masks=cfg.get("allow_blank_masks", False),
                                       device=dev)
        torch.cuda.synchronize()
        return out

    for _ in range(3):
        batch()
    t = time.perf_counter()
    for _ in range(a.batches):
        batch()
    dt = (time.perf_counter() - t) / a.batches
    print(f"dataset={a.dataset} batch={B} tyx={tyx} images={len(X)} shape0={X[0].shape}  {1e3*dt:.0f} ms/batch")
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(a.batches):
        batch()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(a.top)
    out = s.getvalue()
    import os, sysconfig
    import ocdkit, omnipose
    for old in (os.path.dirname(omnipose.__file__) + os.sep, os.path.dirname(os.path.dirname(ocdkit.__file__)) + os.sep,
                sysconfig.get_paths()["purelib"] + os.sep):
        out = out.replace(old, "")
    print(out)


if __name__ == "__main__":
    main()
