"""arch_suite/launch.py -- run a queue of runs sequentially on one GPU.

    nohup python -u scripts/arch_suite/launch.py --gpu 0 --queue q0 \
        phase:unet:300:0 phase:lite16x2:300:0 -- --eval_every 50 &

Each spec is dataset:arch:epochs:seed[:amp]. Arguments after `--` are passed to
every run. Completed runs are skipped, so a queue can be relaunched safely.
Start one launcher per GPU (or several on one GPU) for parallel runs.
Status: outputs/arch_suite/queues/<queue>.json ; per-run log: <run dir>/log.txt
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "arch_suite"


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    gpu, queue, specs = "0", "q", []
    it = iter(argv)
    for tok in it:
        if tok == "--gpu":
            gpu = next(it)
        elif tok == "--queue":
            queue = next(it)
        else:
            specs.append(tok)
    qdir = OUT / "queues"
    qdir.mkdir(parents=True, exist_ok=True)
    status = dict(queue=queue, gpu=gpu, pid=os.getpid(), specs=specs, runs=[])
    spath = qdir / f"{queue}.json"

    def dump():
        with open(spath, "w") as fh:
            json.dump(status, fh, indent=1)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               TORCHINDUCTOR_COMPILE_THREADS="1")
    # less reserved-but-unused GPU memory when several runs share a card
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for spec in specs:
        parts = spec.split(":")
        ds, arch, epochs, seed = parts[:4]
        cmd = [sys.executable, "-u", str(HERE / "run.py"), "--dataset", ds, "--arch", arch,
               "--epochs", epochs, "--seed", seed] + (["--amp"] if "amp" in parts[4:] else []) + extra
        rec = dict(spec=spec, started=time.strftime("%H:%M:%S"))
        status["runs"].append(rec)
        dump()
        logdir = OUT / "logs"
        logdir.mkdir(parents=True, exist_ok=True)
        with open(logdir / f"{queue}__{spec.replace(':', '_')}.log", "a") as log:
            rec["rc"] = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        rec["finished"] = time.strftime("%H:%M:%S")
        dump()
    status["done"] = True
    dump()


if __name__ == "__main__":
    main()
