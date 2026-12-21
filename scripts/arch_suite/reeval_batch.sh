#!/usr/bin/env bash
# Rescore finished runs with the current validation protocol (mask threshold
# chosen on the mean Jaccard index over IoU 0.8 and above). One run at a time.
# usage: CUDA_VISIBLE_DEVICES=0 scripts/arch_suite/reeval_batch.sh
cd "$(dirname "$0")/../.."
PY="${ARCH_SUITE_PY:-$HOME/.pyenv/shims/python}"
export TORCHINDUCTOR_COMPILE_THREADS=1
run() { "$PY" -u scripts/arch_suite/run.py --reeval "$@" 2>&1 | grep -E "^\[reeval\]|Traceback|Error" | cut -c1-400; }

# full length, 2D and 3D
run --dataset phase  --arch unet      --epochs 4000 --seed 0
run --dataset phase  --arch lite16x2  --epochs 4000 --seed 0 --init he
run --dataset phase  --arch lite16Rps --epochs 4000 --seed 0 --init he
run --dataset rods3d --arch unet      --epochs 4000 --seed 0
run --dataset rods3d --arch lite16x2  --epochs 4000 --seed 0 --init he
run --dataset rods3d --arch lite16Rps --epochs 4000 --seed 0 --init he
# 300-epoch runs that carry the conclusions
run --dataset phase --arch unet         --epochs 300 --seed 0
run --dataset phase --arch unet         --epochs 300 --seed 1
run --dataset phase --arch unet-nostyle --epochs 300 --seed 0
run --dataset phase --arch unet-zeropad --epochs 300 --seed 0
run --dataset phase --arch unet-nores   --epochs 300 --seed 0
run --dataset phase --arch plain4       --epochs 300 --seed 0 --init he
run --dataset phase --arch lite16x2     --epochs 300 --seed 0 --init he
echo REEVAL_BATCH_DONE
