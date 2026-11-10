#!/bin/bash
# GPU full pipeline, run inside one allocation (or one sbatch job).
#
# Order matters:
#   1. test_gpu_full.py  -- MUST pass (aborts the whole run otherwise)
#   2. dense baselines x3 seeds
#   3. finetune x24  (3 seeds x 2 methods x 4 ratios)
#   4. scratch  x12  (3 seeds x 4 ratios, structured only)
#   5. latency + batch-size scan
#   6. eval_pruned + analyze + plot
#
# Every step uses --resume, so a timeout/restart continues from checkpoints.
# Individual training failures do NOT abort the rest (they are logged), but a
# GPU-smoke-test failure DOES, since that means the device code is broken.

set -u   # note: intentionally NOT set -e, so one bad run doesn't kill the rest

cd "$(dirname "$0")"

source activate prune-gpu
# Slurm exports CUDA_VISIBLE_DEVICES as the PHYSICAL GPU index, but the job
# cgroup renumbers the allocated GPU to 0. torch then asks for an index that
# does not exist and reports "No CUDA GPUs are available" (job 13661469).
# Let the process enumerate whatever the cgroup exposes instead.
unset CUDA_VISIBLE_DEVICES

THREADS="${OMP_NUM_THREADS:-8}"
echo "=== GPU pipeline start: $(date -Is) host=$(hostname) ==="
echo "=== GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) ==="

run() {
    echo ""
    echo "=== RUN: $* ==="
    python -u "$@" && echo "=== DONE: $* ===" || echo "!!! FAILED: $* (continuing)"
}

# 1. device smoke test -- hard gate
echo "=== STEP 1/6: GPU smoke test ==="
python -u test_gpu_full.py || {
    echo "!!! GPU SMOKE TEST FAILED: device code is broken, aborting entire run."
    exit 1
}

# 2. baselines
echo "=== STEP 2/6: dense baselines (3 seeds) ==="
for seed in 0 1 2; do
    run train_baseline.py --seed "$seed" --threads "$THREADS" --resume
done

# 3. finetune (24)
echo "=== STEP 3/6: finetune (24 runs) ==="
for seed in 0 1 2; do
    for method in unstructured structured; do
        for ratio in 0.2 0.4 0.6 0.8; do
            run finetune.py --seed "$seed" --method "$method" --ratio "$ratio" \
                --mode finetune --threads "$THREADS" --resume
        done
    done
done

# 4. scratch (12)
echo "=== STEP 4/6: scratch (12 runs) ==="
for seed in 0 1 2; do
    for ratio in 0.2 0.4 0.6 0.8; do
        run finetune.py --seed "$seed" --method structured --ratio "$ratio" \
            --mode scratch --threads "$THREADS" --resume
    done
done

# 4b. dying-ReLU diagnostic (lr 0.001 re-run of structured p60 seed0)
#     mirrors the CPU version: tests whether the collapse is lr-driven.
echo "=== STEP 4b/6: dying-ReLU diagnostic (lr 0.001) ==="
run finetune.py --seed 0 --method structured --ratio 0.6 \
    --mode finetune --threads "$THREADS" --lr 0.001 \
    --tag structured_p60_ft_lr001

# 4c. RQ4 controlled experiment (inherited weights at lr 0.1, 100 epochs)
#     same recipe as scratch, so only the initialization differs. On CPU this
#     collapsed to NaN, demonstrating inherited weights cannot take the
#     from-scratch lr; re-run on GPU to confirm the same fragility.
echo "=== STEP 4c/6: RQ4 control (inherited, lr 0.1, 100ep) ==="
for seed in 0 1 2; do
    for ratio in 0.2 0.4 0.6 0.8; do
        case $ratio in
          0.2) pct=20 ;;
          0.4) pct=40 ;;
          0.6) pct=60 ;;
          0.8) pct=80 ;;
        esac
        run finetune.py --seed "$seed" --method structured --ratio "$ratio" \
            --mode finetune --threads "$THREADS" --lr 0.1 --epochs 100 \
            --tag "structured_p${pct}_ft_ctl"
    done
done

# 5. latency + batch-size
echo "=== STEP 5/6: latency + batch-size scan ==="
run latency.py --threads "$THREADS"
run latency_batchsize.py --threads "$THREADS"

# 6. eval + analysis
echo "=== STEP 6/6: eval_pruned + analyze + plot ==="
run eval_pruned.py --threads "$THREADS"
run analyze.py
run plot_results.py

echo ""
echo "=== GPU pipeline finished: $(date -Is) ==="
