#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-39
#SBATCH --output=logs/train-%A_%a.out

# ALL 131 training runs (excluding the 8 baselines), grouped into 40 tasks so
# the array fits the QOS limit (MaxSubmitJobsPerUser=50 on i64m1tga800u, which
# counts array TASKS). Each task loops over its seeds on ONE GPU.
#
#   idx 0-9    finetune  (unstr p20/p40/p60/p80, str p20/p40/p60/p80/p10/p55)
#   idx 10-13  scratch   (p20/p40/p60/p80)
#   idx 14-17  scratch20 (p20/p40/p60/p80, 20 epochs)
#   idx 18-21  control   (p20/p40/p60/p80, lr 0.1 100ep)
#   idx 22-25  ft100     (p20/p40/p60/p80, lr 0.01 100ep)
#   idx 26-29  ft20      (p20/p40/p60/p80, lr 0.1 20ep)
#   idx 30     lr001     (p60, lr 0.001, seeds 0-3)
#   idx 31-38  parpath   (parent 0-7 x 3 paths each)
#   idx 39     repro     (p60 seed 0 repeat)
#
# Depends on baseline (submitted before it by submit_gpu.sh). Every run passes
# --resume, so a timeout/restart continues from checkpoints.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs checkpoints
idx="${SLURM_ARRAY_TASK_ID:-0}"
echo "host=$(hostname) idx=$idx started=$(date -Is)"

run() { echo "  RUN: $*"; python -u "$@" --threads "$OMP_NUM_THREADS" --resume; }

# --- idx -> (mode, method, ratio, seeds) --------------------------------
case $idx in
  # finetune (10 groups)
  0) method=unstructured; ratio=0.2;  seeds="0 1 2";            mode=finetune ;;
  1) method=unstructured; ratio=0.4;  seeds="0 1 2";            mode=finetune ;;
  2) method=unstructured; ratio=0.6;  seeds="0 1 2";            mode=finetune ;;
  3) method=unstructured; ratio=0.8;  seeds="0 1 2 3 4 5 6 7";  mode=finetune ;;
  4) method=structured;   ratio=0.2;  seeds="0 1 2";            mode=finetune ;;
  5) method=structured;   ratio=0.4;  seeds="0 1 2";            mode=finetune ;;
  6) method=structured;   ratio=0.6;  seeds="0 1 2 3 4 5 6 7";  mode=finetune ;;
  7) method=structured;   ratio=0.8;  seeds="0 1 2 3 4 5 6 7";  mode=finetune ;;
  8) method=structured;   ratio=0.10; seeds="0 1 2";            mode=finetune ;;
  9) method=structured;   ratio=0.55; seeds="0 1 2";            mode=finetune ;;
  # scratch / scratch20 / control / ft100 / ft20 (5 x 4 ratios)
  10|14|18|22|26) method=structured; ratio=0.2; seeds="0 1 2" ;;
  11|15|19|23|27) method=structured; ratio=0.4; seeds="0 1 2" ;;
  12|16|20|24|28) method=structured; ratio=0.6; seeds="0 1 2" ;;
  13|17|21|25|29) method=structured; ratio=0.8; seeds="0 1 2" ;;
  # lr001 (1 group)
  30) method=structured; ratio=0.6; seeds="0 1 2 3" ;;
  # parpath (8 groups, one per parent)
  31|32|33|34|35|36|37|38) parent=$((idx - 31)) ;;
  # repro (1 group)
  39) ;;
  *) echo "idx $idx out of range"; exit 1 ;;
esac

# --- run the group -------------------------------------------------------
if (( idx < 10 )); then
    for s in $seeds; do
        run finetune.py --seed "$s" --method "$method" --ratio "$ratio" --mode "$mode"
    done
elif (( idx >= 10 && idx < 14 )); then
    pct=$(( (idx - 10) * 20 + 20 ))
    for s in $seeds; do
        run finetune.py --seed "$s" --method structured --ratio "$ratio" --mode scratch
    done
elif (( idx >= 14 && idx < 18 )); then
    pct=$(( (idx - 14) * 20 + 20 ))
    for s in $seeds; do
        run finetune.py --seed "$s" --method structured --ratio "$ratio" --mode scratch \
            --epochs 20 --lr 0.1 --tag "structured_p${pct}_scratch20"
    done
elif (( idx >= 18 && idx < 22 )); then
    pct=$(( (idx - 18) * 20 + 20 ))
    for s in $seeds; do
        run finetune.py --seed "$s" --method structured --ratio "$ratio" --mode finetune \
            --lr 0.1 --epochs 100 --tag "structured_p${pct}_ft_ctl"
    done
elif (( idx >= 22 && idx < 26 )); then
    pct=$(( (idx - 22) * 20 + 20 ))
    for s in $seeds; do
        run finetune.py --seed "$s" --method structured --ratio "$ratio" --mode finetune \
            --epochs 100 --lr 0.01 --tag "structured_p${pct}_ft100_lr01"
    done
elif (( idx >= 26 && idx < 30 )); then
    pct=$(( (idx - 26) * 20 + 20 ))
    for s in $seeds; do
        run finetune.py --seed "$s" --method structured --ratio "$ratio" --mode finetune \
            --epochs 20 --lr 0.1 --tag "structured_p${pct}_ft20_lr1"
    done
elif (( idx == 30 )); then
    for s in $seeds; do
        run finetune.py --seed "$s" --method structured --ratio 0.6 --mode finetune \
            --lr 0.001 --tag "structured_p60_ft_lr001"
    done
elif (( idx >= 31 && idx < 39 )); then
    for path in 0 1 2; do
        # for parents 0-2, the diagonal (path == parent) is the finetune run
        # itself, already counted; skip it to avoid a duplicate
        if (( parent < 3 && path == parent )); then
            continue
        fi
        run finetune.py --method structured --ratio 0.6 --mode finetune \
            --seed "$path" \
            --base-ckpt "$PWD/checkpoints/best_baseline_seed${parent}.pt" \
            --tag "structured_p60_ft_par${parent}_path${path}"
    done
elif (( idx == 39 )); then
    # determinism check must run CLEAN: no --resume, otherwise a
    # timeout+resubmit would continue instead of re-run and break the check
    python -u finetune.py --seed 0 --method structured --ratio 0.6 --mode finetune \
        --tag "structured_p60_ft_repro" --threads "$OMP_NUM_THREADS"
fi

echo "idx=$idx finished=$(date -Is)"
