#!/bin/bash
#SBATCH --job-name=ft
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-44
#SBATCH --output=logs/ft-%A_%a.out

# Fine-tune main grid: 45 runs.
#   unstructured (17): p20/p40/p60 x seed 0-2, p80 x seed 0-7
#   structured   (28): p20/p40 x seed 0-2, p60/p80 x seed 0-7, p10/p55 x 0-2
# All: 20 epochs, lr 0.01 cosine, inherited weights from best_baseline_seed{seed}.
#
# Index map:
#   0-16  unstructured  (0-2 p20, 3-5 p40, 6-8 p60, 9-16 p80 seeds 0-7)
#   17-44 structured    (17-19 p20, 20-22 p40, 23-30 p60 s0-7, 31-38 p80 s0-7,
#                        39-41 p10, 42-44 p55)

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

idx="${SLURM_ARRAY_TASK_ID:-0}"
if (( idx < 17 )); then
    method=unstructured
    if   (( idx < 3 ));  then ratio=0.2; seed=$idx
    elif (( idx < 6 ));  then ratio=0.4; seed=$((idx-3))
    elif (( idx < 9 ));  then ratio=0.6; seed=$((idx-6))
    else                       ratio=0.8; seed=$((idx-9))
    fi
else
    method=structured
    k=$((idx-17))
    if   (( k < 3 ));  then ratio=0.2; seed=$k
    elif (( k < 6 ));  then ratio=0.4; seed=$((k-3))
    elif (( k < 14 )); then ratio=0.6; seed=$((k-6))
    elif (( k < 22 )); then ratio=0.8; seed=$((k-14))
    elif (( k < 25 )); then ratio=0.10; seed=$((k-22))
    else                    ratio=0.55; seed=$((k-25))
    fi
fi

mkdir -p logs outputs checkpoints
echo "host=$(hostname) idx=$idx method=$method ratio=$ratio seed=$seed started=$(date -Is)"
python -u finetune.py --seed "$seed" --method "$method" --ratio "$ratio" \
    --mode finetune --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
