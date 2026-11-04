#!/bin/bash
#SBATCH --job-name=ft
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-23
#SBATCH --output=logs/ft-%A_%a.out

# Fine-tuning after pruning: 24 runs = 3 seeds x 2 methods x 4 ratios.
#   array idx = seed*8 + method_idx*4 + ratio_idx
#     method_idx: 0=unstructured, 1=structured
#     ratio_idx : 0=0.2, 1=0.4, 2=0.6, 3=0.8
# Each run resumes from best_baseline_seed{seed}.pt, 20 epochs, lr 0.01 cosine.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$(( idx / 8 ))
rem=$(( idx % 8 ))
method_idx=$(( rem / 4 ))
ratio_idx=$(( rem % 4 ))

case $method_idx in
  0) method=unstructured ;;
  1) method=structured ;;
esac
case $ratio_idx in
  0) ratio=0.2 ;;
  1) ratio=0.4 ;;
  2) ratio=0.6 ;;
  3) ratio=0.8 ;;
esac

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs checkpoints
echo "idx=$idx seed=$seed method=$method ratio=$ratio host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed "$seed" --method "$method" --ratio "$ratio" \
    --mode finetune --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
