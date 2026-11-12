#!/bin/bash
#SBATCH --job-name=ft100
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/ft100-%A_%a.out

# RQ4 budget-matched arm: inherited weights, 100 epochs, but at the SAFE lr
# 0.01 (the ft_ctl control already shows inherited dies at lr 0.1). This tests
# whether inherited weights catch up to scratch given the same budget.
#   idx = seed*4 + ratio_idx   (ratio: 0=0.2, 1=0.4, 2=0.6, 3=0.8)

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$(( idx / 4 ))
case $(( idx % 4 )) in
  0) ratio=0.2 ;;
  1) ratio=0.4 ;;
  2) ratio=0.6 ;;
  3) ratio=0.8 ;;
esac
pct=$(( (idx % 4) * 20 + 20 ))

mkdir -p logs outputs checkpoints
echo "host=$(hostname) idx=$idx seed=$seed ratio=$ratio started=$(date -Is)"
python -u finetune.py --seed "$seed" --method structured --ratio "$ratio" \
    --mode finetune --epochs 100 --lr 0.01 --tag "structured_p${pct}_ft100_lr01" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
