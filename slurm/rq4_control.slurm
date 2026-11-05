#!/bin/bash
#SBATCH --job-name=rq4ctl
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/rq4ctl-%A_%a.out

# RQ4 controlled experiment: inherited weights re-trained with the SAME
# recipe as scratch (lr 0.1, 100 epochs). Only the initialization differs.
#   array idx = seed*4 + ratio_idx  (ratio: 0=0.2,1=0.4,2=0.6,3=0.8)
# 12 runs = 3 seeds x 4 ratios.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$(( idx / 4 ))
ratio_idx=$(( idx % 4 ))
case $ratio_idx in
  0) ratio=0.2 ;;
  1) ratio=0.4 ;;
  2) ratio=0.6 ;;
  3) ratio=0.8 ;;
esac
pct=$(( ratio_idx * 20 + 20 ))

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs checkpoints
echo "idx=$idx seed=$seed ratio=$ratio host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed "$seed" --method structured --ratio "$ratio" \
    --mode finetune --lr 0.1 --epochs 100 \
    --tag "structured_p${pct}_ft_ctl" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
