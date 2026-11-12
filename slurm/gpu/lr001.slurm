#!/bin/bash
#SBATCH --job-name=lr001
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/lr001-%A_%a.out

# dying-ReLU diagnostic: structured p60, 20 epochs, lr 0.001. On CPU this
# recovers the collapsed seed 0 to 0.866, showing the collapse is lr-driven.
# seed 0-3 (n=4).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$idx

mkdir -p logs outputs checkpoints
echo "host=$(hostname) idx=$idx seed=$seed started=$(date -Is)"
python -u finetune.py --seed "$seed" --method structured --ratio 0.6 \
    --mode finetune --lr 0.001 --tag "structured_p60_ft_lr001" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
