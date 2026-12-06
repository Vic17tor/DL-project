#!/bin/bash
#SBATCH --job-name=ll47
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/ll47-%A_%a.out

# Complete the low-LR (lr 0.001) p60 arm to 8 seeds on GPU: add seeds 4-7.
#   array idx 0..3 -> seed 4..7
#
# The seed that matters most here is GPU seed 6 (collapsed to 0.1 at default
# lr 0.01); CPU seed 7 is covered by the CPU counterpart.
#
# Same command as slurm/gpu/train.slurm idx 30 (lr001), so the new runs join
# the existing "structured_p60_ft_lr001" tag.
#
# Submit:   sbatch slurm/gpu/lowlr_seeds47.slurm
# Dry run:  DRY=1 bash slurm/gpu/lowlr_seeds47.slurm

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$(( idx + 4 ))

if [[ "${DRY:-0}" == "1" ]]; then
    echo "idx=$idx seed=$seed"
    echo "    python -u finetune.py --seed $seed --method structured --ratio 0.6 \\"
    echo "        --mode finetune --lr 0.001 --tag structured_p60_ft_lr001 \\"
    echo "        --threads 8 --resume"
    exit 0
fi

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs checkpoints
echo "lowlr seed=$seed host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed "$seed" --method structured --ratio 0.6 \
    --mode finetune --lr 0.001 --tag "structured_p60_ft_lr001" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
