#!/bin/bash
#SBATCH --job-name=repro
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/repro-%j.out

# Determinism check: repeat structured p60 seed 0 at lr 0.01. If it reproduces
# 0.1002, the collapse is a fixed consequence of the initial condition; if not,
# training is not bit-reproducible and every seed-to-seed difference needs that
# caveat. Fresh tag required (--resume against the existing one would skip).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs checkpoints
echo "host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed 0 --method structured --ratio 0.6 \
    --mode finetune --tag "structured_p60_ft_repro" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
