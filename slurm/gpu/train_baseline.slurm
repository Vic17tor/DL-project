#!/bin/bash
#SBATCH --job-name=baseline
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

# GPU dense baseline, one per seed (0/1/2). Same recipe as the CPU version;
# get_device() auto-selects CUDA. Threads=8 (CPU-side data loading only).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu

SEED="${SLURM_ARRAY_TASK_ID:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs checkpoints
echo "host=$(hostname) seed=$SEED gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) started=$(date -Is)"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR}"
python -u train_baseline.py --data-dir "$DATA_DIR" --seed "$SEED" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
