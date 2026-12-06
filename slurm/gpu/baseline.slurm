#!/bin/bash
#SBATCH --job-name=base
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/base-%A_%a.out

# Dense baselines seed 0-7. Each array task gets its own GPU, so all 8 run in
# parallel. This is the root of the whole pipeline: every downstream run
# prunes from best_baseline_seed{seed}.pt.
#
# Chained by submit_gpu.sh: smoke -> baseline -> everything else.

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
echo "host=$(hostname) seed=$seed gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) started=$(date -Is)"

# smoke test as a hard gate before this seed's baseline training
python -u test_gpu_full.py || { echo "!!! SMOKE FAILED, aborting seed=$seed"; exit 1; }

python -u train_baseline.py --seed "$seed" --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
