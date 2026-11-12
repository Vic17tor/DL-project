#!/bin/bash
#SBATCH --job-name=lat
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/lat-%j.out

# Interleaved latency protocol on GPU (15 models x 8 batch sizes). Only needs
# best_baseline_seed0.pt -- latency is shape-determined, so no training. The
# GPU's constant overhead is kernel launch (us), not thread sync (ms), so the
# realisation curve is the key Path-1 result: is the speedup gap device-general?

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) started=$(date -Is)"
python -u latency_protocol.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
