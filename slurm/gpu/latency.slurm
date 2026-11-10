#!/bin/bash
#SBATCH --job-name=latency
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/latency-%j.out

# GPU RQ3 latency. A single --gres=gpu:a800:1 gives a whole A800 (no MIG on
# this cluster), so no --exclusive is needed: the GPU is physically ours.
# latency.py uses CUDA events + synchronize for timing.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
# Slurm exports CUDA_VISIBLE_DEVICES as the PHYSICAL GPU index, but the job
# cgroup renumbers the allocated GPU to 0. torch then asks for an index that
# does not exist and reports "No CUDA GPUs are available" (job 13661469).
# Let the process enumerate whatever the cgroup exposes instead.
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) started=$(date -Is)"
python -u latency.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
