#!/bin/bash
#SBATCH --job-name=gpusmoke
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/gpusmoke-%j.out

# Short job that runs ONLY the smoke test. Use it to verify the device path
# before spending a multi-day queue position on the full 8-hour pipeline.
# run_all.slurm runs the same test as its step 1, so if this passes, that will.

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

mkdir -p logs outputs checkpoints
echo "host=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python -u test_gpu_full.py
echo "finished=$(date -Is)"
