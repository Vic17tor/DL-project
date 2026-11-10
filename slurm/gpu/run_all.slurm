#!/bin/bash
#SBATCH --job-name=gpuall
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gpuall-%j.out

# Submit:  sbatch slurm/gpu/run_all.slurm
# Runs the whole GPU pipeline (smoke test -> baselines -> finetune -> scratch
# -> latency -> eval). Resumable: resubmit the same command if it times out.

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
bash run_gpu.sh
