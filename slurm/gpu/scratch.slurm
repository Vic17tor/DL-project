#!/bin/bash
#SBATCH --job-name=scratch
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/scratch-%A_%a.out

# GPU train-from-scratch: 12 runs = 3 seeds x 4 structured ratios.
#   array idx = seed*4 + ratio_idx  (ratio: 0=0.2,1=0.4,2=0.6,3=0.8)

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

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$(( idx / 4 ))
ratio_idx=$(( idx % 4 ))
case $ratio_idx in
  0) ratio=0.2 ;;
  1) ratio=0.4 ;;
  2) ratio=0.6 ;;
  3) ratio=0.8 ;;
esac

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs checkpoints
echo "idx=$idx seed=$seed ratio=$ratio host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed "$seed" --method structured --ratio "$ratio" \
    --mode scratch --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
