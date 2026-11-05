#!/bin/bash
#SBATCH --job-name=latbs
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/latbs-%j.out

# GPU batch-size dependence of speedup (RQ3 supplementary).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs
echo "host=$(hostname) started=$(date -Is)"
python -u latency_batchsize.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
