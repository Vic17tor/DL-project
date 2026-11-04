#!/bin/bash
#SBATCH --job-name=bench_threads
#SBATCH --partition=a128m512u
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out

# Measures training speed at 8/16/32/64 threads so the real jobs can pick a
# sensible --cpus-per-task instead of guessing.
#
# Submit with:  sbatch slurm/bench_threads.slurm

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} started=$(date -Is)"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR}"
python -u benchmark_threads.py --data-dir "$DATA_DIR" --threads 8 16 32 64 --batches 100
echo "finished=$(date -Is)"
