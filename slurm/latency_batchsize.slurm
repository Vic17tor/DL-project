#!/bin/bash
#SBATCH --job-name=latbs
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclusive
#SBATCH --output=logs/latbs-%j.out

# Batch-size dependence of pruning speedup (RQ3 supplementary).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs
echo "host=$(hostname) started=$(date -Is)"
python -u latency_batchsize.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
