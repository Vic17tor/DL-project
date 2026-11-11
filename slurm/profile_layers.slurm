#!/bin/bash
#SBATCH --job-name=prof
#SBATCH --partition=a128m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --exclusive
#SBATCH --output=logs/prof-%j.out

# Layer-wise latency profile (identifies the batch-1 intercept).
#
# --exclusive matters: the point of this measurement is to resolve a per-stage
# intercept of a few tens of microseconds. A neighbour on the node would bury
# it. Same reason latency.slurm is exclusive.
#
# Submit:  sbatch slurm/profile_layers.slurm
# Read:    cat logs/prof-<jobid>.out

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
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} started=$(date -Is)"
python -u profile_layers.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
