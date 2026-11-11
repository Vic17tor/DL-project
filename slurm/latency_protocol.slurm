#!/bin/bash
#SBATCH --job-name=latp
#SBATCH --partition=a128m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclusive
#SBATCH --output=logs/latp-%j.out

# Interleaved latency protocol: 14 models, 8 batch sizes, 5 interleaved rounds
# at batch 1. Replaces latency.py + latency_batchsize.py.
#
# --exclusive is required, not optional: this measures batch-1 forward time to
# a few tens of microseconds, and the whole point is to separate a real
# per-call overhead from neighbour noise. latency.slurm is exclusive for the
# same reason.
#
# Submit:  sbatch slurm/latency_protocol.slurm
# Read:    cat logs/latp-<jobid>.out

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
python -u latency_protocol.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
