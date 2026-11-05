#!/bin/bash
#SBATCH --job-name=latency
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=logs/latency-%j.out

# RQ3 latency measurement on a dedicated (exclusive) node.
# Fixed threads, warm-up + repeated timing per the outline protocol.
# Runs latency.py which measures dense + all pruned variants and writes
# outputs/latency.json.
#
# Threads = 32 (same as training). Batch-1 latency is highly thread-sensitive:
# 32 is the fastest on these nodes and 64 collapses to ~300ms due to thread
# oversubscription, so never use 64 for batch-1 timing.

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
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} exclusive=${SLURM_EXCLUSIVE:-no} started=$(date -Is)"
python -u latency.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
