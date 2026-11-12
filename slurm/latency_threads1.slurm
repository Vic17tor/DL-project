#!/bin/bash
#SBATCH --job-name=latp1
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclusive
#SBATCH --output=logs/latp1-%j.out

# Single-thread latency, measured on the SAME node type as the main
# latency_protocol run (i64m512u, exclusive). The only difference is the thread
# count, so the two are directly comparable.
#
# Why this exists: the threads=32 run showed batch-1 realisation 0.55-0.63,
# dominated by a fixed overhead. A quick threads=1 run on the login node showed
# realisation jumping to ~0.9-1.07, but that was a DIFFERENT CPU. This reruns
# it properly so the 2x2 (threads {1,32} x batch {1,128}) is on one hardware.
#
# Submit:  sbatch slurm/latency_threads1.slurm
# Read:    cat logs/latp1-<jobid>.out

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

# Force single-threaded execution. The node is still allocated exclusively so
# the measurement environment matches the main run; only the thread count
# changes. This isolates "thread count" from "neighbour noise".
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs
echo "host=$(hostname) threads=1 exclusive=${SLURM_EXCLUSIVE:-no} started=$(date -Is)"
# --out keeps the threads=1 result separate so it doesn't overwrite the
# threads=32 primary result in latency_protocol.json
python -u latency_protocol.py --threads 1 --out latency_protocol_threads1.json
echo "finished=$(date -Is)"
