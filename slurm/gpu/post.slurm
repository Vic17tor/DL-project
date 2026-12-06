#!/bin/bash
#SBATCH --job-name=post
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/post-%j.out

# --exclusive is REQUIRED for the latency step: batch-1 GPU latency is
# dominated by CPU-side kernel-launch overhead (latency_protocol.py times with
# perf_counter + cuda.synchronize, not pure CUDA events), so neighbour jobs on
# the same node contending for CPU would bias the measurement. The whole node
# is reserved (the other GPUs sit idle) so the timing is clean.

# Post-processing, sequential in one task (to stay under the QOS task limit):
#   latency -> eval_test -> eval_pruned -> analyze -> analyze_parpath
# Runs after train.slurm completes (chained by submit_gpu.sh).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs
echo "host=$(hostname) started=$(date -Is)"

# regenerate env.json ON the GPU node (the repo copy records the local/CPU
# machine; this records A800 + torch 2.5.1+cu121 + cuda_available: true)
python -c "from utils import get_system_info, dump_json; dump_json(get_system_info(), 'outputs/env.json')"
cat outputs/env.json

echo "=== latency ==="
python -u latency_protocol.py --threads "$OMP_NUM_THREADS"

echo "=== eval_test ==="
python -u eval_test.py --threads "$OMP_NUM_THREADS"

echo "=== eval_pruned ==="
python -u eval_pruned.py --threads "$OMP_NUM_THREADS" --seeds 0 1 2 3 4 5 6 7

echo "=== analyze ==="
python -u analyze.py

echo "=== analyze_parpath ==="
python -u analyze_parpath.py

echo "finished=$(date -Is)"
