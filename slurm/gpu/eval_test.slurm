#!/bin/bash
#SBATCH --job-name=evtest
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/evtest-%j.out

# Test-set evaluation (pre-registered in eval_test.py). Runs after ALL training
# completes so it sees the full checkpoint set. Writes outputs/test_results.json.
# Not chained here -- submit_gpu.sh chains it after the training jobs.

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
python -u eval_test.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
