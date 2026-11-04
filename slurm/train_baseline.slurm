#!/bin/bash
#SBATCH --job-name=baseline
#SBATCH --partition=a128m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

# Trains one dense baseline per array index (seed 0/1/2).
# Progress is checkpointed every epoch, so if the job hits the time limit just
# resubmit the same command: --resume continues from the last finished epoch.
#
# Submit seeds 0-2:   sbatch slurm/train_baseline.slurm
# Single seed:        sbatch --array=0 slurm/train_baseline.slurm

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

SEED="${SLURM_ARRAY_TASK_ID:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs checkpoints
echo "host=$(hostname) seed=$SEED cpus=${SLURM_CPUS_PER_TASK:-?} started=$(date -Is)"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR}"
python -u train_baseline.py --data-dir "$DATA_DIR" --seed "$SEED" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
