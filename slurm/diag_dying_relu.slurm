#!/bin/bash
#SBATCH --job-name=dyrelu
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/dyrelu-%j.out

# Diagnostic: is the structured p60 seed0 collapse caused by the aggressive
# fine-tune lr (0.01)? Re-run with lr 0.001. If it recovers to ~0.85, the
# collapse is lr-driven, not architecture-driven.
#
# Uses --tag so it does NOT overwrite the official structured_p60_finetune
# results (it is a diagnostic, reported separately).

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs checkpoints
echo "host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed 0 --method structured --ratio 0.6 \
    --mode finetune --threads "$OMP_NUM_THREADS" --lr 0.001 \
    --tag structured_p60_ft_lr001
echo "finished=$(date -Is)"
