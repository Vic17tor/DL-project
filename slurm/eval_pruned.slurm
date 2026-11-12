#!/bin/bash
#SBATCH --job-name=evprune
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/evprune-%j.out

# Post-prune / post-fine-tune evaluation: writes outputs/prune_eval.json, which
# supplies the dense-MAC and nominal-MAC numbers every downstream table uses.
#
# Must run AFTER the training arrays -- the finetuned accuracy comes from the
# checkpoints they produce. Chain it the same way eval_test is chained:
#   sbatch --dependency=afterok:<arr1>:<arr2> slurm/eval_pruned.slurm
#
# No training, no exclusivity: it prunes, evaluates 5k validation images per
# cell, and writes JSON.
#
# Read:  cat logs/evprune-<jobid>.out

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs
echo "host=$(hostname) started=$(date -Is)"
# --seeds 0..7 so post-prune accuracy exists for every parent; the RQ4
# diagnostic (analyze_parpath.py) needs it for parents 3-7, not just 0-2.
python -u eval_pruned.py --threads "$OMP_NUM_THREADS" --seeds 0 1 2 3 4 5 6 7
echo "finished=$(date -Is)"
