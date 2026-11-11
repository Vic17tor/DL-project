#!/bin/bash
#SBATCH --job-name=evtest
#SBATCH --partition=a128m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/evtest-%j.out

# Test-set evaluation. MUST run AFTER the training matrix finishes, otherwise
# it evaluates a partial set of checkpoints -- and once those numbers have been
# seen, the pre-registration in eval_test.py is worthless.
#
# Chain it explicitly:
#   sbatch --dependency=afterok:<followup_jobid> slurm/eval_test.slurm
#
# Not exclusive: this is a throughput job (39+ checkpoints x 10k images), and
# accuracy does not care about neighbour noise.
#
# Read:  cat logs/evtest-<jobid>.out

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p logs outputs
echo "host=$(hostname) started=$(date -Is)"
python -u eval_test.py --threads "$OMP_NUM_THREADS"
echo "finished=$(date -Is)"
