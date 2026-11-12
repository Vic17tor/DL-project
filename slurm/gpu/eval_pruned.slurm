#!/bin/bash
#SBATCH --job-name=evprune
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/evprune-%j.out

# Post-prune / post-finetune evaluation: writes outputs/prune_eval.json (the
# dense/nominal MACs every table uses). --seeds 0-7 so post-prune accuracy
# exists for every parent (the RQ4 diagnostic needs parents 3-7). Chained after
# training by submit_gpu.sh.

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
python -u eval_pruned.py --threads "$OMP_NUM_THREADS" --seeds 0 1 2 3 4 5 6 7
echo "finished=$(date -Is)"
