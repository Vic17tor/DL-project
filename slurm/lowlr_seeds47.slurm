#!/bin/bash
#SBATCH --job-name=ll47
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/ll47-%A_%a.out

# Complete the low-LR (lr 0.001) p60 arm to 8 seeds on CPU: add seeds 4-7.
#   array idx 0..3 -> seed 4..7
#
# Fills the gap left by the original 4-seed (0-3) low-LR arm. The two seeds
# that matter most are CPU seed 7 (collapsed to 0.102 at default lr 0.01) and
# GPU seed 6 (0.1) -- CPU 7 is picked up here.
#
# Same command as followup.slurm idx 39-41 (p60lr001), so the new runs join
# the existing "structured_p60_ft_lr001" tag instead of starting a new one.
#
# Submit:   sbatch slurm/lowlr_seeds47.slurm
# Dry run:  DRY=1 bash slurm/lowlr_seeds47.slurm

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

idx="${SLURM_ARRAY_TASK_ID:-0}"
seed=$(( idx + 4 ))

if [[ "${DRY:-0}" == "1" ]]; then
    echo "idx=$idx seed=$seed"
    echo "    python -u finetune.py --seed $seed --method structured --ratio 0.6 \\"
    echo "        --mode finetune --lr 0.001 --tag structured_p60_ft_lr001 \\"
    echo "        --threads 32 --resume"
    exit 0
fi

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs checkpoints
echo "lowlr seed=$seed host=$(hostname) started=$(date -Is)"
python -u finetune.py --seed "$seed" --method structured --ratio 0.6 \
    --mode finetune --lr 0.001 --tag "structured_p60_ft_lr001" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
