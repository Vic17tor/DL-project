#!/bin/bash
#SBATCH --job-name=par
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-20
#SBATCH --output=logs/par-%A_%a.out

# parent x path cross at structured p60 (RQ4 diagnostic): 21 off-diagonal runs.
# In the fine-tuning arm the seed sets BOTH the data order and the parent; here
# they are decoupled via --base-ckpt (parent) and --seed (data order/path).
#
#   idx 0-5   parents 0-2, two off-diagonal paths each
#   idx 6-20  parents 3-7, paths 0/1/2 (3 each)
# lr 0.01, 20 epochs, inherited.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

idx="${SLURM_ARRAY_TASK_ID:-0}"
if (( idx < 6 )); then
    pars=(0 0 1 1 2 2)
    paths=(1 2 0 2 0 1)
    parent=${pars[$idx]}
    pathseed=${paths[$idx]}
else
    k=$((idx - 6))
    parent=$(( k / 3 + 3 ))
    pathseed=$(( k % 3 ))
fi

mkdir -p logs outputs checkpoints
echo "host=$(hostname) idx=$idx parent=$parent path=$pathseed started=$(date -Is)"
python -u finetune.py --method structured --ratio 0.6 --mode finetune \
    --seed "$pathseed" \
    --base-ckpt "$PWD/checkpoints/best_baseline_seed${parent}.pt" \
    --tag "structured_p60_ft_par${parent}_path${pathseed}" \
    --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
