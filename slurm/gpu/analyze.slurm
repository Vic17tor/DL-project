#!/bin/bash
#SBATCH --job-name=an
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/an-%j.out

# Aggregate every result. analyze.py reads the histories + prune_eval + latency
# and writes analysis_v2.{json,csv}; analyze_parpath.py builds the 8x3
# parent x data-order cross for the RQ4 diagnostic. Chained after eval + latency
# by submit_gpu.sh.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project-gpu}"
cd "$PROJECT_DIR"

module load anaconda3
source activate prune-gpu
unset CUDA_VISIBLE_DEVICES

mkdir -p logs outputs
echo "host=$(hostname) started=$(date -Is)"
python -u analyze.py
echo "--- analyze_parpath ---"
python -u analyze_parpath.py
echo "finished=$(date -Is)"
