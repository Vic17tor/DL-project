#!/bin/bash
#SBATCH --job-name=fu
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-44
#SBATCH --output=logs/fu-%A_%a.out

# CPU follow-up matrix: 48 runs that close every design gap found in
# RIGOR_AUDIT.md. Nothing here re-runs an existing (seed, tag) pair -- same
# seed would reproduce the same number deterministically, so every entry adds
# either a NEW SEED or a MISSING CELL.
#
# ---------------------------------------------------------------------------
# RQ4 becomes a full 2x2 factorial over (initialization, training budget):
#
#                      20 epochs            100 epochs
#   random init   [0-11]  scratch20         existing  scratch      (lr 0.1)
#   inherited     existing finetune  [12-23] ft100_lr01     (lr 0.01)
#                 (lr 0.01)                 existing  ft_ctl       (lr 0.1)
#
# Cells 12-23 use lr 0.01 on purpose: ft_ctl already shows inherited weights
# die at lr 0.1, so a 100-epoch inherited run at that lr cannot separate
# "budget" from "lr". lr 0.01 keeps the variable single.
# ---------------------------------------------------------------------------
#
# Index map (idx -> what it runs):
#    0-11   scratch,         20 ep, lr 0.1   seed 0-2, ratio 0.2/0.4/0.6/0.8   [NEW cell]
#   12-23   fine-tune,      100 ep, lr 0.01  seed 0-2, ratio 0.2/0.4/0.6/0.8   [NEW cell]
#   24-28   fine-tune p60,   20 ep, lr 0.01  seed 3-7                          [more seeds]
#   29-33   fine-tune p80,   20 ep, lr 0.01  seed 3-7                          [more seeds]
#   34-38   unstruct p80 ft, 20 ep, lr 0.01  seed 3-7                          [more seeds]
#   39-41   fine-tune p60,   20 ep, lr 0.001 seed 1-3                          [more seeds]
#   42-44   ft_ctl p20,     100 ep, lr 0.1   seed 0-2                          [finish partial]
#
# 45 runs. Dropped from the earlier draft: unstructured p80 at lr 0.001. No
# design asymmetry depends on it, and unstructured p80 is degraded rather than
# collapsed (0.577 >> chance 0.1), so an lr sweep has no decisive prediction
# there.
#
# Every entry passes --resume, so a re-submit continues instead of restarting.
#
# Estimated cost: ~7 h of single-job CPU time; with 2 jobs/node it is ~3-4 h
# of wall clock.
#   scratch20 + ft100_lr01        ~5.2 h
#   seed extensions (5+5+5+3)     ~1.4 h
#   finish p20 ft_ctl (resume)    ~0.4 h   (only the missing 16-37 epochs each)
#
# Submit:   sbatch slurm/followup.slurm
# Dry run:  DRY=1 bash slurm/followup.slurm
# Inspect:  squeue -u $USER -n fu ;  tail -f logs/fu-<jobid>_<idx>.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/DL-project}"
cd "$PROJECT_DIR"

idx="${SLURM_ARRAY_TASK_ID:-0}"
mode=""
seed=0
ratio=""

# --- index -> experimental cell -------------------------------------------
if   (( idx < 12 )); then
    mode=scratch20;  seed=$(( idx / 4 ));        ri=$(( idx % 4 ))
elif (( idx < 24 )); then
    mode=ft100;      seed=$(( (idx - 12) / 4 )); ri=$(( (idx - 12) % 4 ))
elif (( idx < 29 )); then
    mode=p60ft;      seed=$(( idx - 24 + 3 ));   ri=2
elif (( idx < 34 )); then
    mode=p80ft;      seed=$(( idx - 29 + 3 ));   ri=3
elif (( idx < 39 )); then
    mode=u80ft;      seed=$(( idx - 34 + 3 ));   ri=3
elif (( idx < 42 )); then
    mode=p60lr001;   seed=$(( idx - 39 + 1 ));   ri=2
elif (( idx < 45 )); then
    mode=ctl_p20;    seed=$(( idx - 42 ));       ri=0
else
    echo "index $idx out of range" >&2; exit 1
fi

case $ri in
    0) ratio=0.2 ;;
    1) ratio=0.4 ;;
    2) ratio=0.6 ;;
    3) ratio=0.8 ;;
esac
pct=$(( ri * 20 + 20 ))

# --- cell -> command -------------------------------------------------------
# Tags matter: analyze.py groups runs by tag, so the new cells must not
# collide with the existing *_finetune / *_scratch patterns.
case $mode in
    scratch20)
        set -- finetune.py --method structured --ratio "$ratio" --mode scratch \
            --epochs 20 --lr 0.1 --tag "structured_p${pct}_scratch20" ;;
    ft100)
        set -- finetune.py --method structured --ratio "$ratio" --mode finetune \
            --epochs 100 --lr 0.01 --tag "structured_p${pct}_ft100_lr01" ;;
    p60ft)
        # default tag -> structured_p60_finetune (joins the existing 3 seeds)
        set -- finetune.py --method structured --ratio 0.6 --mode finetune ;;
    p80ft)
        set -- finetune.py --method structured --ratio 0.8 --mode finetune ;;
    u80ft)
        set -- finetune.py --method unstructured --ratio 0.8 --mode finetune ;;
    p60lr001)
        set -- finetune.py --method structured --ratio 0.6 --mode finetune \
            --lr 0.001 --tag "structured_p60_ft_lr001" ;;
    ctl_p20)
        set -- finetune.py --method structured --ratio 0.2 --mode finetune \
            --lr 0.1 --epochs 100 --tag "structured_p20_ft_ctl" ;;
esac

run_args=("$@" --seed "$seed")

if [[ "${DRY:-0}" == "1" ]]; then
    echo "idx=$idx mode=$mode seed=$seed ratio=$ratio"
    echo "    python -u ${run_args[*]}"
    exit 0
fi

module load anaconda3
source activate prune

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p logs outputs checkpoints
echo "idx=$idx mode=$mode seed=$seed ratio=$ratio host=$(hostname) started=$(date -Is)"
python -u "${run_args[@]}" --threads "$OMP_NUM_THREADS" --resume
echo "finished=$(date -Is)"
