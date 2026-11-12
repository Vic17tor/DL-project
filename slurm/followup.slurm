#!/bin/bash
#SBATCH --job-name=fu
#SBATCH --partition=i64m512u
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-84%8
#SBATCH --output=logs/fu-%A_%a.out

# CPU follow-up matrix: 70 runs. Nothing here re-runs an existing (seed, tag)
# pair -- the same seed would reproduce the same number deterministically, so
# every entry adds either a NEW SEED or a MISSING CELL.
#
# ---------------------------------------------------------------------------
# RQ4 becomes a full 2x2 over (initialization, training budget), measured at
# both learning rates the design needs:
#
#                        20 epochs              100 epochs
#   random init      [0-11]  scratch20          existing  scratch     (lr 0.1)
#   inherited        existing finetune   [12-23] ft100_lr01           (lr 0.01)
#
#   matched-lr probe at 20 epochs  [45-56] ft20_lr1  (inherited, lr 0.1)
#     -- with [0-11] this gives a 2x2 over (init x lr) at fixed budget, so
#        the "inherited dies because of lr" and "inherited dies because of
#        100 epochs at high lr" explanations become separable.
#
#   parent x path cross at p60   [57-62]
#     -- in the fine-tuning arm, the seed controls BOTH the data order and the
#        identity of the parent network (different L1 ranking -> different kept
#        filter set). Crossing them separates the two. Runnable because
#        finetune.py exposes --base-ckpt independently of --seed.
# ---------------------------------------------------------------------------
#
# Index map:
#    0-11   scratch,         20 ep, lr 0.1    seed 0-2, ratio 0.2/0.4/0.6/0.8  [NEW cell]
#   12-23   fine-tune,      100 ep, lr 0.01   seed 0-2, ratio 0.2/0.4/0.6/0.8  [NEW cell]
#   24-28   fine-tune p60,   20 ep, lr 0.01   seed 3-7                         [more seeds]
#   29-33   fine-tune p80,   20 ep, lr 0.01   seed 3-7                         [more seeds]
#   34-38   unstruct p80 ft, 20 ep, lr 0.01   seed 3-7                         [more seeds]
#   39-41   fine-tune p60,   20 ep, lr 0.001  seed 1-3                         [more seeds]
#   42-44   ft_ctl p20,     100 ep, lr 0.1    seed 0-2                         [finish partial]
#   45-56   fine-tune,       20 ep, lr 0.1    seed 0-2, ratio 0.2/0.4/0.6/0.8  [NEW cell]
#   57-62   p60 parent x path cross                                            [NEW diagnostic]
#      63   structured p60 seed 0 repeat at lr 0.01                            [determinism]
#   64-66   fine-tune p10,   20 ep, lr 0.01   seed 0-2                          [RQ2 nominal match]
#   67-69   fine-tune p55,   20 ep, lr 0.01   seed 0-2                          [RQ2 nominal match]
#
# Why those three cells get seeds 3-7 and the others do not: at n=3 the
# comparison that carries each cell's claim is not significant there, and n=8
# makes it significant (structured p60 t 1.74 -> 2.84; structured p80 2.60 ->
# 4.20; unstructured p80 vs p60 2.49 -> 4.07). The other five cells are
# already significant at n=3. This is a pilot-informed allocation, not a
# pre-registered rule -- state it as such in the report.
#
# Every entry passes --resume, so a re-submit continues instead of restarting.
#
# Estimated cost: ~8.5 h of single-job CPU time; ~4-5 h of wall clock with
# two jobs per node.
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
elif (( idx < 57 )); then
    mode=ft20_lr1;   seed=$(( (idx - 45) / 4 )); ri=$(( (idx - 45) % 4 ))
elif (( idx < 63 )); then
    mode=parpath;    ri=2
    k=$(( idx - 57 ))
    pars=(0 0 1 1 2 2)
    paths=(1 2 0 2 0 1)
    parent=${pars[$k]}
    pathseed=${paths[$k]}
elif (( idx < 64 )); then
    mode=repro;      seed=0;                     ri=2
elif (( idx < 67 )); then
    mode=sp10;       seed=$(( idx - 64 ));       ri=0
elif (( idx < 70 )); then
    mode=sp55;       seed=$(( idx - 67 ));       ri=0
elif (( idx < 85 )); then
    # RQ4 diagnostic extension: parents 3-7, each under data orders 0/1/2.
    # Tests whether shuffle divergence detects fragility across 8 parents
    # (3 already done in idx 57-62) rather than just 3.
    mode=parpath;    ri=2
    k=$(( idx - 70 ))
    parent=$(( k / 3 + 3 ))
    pathseed=$(( k % 3 ))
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
    ft20_lr1)
        set -- finetune.py --method structured --ratio "$ratio" --mode finetune \
            --epochs 20 --lr 0.1 --tag "structured_p${pct}_ft20_lr1" ;;
    parpath)
        set -- finetune.py --method structured --ratio 0.6 --mode finetune \
            --seed "$pathseed" \
            --base-ckpt "$PWD/checkpoints/best_baseline_seed${parent}.pt" \
            --tag "structured_p60_ft_par${parent}_path${pathseed}" ;;
    sp10)
        # RQ2 matched-nominal partner for unstructured p20 (133.5M vs 135.4M,
        # 1.4% apart). Also the closest accuracy match to the unstructured
        # plateau at ~0.902.
        set -- finetune.py --method structured --ratio 0.10 --mode finetune \
            --tag "structured_p10_finetune" ;;
    sp55)
        # RQ2 matched-nominal partner for unstructured p80 (33.4M vs 34.2M,
        # 2.5% apart). Nothing in the 0.2/0.4/0.6/0.8 grid lands near it.
        set -- finetune.py --method structured --ratio 0.55 --mode finetune \
            --tag "structured_p55_finetune" ;;
    repro)
        # Determinism check. Repeats structured p60 seed 0 at lr 0.01 exactly.
        # If it reproduces 0.1002, the collapse is a fixed consequence of the
        # initial condition; if it does not, training is not bit-reproducible
        # and every reported seed-to-seed difference needs that caveat.
        # A fresh tag is required: --resume against the existing one would
        # report "already completed".
        set -- finetune.py --method structured --ratio 0.6 --mode finetune \
            --tag "structured_p60_ft_repro" ;;
esac

# parpath builds its own --seed; everything else gets it appended here.
if [[ "$mode" == "parpath" ]]; then
    run_args=("$@")
else
    run_args=("$@" --seed "$seed")
fi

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
