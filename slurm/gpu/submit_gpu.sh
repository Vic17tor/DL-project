#!/bin/bash
# Full GPU replication, submitted as fine-grained jobs chained with afterok.
# Run from ~/DL-project-gpu AFTER wiping checkpoints/ and outputs/ (see below).
#
#   bash slurm/gpu/submit_gpu.sh
#
# The chain:
#   smoke -> baseline(0-7) -> {finetune, scratch, scratch20, control, ft100,
#   ft20, lr001, parpath, repro, latency}
#          -> {eval_test, eval_pruned} -> analyze
#
# Every training step passes --resume, so a timeout/restart continues from
# checkpoints. Each array task requests its own GPU, so the 8 baselines (and
# every other array) run in parallel rather than sequentially.

set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

echo "=== submitting GPU pipeline ==="

# 0. smoke test (hard gate; everything else waits on it)
SMOKE=$(sbatch --parsable slurm/gpu/smoke.slurm)
echo "smoke       = $SMOKE"

# 1. dense baselines x8
BASE=$(sbatch --parsable --dependency=afterok:$SMOKE slurm/gpu/baseline.slurm)
echo "baseline    = $BASE"

# 2. everything that depends on the baselines
FT=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/finetune.slurm)
SC=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/scratch.slurm)
SC20=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/scratch20.slurm)
CTL=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/control.slurm)
FT100=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/ft100.slurm)
FT20=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/ft20.slurm)
LR001=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/lr001.slurm)
PAR=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/parpath.slurm)
REPRO=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/repro.slurm)
LAT=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/latency.slurm)
echo "finetune    = $FT"
echo "scratch     = $SC"
echo "scratch20   = $SC20"
echo "control     = $CTL"
echo "ft100       = $FT100"
echo "ft20        = $FT20"
echo "lr001       = $LR001"
echo "parpath     = $PAR"
echo "repro       = $REPRO"
echo "latency     = $LAT"

# 3. evaluation (needs every training checkpoint)
TRAIN="$FT:$SC:$SC20:$CTL:$FT100:$FT20:$LR001:$PAR:$REPRO"
EVT=$(sbatch --parsable --dependency=afterok:$TRAIN slurm/gpu/eval_test.slurm)
EVP=$(sbatch --parsable --dependency=afterok:$TRAIN slurm/gpu/eval_pruned.slurm)
echo "eval_test   = $EVT"
echo "eval_pruned = $EVP"

# 4. analysis (needs eval + latency)
AN=$(sbatch --parsable --dependency=afterok:$EVT:$EVP:$LAT slurm/gpu/analyze.slurm)
echo "analyze     = $AN"

echo ""
echo "=== chain submitted. Monitor with:  squeue -u \$USER ==="
