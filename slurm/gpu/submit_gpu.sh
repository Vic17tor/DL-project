#!/bin/bash
# GPU replication, consolidated to fit the QOS task limit.
#
# i64m1tga800u has MaxSubmitJobsPerUser=50, and it counts ARRAY TASKS. The full
# 139 runs as one-task-per-run exceeds 50, so training is grouped: each array
# task loops over its seeds.
#
# Chain (3 jobs, 49 tasks total):
#   baseline (array 0-7, 8 tasks, smoke as pre-step)
#     -> train (array 0-39, 40 tasks)
#         -> post (1 task: latency + eval + analyze)
#
# Run from ~/DL-project-gpu AFTER wiping checkpoints/ and outputs/.
#   bash slurm/gpu/submit_gpu.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

echo "=== submitting GPU pipeline (3 jobs, 49 tasks) ==="

BASE=$(sbatch --parsable slurm/gpu/baseline.slurm)
echo "baseline = $BASE  (8 tasks)"

TRAIN=$(sbatch --parsable --dependency=afterok:$BASE slurm/gpu/train.slurm)
echo "train    = $TRAIN  (40 tasks)"

POST=$(sbatch --parsable --dependency=afterok:$TRAIN slurm/gpu/post.slurm)
echo "post     = $POST  (1 task)"

echo ""
echo "=== submitted. Monitor with:  squeue -u \$USER ==="
