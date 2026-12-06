#!/bin/bash
#SBATCH --job-name=gputest
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/gputest-%j.out

# Why this exists: job 13661469 died in step 1/6 with
#   CUDA_VISIBLE_DEVICES=7  torch=2.5.1+cu121  cuda_available=False
# even though nvidia-smi printed the A800. This script separates the three
# possible causes:
#   (a) the CVD index Slurm exports does not match the device the process can
#       actually open      -> "torch with CVD as set" fails, "CVD unset" works
#   (b) torch cannot load libcuda   -> both fail, but nvidia-smi -L succeeds
#   (c) the job never had a GPU     -> nvidia-smi itself fails
#
# Submit:  sbatch slurm/gpu/diag.slurm
# Read:    cat logs/gputest-<jobid>.out

echo "host=$(hostname)"
echo "CVD=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "--- scontrol ---"
scontrol show job "$SLURM_JOB_ID" | grep -Ei "gres|nodelist|tres"
echo "--- nvidia-smi -L ---"
nvidia-smi -L
echo "--- /dev/nvidia* ---"
ls -l /dev/nvidia* 2>&1 | head
echo "--- driver ---"
nvidia-smi --query-gpu=driver_version --format=csv,noheader
echo "--- libcuda ---"
ldconfig -p 2>/dev/null | grep -i libcuda

module load anaconda3
source activate prune-gpu

echo "--- torch with CVD as set ---"
python - <<'PY'
import os, torch, traceback
print("torch", torch.__version__, "compiled cuda", torch.version.cuda)
print("CVD", repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
print("is_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
try:
    x = torch.zeros(2, device="cuda")
    print("tensor OK", x.device)
except Exception:
    traceback.print_exc()
PY

echo "--- torch with CVD unset ---"
env -u CUDA_VISIBLE_DEVICES python -c "import torch; print('is_available', torch.cuda.is_available(), 'count', torch.cuda.device_count())"
