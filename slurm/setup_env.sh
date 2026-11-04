#!/bin/bash
# One-time environment setup on the HKUST-GZ HPC login node.
#   bash slurm/setup_env.sh
#
# Creates a conda env named "prune" with CPU PyTorch. Switch to the CUDA wheel
# (--index-url .../whl/cu121) if the project ends up training on GPU.

set -euo pipefail

ENV_NAME="${ENV_NAME:-prune}"

module load anaconda3

if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "conda env '${ENV_NAME}' already exists; skipping create"
else
  conda create -n "$ENV_NAME" python=3.11 -y
fi

# shellcheck disable=SC1091
source activate "$ENV_NAME"

pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir numpy matplotlib tqdm

python - <<'PY'
import torch, torchvision, numpy
print("torch      :", torch.__version__)
print("torchvision:", torchvision.__version__)
print("numpy      :", numpy.__version__)
print("cuda avail :", torch.cuda.is_available())
print("threads    :", torch.get_num_threads())
PY
