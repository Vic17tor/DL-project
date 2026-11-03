# Pruning Project — Step 01 (建立設定與資料)

Code for the DSAA 2012 Deep Learning project *From Sparsity to Speedup*.

## Setup (CPU, no NVIDIA GPU)

```powershell
# CPU-only PyTorch wheels
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# remaining deps
python -m pip install -r requirements.txt
```

## Run step 01

```powershell
python main.py --data-dir <path_to_cifar10_root>
```

`--data-dir` should point to the folder that *contains* `cifar-10-batches-py/`
(or pass `--download` to let torchvision fetch CIFAR-10 for you).

## Outputs (written to `outputs/`)

| file          | what it is                                              |
|---------------|---------------------------------------------------------|
| `env.json`    | hardware & software versions (CPU, RAM, torch, ...)     |
| `config.json` | fixed configuration snapshot (split, model, recipe, ...)|
| `indices.npz` | stratified train/val/test indices (seed 42)             |
| `meta.json`   | split sizes + train-split normalization mean/std        |
| `structure.json` | model layer structure table                           |

## Modules

| file            | purpose                                              |
|-----------------|------------------------------------------------------|
| `config.py`     | fixed settings (single source of truth)              |
| `data.py`       | CIFAR-10 loading, split, normalization, transforms   |
| `model.py`      | AlexNet-style CNN + structure table                  |
| `eval.py`       | evaluation flow (accuracy/loss)                      |
| `utils.py`      | seeding, env logging, JSON IO                        |
| `main.py`       | step-01 entry point                                  |
