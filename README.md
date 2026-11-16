# From Sparsity to Speedup

When does pruning actually accelerate inference? A CIFAR-10 + AlexNet-style CNN study comparing **unstructured** (magnitude) and **structured** (filter L1-norm) pruning across 20–80% ratios, measuring accuracy and batch-1 latency on **both CPU and GPU**.

DSAA 2012 Deep Learning course project (Fall 2026, HKUST-GZ).

## Branches

| branch | hardware | PyTorch |
|---|---|---|
| `main` | Intel Xeon Platinum 8358P (CPU) | 2.15 (CPU build) |
| `gpu`  | NVIDIA A800 | 2.5.1 (CUDA 12.1, cuDNN 9.1.0) |

## Requirements

- Python 3.12
- CPU branch: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- GPU branch: `pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121`
- CIFAR-10 (torchvision auto-downloads it)

## Reproduction

```bash
# 1. data split + normalization (writes outputs/indices.npz, meta.json)
python main.py --data-dir <dir_containing_cifar10>

# 2. dense baselines (seed 0..7)
python train_baseline.py --seed 0

# 3. prune + fine-tune / scratch
python finetune.py --method structured --ratio 0.6 --mode finetune --seed 0
python finetune.py --method structured --ratio 0.6 --mode scratch --seed 0

# 4. latency (exclusive node; threads 32 or 1)
python latency_protocol.py --threads 32
python latency_protocol.py --threads 1 --out latency_protocol_threads1.json

# 5. held-out test evaluation (pre-registered)
python eval_test.py

# 6. aggregate + realization
python analyze.py

# 7. figures (needs cpu_test/gpu_test/cpu_lat32/cpu_lat1/gpu_lat under figures_data/)
python make_figures.py --data figures_data
```

## Key files

| file | purpose |
|---|---|
| `config.py` | fixed hyperparameters (single source of truth) |
| `data.py` | CIFAR-10 split, normalization, augmentation |
| `model.py` | AlexNet-style CNN (64/192/384/256/256 channels) |
| `prune.py` | unstructured (|w| mask) + structured (L1 filter) pruning |
| `finetune.py` | fine-tune / scratch entry point |
| `latency_protocol.py` | interleaved batch-1 + batch-sweep latency |
| `eval_test.py` | pre-registered test-set evaluation (select-on-val, report-test) |
| `analyze.py` | aggregation, matched pairs, realization |
| `metrics.py` | dense/nominal MAC accounting |
| `make_figures.py` | report figures |

## Key result

Realization (measured latency reduction ÷ nominal MAC reduction) spans **negative values on GPU batch-1** (pruning is slightly *slower*) to **≈0.9 on CPU single-thread** — the speedup gap is governed by the hardware's overhead-to-compute ratio, not by nominal compression alone.

All result files (accuracy, latency, MACs) are under `outputs/`.
