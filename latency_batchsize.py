"""Batch-size dependence of pruning speedup (RQ3 supplementary).

The outline's primary latency metric is batch 1; batch 128 is supplementary.
This script measures the same models at several batch sizes to answer "does the
practical speedup of structured pruning depend on inference batch size?"

For each batch size in {1, 8, 32, 128}, measure dense + unstructured p60 +
structured p20/p40/p60/p80 (and compute speedup vs dense at the same batch).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from config import Config
from model import AlexNetCIFAR
from train import get_device, set_threads
from prune import prune_unstructured, prune_structured, build_compact


def _load_state(path, device):
    ckpt = torch.load(path, map_location=device)
    return ckpt.get("state_dict", ckpt.get("model", ckpt))


def measure(model, device, input_shape, batch, warmup=50, groups=5, repeats=100):
    device = torch.device(device)
    model.to(device).eval()
    x = torch.randn(batch, *input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        means = []
        for _ in range(groups):
            if device.type == "cuda":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(repeats):
                    model(x)
                torch.cuda.synchronize()
            else:
                t0 = time.perf_counter()
                for _ in range(repeats):
                    model(x)
            means.append((time.perf_counter() - t0) / repeats * 1000.0)
    return statistics.median(means)


def main():
    ap = argparse.ArgumentParser(description="Batch-size latency scan")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--base-ckpt", type=str, default="")
    args = ap.parse_args()

    set_threads(args.threads)
    device = get_device()
    base = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(base, "checkpoints")
    cfg = Config()
    input_shape = (3, cfg.data.image_size, cfg.data.image_size)

    dense_path = args.base_ckpt or os.path.join(ckpt_dir, "best_baseline_seed0.pt")
    dense = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    dense.load_state_dict(_load_state(dense_path, device))

    models = {"dense": dense}
    for method in ("unstructured", "structured"):
        for ratio in (0.2, 0.4, 0.6, 0.8):
            key = f"{method}_p{int(ratio*100)}"
            if method == "unstructured":
                models[key], _ = prune_unstructured(dense, ratio)
            else:
                keep = prune_structured(dense, ratio)[1]
                models[key] = build_compact(dense, keep)

    print(f"device={device} threads={args.threads}")
    print(f"{'batch':>6s} " + "".join(f"{m:>10s}" for m in models))
    rows = {}
    for batch in (1, 8, 32, 128):
        line = f"{batch:>6d} "
        rows[batch] = {}
        for name, model in models.items():
            ms = measure(model, device, input_shape, batch)
            rows[batch][name] = ms
            line += f"{ms:>10.3f} "
        print(line)

    print("\nspeedup vs dense (per batch size):")
    print(f"{'batch':>6s} " + "".join(f"{k:>10s}" for k in models if k != "dense"))
    for batch in (1, 8, 32, 128):
        d = rows[batch]["dense"]
        line = f"{batch:>6d} "
        for name in models:
            if name != "dense":
                line += f"{d/rows[batch][name]:>10.2f} "
        print(line)

    out = os.path.join(base, "outputs", "latency_batchsize.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "threads": args.threads, "rows": rows}, f, indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
