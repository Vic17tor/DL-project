"""Latency measurement (RQ3) following the project outline protocol.

Primary metric: batch-1 model forward latency; speedup = baseline latency /
model latency.  Protocol (outline / 05):
  - same hardware / device / framework / FP32 / thread settings for all models
  - model in eval + inference mode, input already on device (no I/O, no
    preprocessing in the timed region)
  - 100 warm-up forwards, then 10 groups of 200 forwards each; report the
    median of the per-group mean latencies and the fluctuation
  - CPU: fix thread count; GPU: use CUDA events / correct synchronization
  - no compile / quantization in the main experiment

Run with --exclusive on a dedicated node so other jobs don't add noise.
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


def measure_forward(model, device, input_shape, warmup=100, groups=10,
                    repeats=200):
    """Return (median_ms, group_means_ms, per_forward_ms)."""
    device = torch.device(device)
    model.to(device).eval()
    x = torch.randn(1, *input_shape, device=device)

    # warm-up (not timed)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()

    group_means = []
    per_forward = []
    with torch.no_grad():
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
            elapsed = time.perf_counter() - t0
            group_means.append(elapsed / repeats * 1000.0)

    median_ms = statistics.median(group_means)
    return median_ms, group_means, statistics.mean(group_means)


def main():
    parser = argparse.ArgumentParser(description="Batch-1 forward latency (RQ3)")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--base-ckpt", type=str, default="",
                        help="dense baseline checkpoint (required for pruning)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()

    set_threads(args.threads)
    device = get_device()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    cfg = Config()
    input_shape = (3, cfg.data.image_size, cfg.data.image_size)

    dense_path = args.base_ckpt or os.path.join(ckpt_dir, "best_baseline_seed0.pt")
    if not os.path.exists(dense_path):
        raise SystemExit(f"dense checkpoint not found: {dense_path}")

    dense = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    dense.load_state_dict(_load_state(dense_path, device))

    print(f"device={device} threads={args.threads or 'default'} "
          f"warmup={args.warmup} groups={args.groups} repeats={args.repeats}")

    rows = []
    base_med, base_groups, _ = measure_forward(
        dense, device, input_shape, args.warmup, args.groups, args.repeats)
    rows.append({"model": "dense", "method": None, "ratio": 0.0,
                 "median_ms": base_med, "group_means_ms": base_groups,
                 "speedup": 1.0})
    print(f"dense          median={base_med:.4f} ms  speedup=1.000x")

    for method in ("unstructured", "structured"):
        for ratio in (0.2, 0.4, 0.6, 0.8):
            if method == "unstructured":
                model, _ = prune_unstructured(dense, ratio)
            else:
                keep = prune_structured(dense, ratio)[1]
                model = build_compact(dense, keep)
            med, groups, _ = measure_forward(
                model, device, input_shape, args.warmup, args.groups, args.repeats)
            speedup = base_med / med
            rows.append({"model": f"{method}_p{int(ratio*100)}",
                         "method": method, "ratio": ratio,
                         "median_ms": med, "group_means_ms": groups,
                         "speedup": speedup})
            print(f"{method:12s} p{int(ratio*100):3d}  median={med:.4f} ms  "
                  f"speedup={speedup:.3f}x")

    out = os.path.join(base_dir, "outputs", "latency.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "threads": args.threads,
                   "input_shape": list(input_shape), "warmup": args.warmup,
                   "groups": args.groups, "repeats": args.repeats,
                   "rows": rows}, f, indent=2)
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
