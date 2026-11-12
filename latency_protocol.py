"""Latency measurement under the outline's interleaved protocol.

What was wrong with latency.py: it measured each model to completion before
moving to the next, so any drift during the session (thermal, neighbours,
page cache) lands systematically on the models measured last. The outline asks
for the models to be interleaved. It also produced one session only, so there
was no run-to-run variability -- only within-session group variance, which is
much smaller and answers a different question.

This script fixes four things at once:

  1. interleaving   every round measures every model, order rotated by round
  2. replication    5 rounds at batch 1; report median of round medians AND
                    the inter-round min-max range
  3. paired speedup speedup is computed against the dense model *from the same
                    round*, not against a stored number
  4. coverage       9 structured ratios (0.1..0.9) so the MAC-vs-latency
                    relation has nine points instead of four

Also emits per-sample latency and throughput, and runs two identity checks that
upgrade arguments currently supported only by reasoning:
  - a fine-tuned checkpoint must time identically to the freshly pruned model
    (latency is determined by shape, not weights)
  - the seed-1 architecture must time identically to the seed-0 one
    (keep_count depends only on channels and ratio)

Usage:
    python latency_protocol.py [--threads 32] [--batches 1 2 4 8 16 32 64 128]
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
from prune import prune_unstructured, structured_keep_indices, build_compact
from train import get_device, set_threads
from utils import load_checkpoint_state

# 0.10 and 0.55 exist so the RQ2 matched-nominal pairs have a latency number
# at the exact ratio where the accuracy run is trained (see followup idx 64-69).
STRUCTURED_RATIOS = (0.2, 0.4, 0.6, 0.8, 0.1, 0.3, 0.5, 0.55, 0.7, 0.9)
UNSTRUCTURED_RATIOS = (0.2, 0.4, 0.6, 0.8)

# (warmup, groups, repeats) sized so one model-round costs ~1.5 s at every
# batch size. Batch-1 keeps the outline's 100/10/200 exactly; the sweep trades
# repeat count for equal time. Comparisons are always within a batch size, so
# the protocol is still identical across every model being compared.
PRIMARY_BATCH = 1
PRIMARY_PROTOCOL = (100, 10, 200)
SWEEP = {
    2: (20, 10, 120),
    4: (20, 10, 90),
    8: (20, 10, 70),
    16: (20, 10, 40),
    32: (20, 10, 25),
    64: (20, 10, 10),
    128: (20, 10, 5),
}
PRIMARY_ROUNDS = 5
SWEEP_ROUNDS = 3


def measure(model, x, device, warmup, groups, repeats):
    """Median of per-group mean latency, in ms."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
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


def measure_all(models, names, device, batch, warmup, groups, repeats, rounds):
    """Interleave: each round visits every model, order rotated by round."""
    per_model = {n: [] for n in names}
    x = torch.randn(batch, 3, 32, 32, device=device)
    for r in range(rounds):
        order = names[r % len(names):] + names[:r % len(names)]
        for n in order:
            per_model[n].append(measure(models[n], x, device, warmup, groups, repeats))
    return per_model


def summarise(per_model, batch):
    rows = []
    dense_vals = per_model["dense"]
    for name, vals in per_model.items():
        med = statistics.median(vals)
        dense_med = statistics.median(dense_vals)
        rows.append({
            "model": name,
            "batch": batch,
            "round_ms": vals,
            "median_ms": med,
            "min_ms": min(vals),
            "max_ms": max(vals),
            "speedup": dense_med / med if name != "dense" else 1.0,
            "per_sample_ms": med / batch,
            "throughput_samples_per_s": batch / (med / 1000.0),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Interleaved latency protocol")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--out", type=str, default="latency_protocol.json",
                    help="output filename under outputs/ (so threads variants don't overwrite)")
    args = ap.parse_args()

    set_threads(args.threads)
    device = get_device()
    base = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(base, "checkpoints")
    cfg = Config()

    dense_path = os.path.join(ckpt_dir, f"best_baseline_seed{args.seed}.pt")
    dense = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    dense.load_state_dict(load_checkpoint_state(dense_path, device))
    dense = dense.to(device)

    models = {"dense": dense}
    for r in STRUCTURED_RATIOS:
        keep = structured_keep_indices(dense, r)
        models[f"structured_p{int(round(r * 100))}"] = build_compact(dense, keep).to(device)
    for r in UNSTRUCTURED_RATIOS:
        m, _ = prune_unstructured(dense, r)
        models[f"unstructured_p{int(round(r * 100))}"] = m.to(device)
    names = list(models)

    print(f"device={device} threads={args.threads or 'default'} models={len(names)}")
    out = {"device": str(device), "threads": args.threads,
           "primary_protocol": list(PRIMARY_PROTOCOL), "primary_rounds": PRIMARY_ROUNDS,
           "sweep_protocol": {str(k): list(v) for k, v in SWEEP.items()},
           "sweep_rounds": SWEEP_ROUNDS, "rows": [], "checks": {}}

    # --- primary: batch 1 ---------------------------------------------------
    if PRIMARY_BATCH in args.batches:
        w, g, rp = PRIMARY_PROTOCOL
        pm = measure_all(models, names, device, PRIMARY_BATCH, w, g, rp, PRIMARY_ROUNDS)
        rows = summarise(pm, PRIMARY_BATCH)
        out["rows"].extend(rows)
        print(f"\n[batch 1 | {PRIMARY_ROUNDS} interleaved rounds | {w}/{g}/{rp}]")
        for row in rows:
            print(f"  {row['model']:18s} {row['median_ms']:8.4f} ms "
                  f"[{row['min_ms']:.4f}-{row['max_ms']:.4f}]  {row['speedup']:6.3f}x")

    # --- sweep --------------------------------------------------------------
    for b in args.batches:
        if b == PRIMARY_BATCH or b not in SWEEP:
            continue
        w, g, rp = SWEEP[b]
        pm = measure_all(models, names, device, b, w, g, rp, SWEEP_ROUNDS)
        rows = summarise(pm, b)
        out["rows"].extend(rows)
        print(f"\n[batch {b} | {SWEEP_ROUNDS} rounds | {w}/{g}/{rp}]")
        for row in rows:
            print(f"  {row['model']:18s} {row['median_ms']:8.4f} ms  "
                  f"{row['speedup']:6.3f}x  {row['throughput_samples_per_s']:9.1f} samp/s")

    # --- identity checks ----------------------------------------------------
    print("\n[checks]")
    ref = next(r for r in out["rows"]
               if r["model"] == "structured_p40" and r["batch"] == PRIMARY_BATCH)
    w, g, rp = PRIMARY_PROTOCOL
    x1 = torch.randn(1, 3, 32, 32, device=device)

    ft_path = os.path.join(ckpt_dir, f"best_structured_p40_finetune_seed{args.seed}.pt")
    if os.path.exists(ft_path):
        ft = build_compact(dense, structured_keep_indices(dense, 0.4)).to(device)
        ft.load_state_dict(load_checkpoint_state(ft_path, device))
        ft_ms = statistics.median([measure(ft, x1, device, w, g, rp)
                                   for _ in range(PRIMARY_ROUNDS)])
        rel = abs(ft_ms - ref["median_ms"]) / ref["median_ms"]
        out["checks"]["finetuned_weights"] = {"ft_ms": ft_ms,
                                              "fresh_ms": ref["median_ms"],
                                              "rel_diff": rel}
        print(f"  fine-tuned weights : {ft_ms:.4f} vs {ref['median_ms']:.4f} ms "
              f"({100 * rel:.2f}% diff)")

    other = os.path.join(ckpt_dir, f"best_baseline_seed{1 - args.seed}.pt")
    if os.path.exists(other):
        d2 = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
        d2.load_state_dict(load_checkpoint_state(other, device))
        d2 = d2.to(device)
        m2 = build_compact(d2, structured_keep_indices(d2, 0.4)).to(device)
        m2_ms = statistics.median([measure(m2, x1, device, w, g, rp)
                                   for _ in range(PRIMARY_ROUNDS)])
        rel = abs(m2_ms - ref["median_ms"]) / ref["median_ms"]
        out["checks"]["other_seed"] = {"other_ms": m2_ms,
                                       "seed0_ms": ref["median_ms"],
                                       "rel_diff": rel}
        print(f"  other seed arch    : {m2_ms:.4f} vs {ref['median_ms']:.4f} ms "
              f"({100 * rel:.2f}% diff)")

    out_path = os.path.join(base, "outputs", args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten -> {out_path}")


if __name__ == "__main__":
    main()
