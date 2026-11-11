"""Layer-wise latency profile: where does the non-arithmetic time go?

Why this exists: the whole-model affine fit (latency ~ a*MACs + c) has two
parameters and five points, and the five models differ simultaneously in MAC
count, channel counts, activation size and memory traffic. It therefore cannot
identify *why* the intercept exists. This script measures per-stage time by
prefix truncation and regresses stage time on two quantities that are not
collinear across stages:

    MACs   ~ C_in * C_out * H * W        (arithmetic)
    elems  ~ (C_in*H*W + C_out*H*W)      (memory traffic)

H*W varies across the five stages (32^2, 16^2, 8^2, 8^2, 8^2), so the two
regressors are separable, and the intercept of the fit is a direct estimate of
per-call dispatch overhead rather than an artefact of the model family.

Prefixes (no forward hooks -- hook overhead would swamp conv1):
    P1 = conv1+relu+pool          P4 = P3 + conv4+relu
    P2 = P1 + conv2+relu+pool     P5 = P4 + conv5+relu+pool
    P3 = P2 + conv3+relu          P6 = P5 + classifier  (== full model)
Stage time = difference of adjacent prefix times.

Usage:
    python profile_layers.py [--threads 32] [--batches 1 128] [--rounds 3]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np
import torch
from torch import nn

from config import Config
from model import AlexNetCIFAR
from prune import prune_unstructured, structured_keep_indices, build_compact
from train import get_device, set_threads
from utils import load_checkpoint_state

STRUCTURED_RATIOS = (0.2, 0.4, 0.6, 0.8, 0.1, 0.3, 0.5, 0.7, 0.9)
UNSTRUCTURED_RATIOS = (0.2, 0.4, 0.6, 0.8)


def build_prefixes(model):
    """Return the six cumulative prefixes, sharing the model's own modules."""
    p1 = nn.Sequential(model.conv1, model.relu, model.pool)
    p2 = nn.Sequential(p1, model.conv2, model.relu, model.pool)
    p3 = nn.Sequential(p2, model.conv3, model.relu)
    p4 = nn.Sequential(p3, model.conv4, model.relu)
    p5 = nn.Sequential(p4, model.conv5, model.relu, model.pool)
    p6 = nn.Sequential(p5, model.classifier)
    return [p1, p2, p3, p4, p5, p6]


def stage_costs(model, input_shape):
    """Per-stage MACs and memory traffic, derived from real tensor shapes."""
    prefixes = build_prefixes(model)
    x0 = torch.zeros(1, *input_shape)
    prev_numel = x0.numel()
    rows = []
    convs = [model.conv1, model.conv2, model.conv3, model.conv4, model.conv5]

    with torch.no_grad():
        outputs = [p(x0) for p in prefixes]

    for i, out in enumerate(outputs):
        out_numel = out.numel()
        if i < 5:
            w = convs[i].weight
            fan_in = int(w.shape[1] * w.shape[2] * w.shape[3])
        else:
            w = model.classifier[-1].weight
            fan_in = int(w.shape[1])
        macs = out_numel * fan_in
        rows.append({"stage": i + 1, "out_numel": out_numel,
                     "in_numel": prev_numel, "macs": macs,
                     "elems": prev_numel + out_numel})
        prev_numel = out_numel
    return rows


def time_module(module, x, device, warmup, groups, repeats):
    module.eval()
    with torch.no_grad():
        for _ in range(warmup):
            module(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        means = []
        for _ in range(groups):
            if device.type == "cuda":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(repeats):
                    module(x)
                torch.cuda.synchronize()
            else:
                t0 = time.perf_counter()
                for _ in range(repeats):
                    module(x)
            means.append((time.perf_counter() - t0) / repeats * 1000.0)
    return statistics.median(means)


# (warmup, groups, repeats) chosen so each prefix costs roughly 0.8 s at
# either batch size -- otherwise batch 128 would dominate the run.
REPEATS = {1: (50, 10, 100), 128: (10, 3, 10)}


def profile_model(model, device, input_shape, batches, rounds):
    """Return {batch: [cumulative_ms for P1..P6]} using the median over rounds."""
    prefixes = build_prefixes(model)
    out = {}
    for b in batches:
        x = torch.randn(b, *input_shape, device=device)
        warmup, groups, reps = REPEATS.get(b, (20, 10, 50))
        per_prefix = []
        for p in prefixes:
            p.to(device)
            vals = [time_module(p, x, device, warmup, groups, reps)
                    for _ in range(rounds)]
            per_prefix.append(statistics.median(vals))
        out[b] = per_prefix
    return out


def fit_stage_model(records):
    """OLS: stage_time ~ a*macs + b*elems + c, pooled over stages and models."""
    X = np.array([[r["macs"], r["elems"], 1.0] for r in records], dtype=float)
    y = np.array([r["stage_ms"] for r in records], dtype=float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"a_ms_per_mac": coef[0], "b_ms_per_elem": coef[1],
            "c_ms_intercept": coef[2], "r2": r2,
            "n_points": len(records)}


def main():
    ap = argparse.ArgumentParser(description="Layer-wise latency profile")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--base-ckpt", type=str, default="")
    ap.add_argument("--seed", type=int, default=0, help="dense checkpoint seed")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 128])
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    set_threads(args.threads)
    device = get_device()
    base = os.path.dirname(os.path.abspath(__file__))
    cfg = Config()
    input_shape = (3, cfg.data.image_size, cfg.data.image_size)

    ckpt = args.base_ckpt or os.path.join(
        base, "checkpoints", f"best_baseline_seed{args.seed}.pt")
    dense = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    dense.load_state_dict(load_checkpoint_state(ckpt, device))
    dense = dense.to(device)

    models = {"dense": dense}
    for r in STRUCTURED_RATIOS:
        keep = structured_keep_indices(dense, r)
        models[f"structured_p{int(round(r * 100))}"] = build_compact(dense, keep).to(device)
    for r in UNSTRUCTURED_RATIOS:
        m, _ = prune_unstructured(dense, r)
        models[f"unstructured_p{int(round(r * 100))}"] = m.to(device)

    print(f"device={device} threads={args.threads or 'default'} "
          f"batches={args.batches} rounds={args.rounds} models={len(models)}")

    result = {"device": str(device), "threads": args.threads,
              "input_shape": list(input_shape), "rounds": args.rounds,
              "models": {}, "fits": {}}

    for name, model in models.items():
        costs = stage_costs(model, input_shape)
        prof = profile_model(model, device, input_shape, args.batches, args.rounds)
        stages = []
        for b in args.batches:
            cum = prof[b]
            prev = 0.0
            for i in range(6):
                stages.append({"model": name, "batch": b, "stage": i + 1,
                               "cumulative_ms": cum[i],
                               "stage_ms": cum[i] - prev,
                               "macs": costs[i]["macs"],
                               "elems": costs[i]["elems"]})
                prev = cum[i]
        result["models"][name] = stages
        print(f"  {name:18s} " + " ".join(
            f"b{b}: " + "/".join(f"{s['stage_ms']:.3f}" for s in stages if s["batch"] == b)
            for b in args.batches))

    for b in args.batches:
        recs = [s for v in result["models"].values() for s in v if s["batch"] == b]
        fit = fit_stage_model(recs)
        result["fits"][str(b)] = fit
        print(f"\n[batch {b}]  stage_ms ~ a*MACs + b*elems + c   (n={fit['n_points']})")
        print(f"  a = {fit['a_ms_per_mac'] * 1e6:9.4f}  ms per M MAC")
        print(f"  b = {fit['b_ms_per_elem'] * 1e6:9.4f}  ms per M element")
        print(f"  c = {fit['c_ms_intercept'] * 1e3:9.4f}  us per stage call")
        print(f"  R2 = {fit['r2']:.4f}")
        dense_stages = [s for s in result["models"]["dense"] if s["batch"] == b]
        tot = sum(s["stage_ms"] for s in dense_stages)
        print(f"  dense total = {tot:.4f} ms;  "
              f"6 stage calls * c = {6 * fit['c_ms_intercept']:.4f} ms "
              f"({100 * 6 * fit['c_ms_intercept'] / tot:.1f}% of it)")

    out = os.path.join(base, "outputs", "layer_profile.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
