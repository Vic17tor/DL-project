"""Measure training speed at different CPU thread counts.

Runs a fixed number of training batches for each thread setting and reports
seconds per batch plus an estimated seconds-per-epoch, so the HPC job can pick
the best thread count instead of guessing.

Usage:
  python benchmark_threads.py --threads 8 16 32 64 --batches 100
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn

from config import Config
from data import build_dataloaders
from model import AlexNetCIFAR
from utils import seed_everything


def main():
    parser = argparse.ArgumentParser(description="CPU thread-count benchmark")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--batches", type=int, default=100,
                        help="number of training batches to time per setting")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    cfg = Config()
    cfg.data.root = args.data_dir or base

    meta_path = os.path.join(base, "outputs", "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        cfg.data.mean = tuple(meta["mean"])
        cfg.data.std = tuple(meta["std"])

    seed_everything(0)
    train_loader, _, _ = build_dataloaders(
        cfg.data.root, os.path.join(base, "outputs", "indices.npz"),
        cfg.data.mean, cfg.data.std, cfg.train.batch_size, seed=0)

    print(f"batches/epoch = {len(train_loader)}", flush=True)
    print(f"{'threads':>8} {'s/batch':>10} {'est. s/epoch':>14} {'est. h/100ep':>14}",
          flush=True)

    results = []
    for nt in args.threads:
        torch.set_num_threads(nt)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        model = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes).to("cpu")
        model.init_weights()
        optimizer = torch.optim.SGD(
            model.parameters(), lr=cfg.train.base_lr,
            momentum=cfg.train.momentum, weight_decay=cfg.train.weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        it = iter(train_loader)
        for _ in range(args.warmup):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(train_loader)
                x, y = next(it)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()

        t0 = time.time()
        for _ in range(args.batches):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(train_loader)
                x, y = next(it)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()
        elapsed = time.time() - t0

        s_per_batch = elapsed / args.batches
        s_per_epoch = s_per_batch * len(train_loader)
        print(f"{nt:>8} {s_per_batch:>10.4f} {s_per_epoch:>14.1f} "
              f"{s_per_epoch * 100 / 3600:>14.2f}", flush=True)
        results.append({"threads": nt, "s_per_batch": s_per_batch,
                        "s_per_epoch": s_per_epoch,
                        "h_per_100_epochs": s_per_epoch * 100 / 3600})

    best = min(results, key=lambda r: r["s_per_epoch"])
    print(f"\nfastest: {best['threads']} threads "
          f"({best['h_per_100_epochs']:.2f} h / 100 epochs)", flush=True)

    out = os.path.join(base, "outputs", "thread_benchmark.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"batches_per_epoch": len(train_loader),
                   "results": results, "best": best}, f, indent=2)
    print(f"written -> {out}", flush=True)


if __name__ == "__main__":
    main()
