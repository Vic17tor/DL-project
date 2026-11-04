"""Verify the dense baselines: checkpoint contents and reproduced validation accuracy.

Checks, per seed:
  - the checkpoint loads into the architecture defined in config.py
  - the architecture shapes match what step 01 recorded (structure.json)
  - re-evaluating the saved best weights on the validation split reproduces
    the recorded val_acc (catches wrong split, wrong normalization, stale files)

Usage:
  python verify_baseline.py [--data-dir DIR] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from config import Config
from data import build_dataloaders
from eval import evaluate
from model import AlexNetCIFAR


def main():
    parser = argparse.ArgumentParser(description="Verify dense baseline checkpoints")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    base = os.path.dirname(os.path.abspath(__file__))
    cfg = Config()
    cfg.data.root = args.data_dir or base

    meta_path = os.path.join(base, "outputs", "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        cfg.data.mean = tuple(meta["mean"])
        cfg.data.std = tuple(meta["std"])

    print(f"data root : {cfg.data.root}")
    print(f"normalize : mean={cfg.data.mean} std={cfg.data.std}")

    expected = None
    struct_path = os.path.join(base, "outputs", "structure.json")
    if os.path.exists(struct_path):
        with open(struct_path, encoding="utf-8") as f:
            expected = json.load(f)["total_params"]

    _, val_loader, _ = build_dataloaders(
        cfg.data.root, os.path.join(base, "outputs", "indices.npz"),
        cfg.data.mean, cfg.data.std, cfg.train.batch_size, seed=0)

    model = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    actual = sum(p.numel() for p in model.parameters())
    print(f"arch params: {actual:,} (step-01 structure.json: {expected:,})")

    ok = True
    if expected is not None and actual != expected:
        print("  MISMATCH: architecture does not match step-01 structure")
        ok = False

    for seed in args.seeds:
        path = os.path.join(base, "checkpoints", f"best_baseline_seed{seed}.pt")
        if not os.path.exists(path):
            print(f"\nseed {seed}: MISSING {path}")
            ok = False
            continue

        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        result = evaluate(model, val_loader, "cpu")
        recorded = float(ckpt["val_acc"])
        recomputed = float(result["accuracy"])
        delta = abs(recorded - recomputed)

        status = "OK" if delta < 1e-6 else ("CLOSE" if delta < 1e-4 else "MISMATCH")
        if status == "MISMATCH":
            ok = False
        print(f"\nseed {seed}: epoch={ckpt['epoch']} recorded={recorded:.6f} "
              f"recomputed={recomputed:.6f} delta={delta:.2e} -> {status}")

    print("\nshapes:")
    for name in ("conv1", "conv2", "conv3", "conv4", "conv5"):
        print(f"  {name} weight {tuple(getattr(model, name).weight.shape)} "
              f"bias={getattr(model, name).bias is not None}")
    print(f"  classifier    weight {tuple(model.classifier[-1].weight.shape)}")

    print("\nRESULT:", "ALL OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
