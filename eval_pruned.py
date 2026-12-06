"""Evaluate pruning damage before and after fine-tuning (RQ1).

Fills the outline requirement "剪完立即評估，再以共同 recipe 微調及評估",
which separates immediate pruning damage from what fine-tuning can recover.

For every (seed, method, ratio) it records:
  - accuracy right after pruning (no fine-tuning)
  - accuracy of the fine-tuned checkpoint, if it exists
  - efficiency: tensor params, dense MACs, nominal MACs, sparsity

Usage:
  python eval_pruned.py [--data-dir DIR] [--seeds 0 1 2] [--threads 32]
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from config import Config
from data import build_dataloaders
from eval import evaluate
from metrics import summary
from model import AlexNetCIFAR
from prune import (prune_unstructured, structured_keep_indices, build_compact)
from train import get_device
from utils import load_checkpoint_state

# 0.10 and 0.55 are the RQ2 matched-nominal partners for unstructured p20 and
# p80 (followup idx 64-69). Without them here, prune_eval.json has no dense-MAC
# entry for those two structured models and the matching cannot be reported.
RATIOS = (0.1, 0.2, 0.4, 0.55, 0.6, 0.8)
METHODS = ("unstructured", "structured")


def make_pruned(dense, method, ratio):
    if method == "unstructured":
        model, _ = prune_unstructured(dense, ratio)
    else:
        keep = structured_keep_indices(dense, ratio)
        model = build_compact(dense, keep)
    return model


def main():
    ap = argparse.ArgumentParser(description="Post-prune / post-finetune evaluation")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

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

    _, val_loader, _ = build_dataloaders(
        cfg.data.root, os.path.join(base, "outputs", "indices.npz"),
        cfg.data.mean, cfg.data.std, cfg.train.batch_size, seed=0)

    device = get_device()
    print(f"device={device}")

    rows = []
    for seed in args.seeds:
        dense_path = os.path.join(base, "checkpoints", f"best_baseline_seed{seed}.pt")
        if not os.path.exists(dense_path):
            print(f"seed {seed}: missing dense checkpoint, skipped")
            continue
        dense = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
        dense.load_state_dict(load_checkpoint_state(dense_path, device))
        dense = dense.to(device)
        dense_acc = evaluate(dense, val_loader, device)["accuracy"]
        dense_eff = summary(dense)
        rows.append(dict(seed=seed, method="dense", ratio=0.0,
                         acc_post=None, acc_finetuned=dense_acc,
                         acc_scratch=None, **dense_eff))
        print(f"seed {seed} dense: val_acc={dense_acc:.4f}")

        for method in METHODS:
            for ratio in RATIOS:
                pct = int(round(ratio * 100))
                model = make_pruned(dense, method, ratio).to(device)
                post = evaluate(model, val_loader, device)["accuracy"]
                eff = summary(model)

                ft_path = os.path.join(
                    base, "checkpoints", f"best_{method}_p{pct}_finetune_seed{seed}.pt")
                ft_acc = None
                if os.path.exists(ft_path):
                    model.load_state_dict(load_checkpoint_state(ft_path, device))
                    ft_acc = evaluate(model, val_loader, device)["accuracy"]

                rows.append(dict(seed=seed, method=method, ratio=ratio,
                                 acc_post=post, acc_finetuned=ft_acc,
                                 acc_scratch=None, **eff))
                ft_txt = f"{ft_acc:.4f}" if ft_acc is not None else "n/a"
                print(f"seed {seed} {method:12s} p{pct:3d}: "
                      f"post={post:.4f}  finetuned={ft_txt}  "
                      f"params={eff['tensor_parameters']:,}")

    out = os.path.join(base, "outputs", "prune_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
