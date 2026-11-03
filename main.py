"""Step 01: establish configuration and data (DSAA 2012 DL project).

Produces, in ``--out-dir`` (default ``outputs/``):
  - env.json        hardware & software versions
  - config.json     fixed experiment configuration snapshot
  - indices.npz     stratified train/val/test split (seed 42)
  - meta.json       split sizes + train-split normalization
  - structure.json  model layer structure table

Usage:
  python main.py --data-dir <cifar10_root> [--download] [--out-dir outputs]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from config import Config
from data import compute_mean_std, load_cifar10, stratified_split
from model import AlexNetCIFAR, structure_table
from utils import dump_json, get_system_info, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 01: config + data + model setup")
    parser.add_argument("--data-dir", type=str, default="",
                        help="CIFAR-10 root directory (parent of cifar-10-batches-py)")
    parser.add_argument("--download", action="store_true",
                        help="let torchvision download CIFAR-10 into --data-dir")
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cfg = Config()
    cfg.data.root = args.data_dir
    seed_everything(cfg.data.split_seed)

    # 1) hardware & software log
    dump_json(get_system_info(), os.path.join(args.out_dir, "env.json"))
    print(f"[1/5] hardware/software logged -> {args.out_dir}/env.json")

    # 2) config snapshot
    dump_json(cfg.to_dict(), os.path.join(args.out_dir, "config.json"))
    print(f"[2/5] config snapshot -> {args.out_dir}/config.json")

    # 3) data split + normalization (only if CIFAR-10 is available)
    data_ready = False
    if args.data_dir and os.path.isdir(args.data_dir):
        try:
            train_raw = load_cifar10(args.data_dir, train=True, download=args.download)
            test_raw = load_cifar10(args.data_dir, train=False, download=args.download)
            data_ready = True
        except Exception as exc:  # noqa: BLE001
            print(f"[3/5] CIFAR-10 not found under '{args.data_dir}': {exc}")
            print("      Data steps skipped. Re-run once the dataset is ready.")

    if data_ready:
        train_per_class = cfg.data.train_size // cfg.data.num_classes
        val_per_class = cfg.data.val_size // cfg.data.num_classes
        train_idx, val_idx = stratified_split(
            train_raw.targets, train_per_class, val_per_class, cfg.data.split_seed)
        test_idx = np.arange(cfg.data.test_size)

        np.savez_compressed(
            os.path.join(args.out_dir, "indices.npz"),
            train=train_idx, val=val_idx, test=test_idx,
        )

        mean, std = compute_mean_std(train_raw, train_idx)
        cfg.data.mean = tuple(round(float(v), 6) for v in mean)
        cfg.data.std = tuple(round(float(v), 6) for v in std)

        meta = {
            "split_seed": cfg.data.split_seed,
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "test_size": int(len(test_idx)),
            "mean": cfg.data.mean,
            "std": cfg.data.std,
        }
        dump_json(meta, os.path.join(args.out_dir, "meta.json"))
        dump_json(cfg.to_dict(), os.path.join(args.out_dir, "config.json"))
        print(f"[3/5] split -> train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}")
        print(f"      normalization (train split) mean={cfg.data.mean} std={cfg.data.std}")
    else:
        print("[3/5] no dataset; skipped split/normalization")

    # 4) model + structure table + forward sanity check
    model = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    model.init_weights()
    rows = structure_table(model, (3, cfg.data.image_size, cfg.data.image_size))
    total_params = sum(r["params"] for r in rows)
    dump_json({"layers": rows, "total_params": total_params},
              os.path.join(args.out_dir, "structure.json"))

    print("[4/5] model structure:")
    print(_format_table(rows, total_params))

    with torch.no_grad():
        model.eval()
        logits = model(torch.zeros(1, 3, cfg.data.image_size, cfg.data.image_size))
    assert logits.shape == (1, cfg.data.num_classes), f"unexpected logits shape {logits.shape}"
    print(f"      forward sanity check OK: input (1,3,32,32) -> logits {tuple(logits.shape)}")

    # 5) done
    print(f"[5/5] step 01 complete. Outputs written to {args.out_dir}")


def _format_table(rows, total_params) -> str:
    lines = [f"{'stage':<36} {'output shape':<16} {'params':>10}"]
    lines.append("-" * 64)
    for r in rows:
        lines.append(f"{r['stage']:<36} {str(r['shape']):<16} {r['params']:>10}")
    lines.append("-" * 64)
    lines.append(f"{'total':<36} {'':<16} {total_params:>10}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
