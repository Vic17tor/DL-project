"""Step 02: single-seed baseline pilot (train the dense AlexNet-CIFAR)."""
from __future__ import annotations

import argparse
import json
import os

from config import Config
from data import build_dataloaders
from model import AlexNetCIFAR
from train import get_device, set_threads, train_model
from utils import seed_everything


def main():
    parser = argparse.ArgumentParser(description="Step 02: dense baseline training (pilot)")
    parser.add_argument("--data-dir", type=str, default="",
                        help="CIFAR-10 root (parent of cifar-10-batches-py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None,
                        help="override epochs (default: config baseline_epochs)")
    parser.add_argument("--threads", type=int, default=0,
                        help="fix CPU thread count (0 = leave PyTorch default)")
    parser.add_argument("--resume", action="store_true",
                        help="continue from last_*.pt if present")
    parser.add_argument("--tag", type=str, default="baseline")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base, "outputs")
    ckpt_dir = os.path.join(base, "checkpoints")
    indices_path = os.path.join(base, "outputs", "indices.npz")
    meta_path = os.path.join(base, "outputs", "meta.json")

    cfg = Config()
    cfg.data.root = args.data_dir or base

    # reuse the train-split normalization computed in step 01
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        cfg.data.mean = tuple(meta["mean"])
        cfg.data.std = tuple(meta["std"])

    seed_everything(args.seed)
    set_threads(args.threads)

    train_loader, val_loader, _ = build_dataloaders(
        cfg.data.root, indices_path, cfg.data.mean, cfg.data.std,
        cfg.train.batch_size, num_workers=cfg.data.num_workers, seed=args.seed)

    model = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    model.init_weights()

    device = get_device()
    epochs = args.epochs or cfg.train.baseline_epochs
    print(f"device={device} seed={args.seed} epochs={epochs} "
          f"batch={cfg.train.batch_size} lr={cfg.train.base_lr} "
          f"threads={args.threads or 'default'}", flush=True)

    train_model(model, train_loader, val_loader, cfg, device, args.seed,
                out_dir=out_dir, ckpt_dir=ckpt_dir, tag=args.tag,
                epochs=epochs, resume=args.resume)


if __name__ == "__main__":
    main()
