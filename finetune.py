"""Fine-tuning / scratch training entry point (step 06/07).

Two modes:

  fine-tune  : resume from a pruned model's weights (inherited), 20 epochs,
               lr 0.01 + cosine. Unstructured keeps a fixed mask re-applied
               after every optimizer step (zeros cannot regrow).
  scratch    : same compact architecture, random He init, 100 epochs, lr 0.1
               + cosine (full training recipe).

Both write per-epoch history and best/last checkpoints (resumable).
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from config import Config
from data import build_dataloaders
from model import AlexNetCIFAR
from train import get_device, set_threads, train_model
from utils import load_checkpoint_state, seed_everything
from prune import prune_unstructured, prune_structured, build_compact, apply_masks




def main():
    parser = argparse.ArgumentParser(description="Fine-tune or scratch training")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--method", type=str, required=True,
                        choices=["unstructured", "structured"])
    parser.add_argument("--ratio", type=float, required=True)
    parser.add_argument("--mode", type=str, required=True,
                        choices=["finetune", "scratch"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None,
                        help="override base learning rate")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override epoch count")
    parser.add_argument("--tag", type=str, default=None,
                        help="override output tag (for diagnostic reruns)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-ckpt", type=str, default="",
                        help="dense checkpoint to prune from (finetune/scratch)")
    args = parser.parse_args()

    # The original grid was 0.2/0.4/0.6/0.8. RQ2 needs structured runs at
    # 0.10 and 0.55 so that each unstructured model has a nominal-computation
    # partner within a few percent (see slurm/followup.slurm idx 64-69).
    if not (0.05 <= args.ratio < 1.0):
        raise SystemExit("ratio must be in [0.05, 1.0)")

    base = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base, "outputs")
    ckpt_dir = os.path.join(base, "checkpoints")
    indices_path = os.path.join(base, "outputs", "indices.npz")
    meta_path = os.path.join(base, "outputs", "meta.json")

    cfg = Config()
    cfg.data.root = args.data_dir or base
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        cfg.data.mean = tuple(meta["mean"])
        cfg.data.std = tuple(meta["std"])

    seed_everything(args.seed)
    set_threads(args.threads)
    device = get_device()

    pct = int(round(args.ratio * 100))
    tag = args.tag or f"{args.method}_p{pct}_{args.mode}"

    base_ckpt = args.base_ckpt or os.path.join(
        ckpt_dir, f"best_baseline_seed{args.seed}.pt")
    if not os.path.exists(base_ckpt):
        raise SystemExit(f"base checkpoint not found: {base_ckpt}")

    dense = AlexNetCIFAR(tuple(cfg.model.conv_channels), cfg.data.num_classes)
    dense.load_state_dict(load_checkpoint_state(base_ckpt, device))

    if args.method == "structured":
        # derive compact architecture from the dense weights, then either keep
        # inherited slices (finetune) or re-init *every* parameter from scratch
        _, keep = prune_structured(dense, args.ratio)
        model = build_compact(dense, keep)
        if args.mode == "scratch":
            # build a fresh model with the same widths: conv gets He init and
            # the Linear keeps PyTorch's default init. Re-writing init_weights()
            # alone is NOT enough (it only touches Conv2d, which would leave the
            # inherited, already-trained classifier in place).
            num_classes = int(model.classifier[-1].out_features)
            model = type(model)(tuple(model.conv_channels), num_classes)
            model.init_weights()
        mask_fn = None
    else:  # unstructured
        model, masks = prune_unstructured(dense, args.ratio)
        # The mask must live on the same device as the weights: training moves
        # the model to GPU, and mul_() rejects a CPU mask against CUDA weights.
        model = model.to(device)
        masks = {k: v.to(device) for k, v in masks.items()}
        mask_fn = lambda m: apply_masks(m, masks)  # noqa: E731
        # scratch is not defined for unstructured (shapes unchanged -> dense)
        if args.mode == "scratch":
            raise SystemExit("scratch mode is only for structured pruning")

    epochs = cfg.train.finetune_epochs if args.mode == "finetune" else cfg.train.scratch_epochs
    if args.epochs is not None:
        epochs = args.epochs
    if args.mode == "finetune":
        cfg.train.base_lr = cfg.train.finetune_lr
    if args.lr is not None:
        cfg.train.base_lr = args.lr

    print(f"mode={args.mode} method={args.method} ratio={args.ratio} "
          f"seed={args.seed} device={device} epochs={epochs} lr={cfg.train.base_lr} "
          f"threads={args.threads or 'default'}", flush=True)

    loaders = build_dataloaders(
        cfg.data.root, indices_path, cfg.data.mean, cfg.data.std,
        cfg.train.batch_size, num_workers=cfg.data.num_workers, seed=args.seed)

    train_model(model, *loaders[:2], cfg, device, args.seed,
                out_dir=out_dir, ckpt_dir=ckpt_dir, tag=tag,
                epochs=epochs, resume=args.resume, mask_fn=mask_fn)


if __name__ == "__main__":
    main()
