"""Training loop utilities (step 02: baseline training).

Supports per-epoch checkpointing and resuming so a run can survive a job
time-limit kill (useful on HPC where jobs are capped) without losing progress.
"""
from __future__ import annotations

import copy
import json
import os
import time

import torch
import torch.nn as nn

from eval import evaluate


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_threads(num_threads: int | None):
    """Fix the CPU thread count (needed for reproducible CPU latency work)."""
    if num_threads and num_threads > 0:
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # already initialised; harmless
            pass


def train_one_epoch(model, loader, optimizer, loss_fn, device, mask_fn=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        if mask_fn is not None:
            mask_fn(model)
        running_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, correct / total


def _last_ckpt_path(ckpt_dir, tag, seed):
    return os.path.join(ckpt_dir, f"last_{tag}_seed{seed}.pt")


def _best_ckpt_path(ckpt_dir, tag, seed):
    return os.path.join(ckpt_dir, f"best_{tag}_seed{seed}.pt")


def _history_path(out_dir, tag, seed):
    return os.path.join(out_dir, f"history_{tag}_seed{seed}.json")


def train_model(model, train_loader, val_loader, cfg, device, seed,
                out_dir=".", ckpt_dir=None, tag="baseline", epochs=None,
                resume=False, mask_fn=None):
    """Full training loop with cosine LR, best-val checkpoint and resumability.

    Writes after *every* epoch:
      - ``out_dir/history_{tag}_seed{seed}.json``   (overwritten, always current)
      - ``ckpt_dir/last_{tag}_seed{seed}.pt``       (model + optimizer + scheduler)
    and ``ckpt_dir/best_{tag}_seed{seed}.pt`` whenever validation improves.

    With ``resume=True`` training continues from ``last_*`` if it exists.
    """
    epochs = epochs or cfg.train.baseline_epochs
    ckpt_dir = ckpt_dir or out_dir

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    hist_path = _history_path(out_dir, tag, seed)
    last_path = _last_ckpt_path(ckpt_dir, tag, seed)
    best_path = _best_ckpt_path(ckpt_dir, tag, seed)

    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.train.base_lr,
        momentum=cfg.train.momentum,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"seed": seed, "epochs": epochs,
               "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = -1.0
    best_epoch = -1
    start_epoch = 1

    if resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        history = ckpt["history"]
        history["epochs"] = epochs
        best_val_acc = ckpt["best_val_acc"]
        best_epoch = ckpt["best_epoch"]
        start_epoch = ckpt["epoch"] + 1
        print(f"[{tag}] resumed from epoch {ckpt['epoch']} "
              f"(best val_acc {best_val_acc:.4f} @ {best_epoch})")
    elif resume:
        print(f"[{tag}] resume requested but no checkpoint at {last_path}; starting fresh")

    if start_epoch > epochs:
        print(f"[{tag}] already completed {epochs} epochs; nothing to do")
        return history

    start = time.time()
    for epoch in range(start_epoch, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, loss_fn,
                                          device, mask_fn=mask_fn)
        val = evaluate(model, val_loader, device, loss_fn)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["accuracy"])
        history["lr"].append(lr)

        # best-val checkpoint (tie -> keep the earlier epoch, per the outline)
        if val["accuracy"] > best_val_acc:
            best_val_acc = val["accuracy"]
            best_epoch = epoch
            torch.save({"state_dict": copy.deepcopy(model.state_dict()),
                        "epoch": best_epoch, "val_acc": best_val_acc, "seed": seed},
                       best_path)

        # full resumable state after every epoch
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "seed": seed,
            "tag": tag,
        }, last_path)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"[{tag}] epoch {epoch}/{epochs} | train_loss {tr_loss:.4f} "
                  f"train_acc {tr_acc:.4f} | val_loss {val['loss']:.4f} "
                  f"val_acc {val['accuracy']:.4f} | lr {lr:.5f}", flush=True)

    elapsed = time.time() - start
    history["best_epoch"] = best_epoch
    history["best_val_acc"] = best_val_acc
    history["wall_clock_seconds"] = history.get("wall_clock_seconds", 0.0) + elapsed
    history["device"] = str(device)

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"[{tag}] done | best val_acc {best_val_acc:.4f} @ epoch {best_epoch} | "
          f"wall-clock {history['wall_clock_seconds'] / 60:.1f} min")
    return history
