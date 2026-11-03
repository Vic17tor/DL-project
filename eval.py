"""Evaluation flow (step 01): accuracy/loss on a loader, in eval mode."""
from __future__ import annotations

import torch


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    """Run one evaluation pass. Returns {"accuracy": float, "loss": float}."""
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        if loss_fn is not None:
            loss_sum += loss_fn(logits, y).item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return {
        "accuracy": correct / total if total else 0.0,
        "loss": loss_sum / total if total else 0.0,
    }


@torch.no_grad()
def predict_logits(model, loader, device):
    """Collect all logits and labels from a loader (for later matched-pair analysis)."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits, dim=0), torch.cat(labels, dim=0)
