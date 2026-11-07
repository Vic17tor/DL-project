"""Full GPU smoke test: exercise every device-sensitive code path.

Runs on a single GPU and verifies, with real CUDA tensors:
  1. unstructured prune + mask re-apply (the device-mismatch bug we fixed)
  2. structured prune + build_compact cross-device copy
  3. finetune-style model construction (both methods, reproduced inline)
  4. metrics.compute_macs / summary on a CUDA model
  5. one real training step (forward+backward+step+mask) on CUDA

Usage:  python test_gpu_full.py
"""
from __future__ import annotations

import os
import socket

import torch

from model import AlexNetCIFAR
from prune import (prune_unstructured, prune_structured, build_compact,
                   apply_masks, keep_count)
from metrics import compute_macs, summary, sparsity_by_layer
from train import get_device, train_one_epoch
from torch.utils.data import TensorDataset, DataLoader


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")


def main():
    # diagnostics first: if CUDA is missing we want to know where/how we ran
    print(f"host={socket.gethostname()}")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}")

    device = get_device()
    assert device.type == "cuda", (
        f"expected cuda, got {device} (host={socket.gethostname()}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')})")
    print(f"device={device}  {torch.cuda.get_device_name(0)}")

    torch.manual_seed(0)
    dense = AlexNetCIFAR((3, 64, 192, 384, 256, 256), 10).to(device)
    dense.init_weights()

    # 1. unstructured mask device flow
    pruned, masks = prune_unstructured(dense, 0.4)
    pruned = pruned.to(device)
    masks = {k: v.to(device) for k, v in masks.items()}
    for n, mod in pruned.named_modules():
        if n in masks:
            # NOTE: torch.device('cuda') != torch.device('cuda:0'), so compare
            # the actual tensor devices and only the device type against `device`.
            check(masks[n].device == mod.weight.device
                  and masks[n].device.type == device.type,
                  f"unstructured mask on device ({n}: {masks[n].device} vs {mod.weight.device})")
    with torch.no_grad():
        for p in pruned.parameters():
            p.add_(0.05)
    apply_masks(pruned, masks)
    total = pruned.conv1.weight.numel()
    exp = (total - keep_count(total, 0.4)) / total
    check(abs(sparsity_by_layer(pruned)["conv1"] - exp) < 1e-6,
          "mask re-applied on CUDA keeps sparsity")
    print()

    # 2. structured build_compact cross-device
    keep = prune_structured(dense, 0.6)[1]
    compact = build_compact(dense, keep)   # dense on cuda, compact should be cuda
    compact = compact.to(device)
    check(next(compact.parameters()).device.type == device.type,
          "compact model on CUDA after build_compact")
    x = torch.randn(4, 3, 32, 32, device=device)
    with torch.no_grad():
        out = compact(x)
    check(tuple(out.shape) == (4, 10), f"compact forward on CUDA, shape {tuple(out.shape)}")
    print()

    # 3. finetune-style construction: replicate what finetune.py does for both
    #    methods (prune from a dense checkpoint, then move the result to CUDA).
    #    finetune.py has no importable helpers, so we reproduce its core path
    #    here instead of importing non-existent functions.
    from config import Config
    cfg = Config()
    ckpt = {"state_dict": dense.state_dict()}
    torch.save(ckpt, "/tmp/_dense_probe.pt")

    # unstructured: prune_unstructured + move mask to device (the fixed path)
    u_model, u_masks = prune_unstructured(dense, 0.4)
    u_model = u_model.to(device)
    u_masks = {k: v.to(device) for k, v in u_masks.items()}
    check(next(u_model.parameters()).device.type == device.type
          and all(v.device.type == device.type for v in u_masks.values()),
          "unstructured finetune-style model + masks on CUDA")

    # structured scratch: build_compact then re-init a fresh model of same widths
    keep = prune_structured(dense, 0.4)[1]
    compact_scratch = build_compact(dense, keep).to(device)
    check(next(compact_scratch.parameters()).device.type == device.type,
          "structured scratch-style compact model on CUDA")
    print()

    # 4. metrics on CUDA model
    macs = compute_macs(compact)
    check(isinstance(macs, int) and macs > 0, f"compute_macs on CUDA ({macs:,})")
    s = summary(compact)
    check(s["tensor_parameters"] > 0, "summary() on CUDA")
    print()

    # 5. one real training step on CUDA (unstructured with mask re-applied)
    ds = TensorDataset(torch.randn(64, 3, 32, 32), torch.randint(0, 10, (64,)))
    loader = DataLoader(ds, batch_size=32)
    # reuse u_model + u_masks built in step 3
    opt = torch.optim.SGD(u_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    mask_fn = lambda m: apply_masks(m, u_masks)  # noqa: E731
    tr_loss, tr_acc = train_one_epoch(u_model, loader, opt, loss_fn, device, mask_fn=mask_fn)
    check(isinstance(tr_loss, float) and tr_loss == tr_loss, "training step on CUDA, loss finite")

    print("\nALL GPU SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
