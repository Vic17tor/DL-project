"""Pruning implementations (step 03).

Two methods, both applied to the five conv layers only (never bias or the
classifier output), per the project outline:

  unstructured : per-layer |w| ranking; the smallest weights are removed and a
                 fixed mask keeps them at zero (they must not regrow during
                 fine-tuning). Tensor shapes are unchanged.
  structured   : per-layer L1-norm ranking of the *original baseline* filters;
                 the kept indices are used to rebuild a genuinely smaller
                 network (output channels and the matching input channels of
                 the next layer are sliced away, plus the classifier input).

Rounding: keep = round_half_up((1 - p) * C), at least 1, where C is the number
of weights (unstructured) or output channels (structured) of that layer.
Ties in the ranking are broken by original index (stable sort).
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from metrics import conv_modules


def round_half_up(x: float) -> int:
    """Round half away from zero, as specified by the outline."""
    return int(math.floor(x + 0.5))


def keep_count(total: int, ratio: float) -> int:
    """How many units (weights or channels) survive pruning at ``ratio``."""
    return max(1, min(total, round_half_up((1.0 - ratio) * total)))


# --------------------------------------------------------------------------
# unstructured
# --------------------------------------------------------------------------

def unstructured_masks(model, ratio: float) -> dict:
    """{layer name: binary mask} removing the smallest |w| per layer."""
    masks = {}
    for name, m in conv_modules(model):
        w = m.weight.detach()
        n = w.numel()
        keep = keep_count(n, ratio)
        flat = w.abs().flatten()
        order = torch.argsort(flat, stable=True)          # smallest first, ties by index
        drop = order[: n - keep]
        mask = torch.ones_like(flat)
        mask[drop] = 0.0
        masks[name] = mask.view_as(w)
    return masks


def apply_masks(model, masks: dict):
    """Zero the masked weights in place (call after every optimizer step).

    The mask is moved to the weight's device if it differs (masks are built from
    a CPU model but training may run on GPU); ``.to`` is a no-op when they match.
    """
    with torch.no_grad():
        for name, m in conv_modules(model):
            mask = masks.get(name)
            if mask is not None:
                m.weight.mul_(mask.to(m.weight.device))


def prune_unstructured(model, ratio: float):
    """Return (pruned copy, masks). Zeros are already applied to the copy."""
    pruned = copy.deepcopy(model)
    masks = unstructured_masks(pruned, ratio)
    apply_masks(pruned, masks)
    return pruned, masks


# --------------------------------------------------------------------------
# structured
# --------------------------------------------------------------------------

def structured_keep_indices(model, ratio: float) -> dict:
    """{layer name: sorted kept output-channel indices} by L1 norm."""
    keep = {}
    for name, m in conv_modules(model):
        w = m.weight.detach()
        c_out = w.shape[0]
        k = keep_count(c_out, ratio)
        l1 = w.abs().sum(dim=(1, 2, 3))
        order = torch.argsort(l1, descending=True, stable=True)
        keep[name] = torch.sort(order[:k]).values
    return keep


def build_compact(model, keep: dict):
    """Rebuild a smaller network using the kept channel indices."""
    names = [n for n, _ in conv_modules(model)]
    in_ch = getattr(model, names[0]).in_channels
    new_channels = [in_ch] + [int(len(keep[n])) for n in names]
    num_classes = int(model.classifier[-1].out_features)
    compact = type(model)(tuple(new_channels), num_classes)

    with torch.no_grad():
        prev = None
        for name in names:
            src = getattr(model, name)
            dst = getattr(compact, name)
            idx = keep[name]
            w = src.weight[idx]
            if prev is not None:
                w = w[:, prev]
            dst.weight.copy_(w)
            if dst.bias is not None:
                dst.bias.copy_(src.bias[idx])
            prev = idx

        # classifier input channels follow the last conv layer
        cls_src = model.classifier[-1]
        cls_dst = compact.classifier[-1]
        cls_dst.weight.copy_(cls_src.weight[:, keep[names[-1]]])
        if cls_dst.bias is not None:
            cls_dst.bias.copy_(cls_src.bias)

    return compact


def masked_reference(model, keep: dict):
    """Original-shape model with the non-kept output channels zeroed.

    Used to verify that the compact model computes the same function: every
    removed channel produces exactly zero, so the next layer's contribution is
    also zero.
    """
    ref = copy.deepcopy(model)
    with torch.no_grad():
        for name, m in conv_modules(ref):
            idx = keep[name]
            keep_mask = torch.zeros(m.weight.shape[0], dtype=m.weight.dtype,
                                    device=m.weight.device)
            keep_mask[idx] = 1.0
            m.weight.mul_(keep_mask.view(-1, 1, 1, 1))
            if m.bias is not None:
                m.bias.mul_(keep_mask)
    return ref


def prune_structured(model, ratio: float):
    """Return (compact model, keep indices)."""
    keep = structured_keep_indices(model, ratio)
    return build_compact(model, keep), keep
