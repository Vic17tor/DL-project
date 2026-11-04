"""Unit tests for pruning correctness (run locally with a tiny random model).

Verifies the properties the outline's step 03 cares about:
  - unstructured: shapes unchanged, per-layer sparsity correct, mask fixed
    (zeros don't regrow after a fake optimizer step)
  - structured: channel counts follow round_half_up((1-p)C) with min 1,
    compact model output == masked reference output (same function), and the
    classifier input channels match the last conv's kept channels
  - metrics: dense MACs count zeroed weights (unchanged), nominal MACs drop
    for unstructured; tensor parameters shrink only for structured
"""
from __future__ import annotations

import sys
import os

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import AlexNetCIFAR
from prune import (round_half_up, keep_count, unstructured_masks, apply_masks,
                   prune_unstructured, structured_keep_indices, build_compact,
                   masked_reference, prune_structured)
from metrics import compute_macs, tensor_parameters, nonzero_weights

torch.manual_seed(0)


def small_model():
    return AlexNetCIFAR((3, 8, 16, 24, 32, 40), 10)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")


def test_rounding():
    check(round_half_up(0.5) == 1, "round_half_up(0.5)==1")
    check(round_half_up(1.5) == 2, "round_half_up(1.5)==2")
    check(keep_count(10, 0.2) == 8, "keep_count(10,0.2)==8")
    check(keep_count(5, 0.8) == 1, "keep_count(5,0.8)==1 (min 1)")
    check(keep_count(1, 0.8) == 1, "keep_count(1,0.8)==1 (min 1)")

def test_unstructured():
    m = small_model(); m.init_weights()
    ratio = 0.4
    pruned, masks = prune_unstructured(m, ratio)
    # shapes unchanged
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d):
            check(tuple(mod.weight.shape) == tuple(getattr(pruned, n).weight.shape),
                  f"{n} shape unchanged")
    # per-layer sparsity == round_half_up((1-p)N)/N (nominal ratio, not exact)
    from metrics import sparsity_by_layer
    sp = sparsity_by_layer(pruned)
    for name, s in sp.items():
        total = getattr(pruned, name).weight.numel()
        expected = (total - keep_count(total, ratio)) / total
        check(abs(s - expected) < 1e-6,
              f"{name} sparsity {s:.4f} == expected {expected:.4f}")

def test_unstructured_mask_fixed():
    m = small_model(); m.init_weights()
    ratio = 0.4
    pruned, masks = prune_unstructured(m, ratio)
    # a zero weight stays zero after an optimizer-like update that would grow it
    total = pruned.conv1.weight.numel()
    expected_zeros = total - keep_count(total, ratio)
    with torch.no_grad():
        pruned.conv1.weight.add_(0.5)
    apply_masks(pruned, masks)
    nz = (pruned.conv1.weight == 0).sum().item()
    check(nz == expected_zeros, f"mask re-applied: zeros kept ({nz} == {expected_zeros})")

def test_structured_shapes_and_equivalence():
    m = small_model(); m.init_weights()
    m.eval()
    ratio = 0.4
    keep = structured_keep_indices(m, ratio)
    compact = build_compact(m, keep)
    ref = masked_reference(m, keep)

    # channel counts follow rounding
    for name, mod in [(n, mm) for n, mm in m.named_modules() if isinstance(mm, nn.Conv2d)]:
        c_out = mod.weight.shape[0]
        expected = keep_count(c_out, ratio)
        got = int(getattr(compact, name).weight.shape[0])
        check(got == expected, f"{name}: kept {got} == {expected} (C={c_out})")

    # classifier input channels == last conv kept channels
    last = [n for n, _ in m.named_modules() if isinstance(_, nn.Conv2d)][-1]
    check(int(compact.classifier[-1].in_features) == int(len(keep[last])),
          "classifier in_features == last conv kept channels")

    # compact output == masked reference output (same function)
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        a = compact(x)
        b = ref(x)
    check(torch.allclose(a, b, atol=1e-5), "compact output == masked reference output")

def test_metrics():
    m = small_model(); m.init_weights()
    dense = compute_macs(m, nominal=False)
    # unstructured pruning: dense MACs unchanged, nominal MACs drop
    pruned, _ = prune_unstructured(m, 0.6)
    dense2 = compute_macs(pruned, nominal=False)
    nom2 = compute_macs(pruned, nominal=True)
    check(dense == dense2, "unstructured: dense MACs unchanged")
    check(nom2 < dense2, "unstructured: nominal MACs lower than dense")
    # structured: tensor parameters shrink
    keep = structured_keep_indices(m, 0.6)
    compact = build_compact(m, keep)
    check(tensor_parameters(compact) < tensor_parameters(m),
          "structured: tensor parameters shrink")


if __name__ == "__main__":
    print("test_rounding")
    test_rounding()
    print("test_unstructured")
    test_unstructured()
    print("test_unstructured_mask_fixed")
    test_unstructured_mask_fixed()
    print("test_structured_shapes_and_equivalence")
    test_structured_shapes_and_equivalence()
    print("test_metrics")
    test_metrics()
    print("\nALL PRUNING TESTS PASSED")
