"""Efficiency metrics for the pruning experiments.

Definitions follow the project outline and must not be conflated:

  tensor parameters  every element of conv/linear weight+bias (shapes, not zeros)
  non-zero weights   actual non-zero entries in conv weights (not a file size)
  dense MACs         multiply-accumulates implied by the *dense tensor shapes*
  nominal MACs       estimated from non-zero connections only (not executed work)
  FLOPs              only reported if explicitly asked; 1 MAC = 2 FLOPs

All functions take a model with batch-1 input on CPU.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_modules(model):
    """[(name, module)] for every Conv2d, in definition order."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]


def linear_modules(model):
    """[(name, module)] for every Linear, in definition order."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def tensor_parameters(model, conv_only: bool = False):
    """Number of parameter elements (weights + bias) as stored."""
    mods = conv_modules(model) if conv_only else [
        (n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    return sum(m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
               for _, m in mods)


def nonzero_weights(model, conv_only: bool = True):
    """Number of non-zero entries in the weight tensors."""
    mods = conv_modules(model) if conv_only else [
        (n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    return sum(int((m.weight.detach() != 0).sum().item()) for _, m in mods)


def sparsity_by_layer(model):
    """{layer name: fraction of zero weights} for conv layers."""
    out = {}
    for name, m in conv_modules(model):
        w = m.weight.detach()
        out[name] = float((w == 0).sum().item()) / w.numel()
    return out


def keep_counts(model):
    """{layer name: (out_channels, non-zero output channels)} for conv layers."""
    out = {}
    for name, m in conv_modules(model):
        w = m.weight.detach()
        alive = (w.abs().sum(dim=(1, 2, 3)) != 0)
        out[name] = (int(w.shape[0]), int(alive.sum().item()))
    return out


def compute_macs(model, input_shape=(3, 32, 32), nominal: bool = False) -> int:
    """MACs for one sample.

    nominal=False -> dense MACs from actual tensor shapes (zeroed weights still
                     count: the dense backend still multiplies them).
    nominal=True  -> estimated from non-zero connections only, i.e. what an
                     ideal sparse kernel would do. NOT executed work.
    """
    was_training = model.training
    model.eval()
    total = 0
    handles = []

    def conv_hook(m, inp, out):
        nonlocal total
        kh, kw = m.kernel_size
        out_h, out_w = out.shape[-2], out.shape[-1]
        if nominal:
            nz = (m.weight.detach() != 0).sum(dim=(1, 2, 3)).to(torch.float64)
            total += int((nz * out_h * out_w).sum().item())
        else:
            total += m.in_channels * m.out_channels * kh * kw * out_h * out_w

    def linear_hook(m, inp, out):
        nonlocal total
        if nominal:
            total += int((m.weight.detach() != 0).sum().item())
        else:
            total += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    try:
        # run the dummy input on the model's own device (CPU or CUDA)
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")
        with torch.no_grad():
            model(torch.zeros(1, *input_shape, device=model_device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return total


def flops(macs: int) -> int:
    """1 MAC = 2 FLOPs (only use when the report states this convention)."""
    return 2 * macs


def summary(model, input_shape=(3, 32, 32)) -> dict:
    """All headline numbers for one model, in one dict."""
    dense = compute_macs(model, input_shape, nominal=False)
    nominal = compute_macs(model, input_shape, nominal=True)
    return {
        "tensor_parameters": tensor_parameters(model),
        "tensor_parameters_conv": tensor_parameters(model, conv_only=True),
        "nonzero_weights_conv": nonzero_weights(model, conv_only=True),
        "dense_macs": dense,
        "nominal_macs": nominal,
        "sparsity_by_layer": sparsity_by_layer(model),
        "keep_counts": keep_counts(model),
    }
