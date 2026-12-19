"""Shared precision and BatchNorm-folding rules for ECG TinyML PTQ/export.

The experimental contract is intentionally narrow:

* only ``Conv1d.weight`` and ``Linear.weight`` use low-bit grids;
* biases, LayerNorm parameters, positional embeddings, and other parameters
  remain FP32 in the fake-quantized model;
* inference-time ``BatchNorm1d`` layers are algebraically folded into the
  preceding ``Conv1d`` before weight calibration.

The C exporter imports these definitions so it cannot silently apply a
different tensor-selection policy from the evaluator.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


PRECISION_CONFIGS: Dict[str, Tuple[int, int]] = {
    "W8A8": (8, 8),
    "W4A8": (4, 8),
    "W4A4": (4, 4),
}

QUANTIZED_WEIGHT_MODULES = (nn.Conv1d, nn.Linear)


def fuse_conv_bn1d_eval(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Return an eval-mode Conv1d exactly equivalent to ``bn(conv(x))``."""
    if conv.training or bn.training:
        raise ValueError("Conv1d and BatchNorm1d must be in eval mode before folding")
    if bn.num_features != conv.out_channels:
        raise ValueError("BatchNorm1d features do not match Conv1d output channels")
    if bn.running_mean is None or bn.running_var is None:
        raise ValueError("BatchNorm1d must track running statistics for inference folding")

    fused = copy.deepcopy(conv)
    dtype = conv.weight.dtype
    device = conv.weight.device
    conv_bias = (
        conv.bias.detach()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=dtype, device=device)
    )
    gamma = (
        bn.weight.detach()
        if bn.affine
        else torch.ones(conv.out_channels, dtype=dtype, device=device)
    )
    beta = (
        bn.bias.detach()
        if bn.affine
        else torch.zeros(conv.out_channels, dtype=dtype, device=device)
    )
    inv_std = torch.rsqrt(bn.running_var.detach() + bn.eps)
    channel_scale = gamma * inv_std

    with torch.no_grad():
        fused.weight.copy_(conv.weight.detach() * channel_scale.reshape(-1, 1, 1))
        fused.bias = nn.Parameter(
            beta + (conv_bias - bn.running_mean.detach()) * channel_scale,
            requires_grad=conv.weight.requires_grad,
        )
    fused.eval()
    return fused


def fold_batchnorm1d(
    model: nn.Module,
    *,
    inplace: bool = False,
) -> Tuple[nn.Module, List[Dict[str, str]]]:
    """Fold adjacent Conv1d/BatchNorm1d children throughout an eval model.

    Adjacency is evaluated within each parent module. This covers the
    ``Sequential`` CNN stages and the named ``conv1/bn1`` and ``conv2/bn2``
    pairs in each TCN residual block. Folded BatchNorm modules are replaced by
    ``Identity`` so the original forward methods remain valid.
    """
    folded_model = model if inplace else copy.deepcopy(model)
    folded_model.eval()
    folded_pairs: List[Dict[str, str]] = []

    def recurse(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            recurse(child, child_prefix)

        children = list(parent.named_children())
        for (conv_name, conv), (bn_name, bn) in zip(children, children[1:]):
            if not isinstance(conv, nn.Conv1d) or not isinstance(bn, nn.BatchNorm1d):
                continue
            setattr(parent, conv_name, fuse_conv_bn1d_eval(conv, bn))
            setattr(parent, bn_name, nn.Identity())
            conv_path = f"{prefix}.{conv_name}" if prefix else conv_name
            bn_path = f"{prefix}.{bn_name}" if prefix else bn_name
            folded_pairs.append({"conv": conv_path, "batchnorm": bn_path})

    recurse(folded_model)
    return folded_model, folded_pairs


def quantized_weight_names(model: nn.Module) -> set[str]:
    """Return the exact parameter names allowed to use low-bit storage."""
    names = set()
    for module_name, module in model.named_modules():
        if isinstance(module, QUANTIZED_WEIGHT_MODULES):
            names.add(f"{module_name}.weight" if module_name else "weight")
    return names

