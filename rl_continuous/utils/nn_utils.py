from __future__ import annotations

import torch
from torch import nn


def orthogonal_init(module: nn.Module, gain: float = 1.0) -> None:
    """Apply orthogonal init to linear layers."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)


def grad_global_norm(parameters) -> float:
    total_norm_sq = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        total_norm_sq += p.grad.detach().data.norm(2).item() ** 2
    return total_norm_sq ** 0.5


def clip_grad(parameters, max_norm: float) -> float:
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm).item()
