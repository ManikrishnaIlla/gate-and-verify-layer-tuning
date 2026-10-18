"""Model-side layer helpers (torch)."""

from __future__ import annotations

import re
from typing import FrozenSet, List, Optional

import torch

_LAYER_RE = re.compile(r"(?:encoder\.layer|transformer\.layer)\.(\d+)\.")


def layer_index(param_name: str) -> Optional[int]:
    m = _LAYER_RE.search(param_name)
    return int(m.group(1)) if m else None


def set_trainable(model: torch.nn.Module, layers: Optional[FrozenSet[int]]) -> None:
    """layers=None -> everything trainable. Otherwise only the listed transformer
    blocks plus all non-block parameters (embeddings, pooler, classifier) train,
    exactly as in the POC runs."""
    for name, p in model.named_parameters():
        idx = layer_index(name)
        p.requires_grad_(True if (layers is None or idx is None) else idx in layers)


def layer_grad_norms(model: torch.nn.Module, num_layers: int) -> Optional[List[float]]:
    """L2 norm of the gradient per transformer block; None if any is non-finite."""
    sq = [0.0] * num_layers
    for name, p in model.named_parameters():
        idx = layer_index(name)
        if idx is None or p.grad is None:
            continue
        sq[idx] += float(p.grad.detach().float().pow(2).sum())
    out = [s ** 0.5 for s in sq]
    if any(v != v or v in (float("inf"), float("-inf")) for v in out):
        return None
    return out


def count_trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
