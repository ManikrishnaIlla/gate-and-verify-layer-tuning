"""
Candidate layer sets. Each strategy turns (ranking, k) into a frozenset of
layer indices; the verify step compares them on equal footing.

middle_k and random_k need no importance signal - they are the free baselines
the ranking has to justify itself against.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Dict, FrozenSet, Sequence, Type


class LayerSelector(ABC):
    name: str = "selector"

    @abstractmethod
    def select(self, ranking: Sequence[int], k: int, num_layers: int) -> FrozenSet[int]:
        ...


class TopK(LayerSelector):
    name = "top_k"

    def select(self, ranking, k, num_layers):
        return frozenset(ranking[:k])


class BottomK(LayerSelector):
    name = "bottom_k"

    def select(self, ranking, k, num_layers):
        return frozenset(ranking[-k:])


class MiddleK(LayerSelector):
    """k contiguous layers centred in the stack (same rule as the POC: layers 8-15 of 24 at k=8)."""

    name = "middle_k"

    def select(self, ranking, k, num_layers):
        start = (num_layers - k) // 2
        return frozenset(range(start, start + k))


class LastK(LayerSelector):
    """The k deepest layers (positional; ignores the ranking): layers 16-23 of 24 at k=8."""

    name = "last_k"

    def select(self, ranking, k, num_layers):
        return frozenset(range(num_layers - k, num_layers))


class FirstK(LayerSelector):
    """The k shallowest layers (positional; ignores the ranking): layers 0-7 of 24 at k=8."""

    name = "first_k"

    def select(self, ranking, k, num_layers):
        return frozenset(range(k))


class RandomK(LayerSelector):
    name = "random_k"

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed

    def select(self, ranking, k, num_layers):
        return frozenset(random.Random(self._seed).sample(range(num_layers), k))


_REGISTRY: Dict[str, Type[LayerSelector]] = {c.name: c for c in (TopK, BottomK, MiddleK, LastK, FirstK, RandomK)}


def build_selector(name: str, seed: int = 0) -> LayerSelector:
    if name not in _REGISTRY:
        raise ValueError(f"unknown selector '{name}'; choose from {sorted(_REGISTRY)}")
    return RandomK(seed) if name == "random_k" else _REGISTRY[name]()
