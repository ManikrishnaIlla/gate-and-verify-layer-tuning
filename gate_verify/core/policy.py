"""Policy interface: what the trainer needs from any layer-selection method,
Gate-and-Verify or a baseline. One trainer then runs every method identically."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import FrozenSet, Mapping, Optional, Sequence

from .actions import Action, Services
from .events import EventLog


class Policy(ABC):
    log: EventLog

    @property
    @abstractmethod
    def wants_observations(self) -> bool:
        """True while the trainer should feed per-layer gradient norms."""

    def initial_layers(self) -> Optional[FrozenSet[int]]:
        """Layers trainable from step 0; None = all."""
        return None

    @abstractmethod
    def on_observation(self, step: int, norms: Optional[Sequence[float]]) -> None: ...

    @abstractmethod
    def on_decision(self, step: int, services: Services) -> Action: ...

    def on_probe_result(self, step: int, losses: Mapping[str, float]) -> Action:
        raise RuntimeError("this policy never requests probes")
