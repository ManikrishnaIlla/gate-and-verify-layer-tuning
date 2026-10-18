"""
Messages exchanged between a policy (decision logic) and the trainer (which
owns the model). Keeping them as plain immutable data is what lets the same
decision code run in unit tests, in the offline simulation and in real
training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Mapping, Optional, Protocol, Sequence


class ActionKind(str, Enum):
    CONTINUE = "continue"            # keep training as is
    SET_TRAINABLE = "set_trainable"  # change which layers train (layers=None -> all)
    RUN_PROBES = "run_probes"        # trainer must run the probe plan and report back


@dataclass(frozen=True)
class ProbePlan:
    """Short paired runs from the current weights: every candidate sees the
    same batches and the same dropout seed, so differences are due to the
    candidate layer set only."""

    candidates: Mapping[str, FrozenSet[int]]
    reference: str = "full_ft"       # always probed with ALL layers trainable
    steps: int = 100
    seed: int = 0
    probe_index: int = 0


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    layers: Optional[FrozenSet[int]] = None   # for SET_TRAINABLE; None = every layer trainable
    plan: Optional[ProbePlan] = None          # for RUN_PROBES
    note: str = ""

    @staticmethod
    def cont(note: str = "") -> "Action":
        return Action(ActionKind.CONTINUE, note=note)

    @staticmethod
    def set_trainable(layers: Optional[FrozenSet[int]], note: str = "") -> "Action":
        return Action(ActionKind.SET_TRAINABLE, layers=None if layers is None else frozenset(layers), note=note)

    @staticmethod
    def run_probes(plan: ProbePlan, note: str = "") -> "Action":
        return Action(ActionKind.RUN_PROBES, plan=plan, note=note)


class Services(Protocol):
    """What a policy may ask the trainer for at a decision point. Each call
    may cost compute, so a policy calls them only when it needs them."""

    def shadow_layer_norms(self) -> Optional[Sequence[float]]:
        """Per-layer gradient L2 norms from a forward/backward pass over fresh
        batch(es) with ALL layers differentiable and no weight update. Works
        for layers that are currently frozen. None if the pass was non-finite."""
        ...
