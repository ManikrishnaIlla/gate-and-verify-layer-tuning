"""
StabilityGate: decides when the ranking is quiet enough to spend a verify step.

The gate looks at SET overlap between successive Top-k sets (not rank
correlation of the whole list: only membership of the selected set matters for
the decision). It opens after `stable_checks` consecutive decision points with
overlap >= `min_overlap`, or when the deadline is reached, whichever is first.
The deadline guarantees the protocol always reaches a decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Optional
from .config import reached


def set_overlap(a: FrozenSet[int], b: FrozenSet[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(max(len(a), len(b)))


@dataclass(frozen=True)
class GateReading:
    overlap: Optional[float]   # None at the first reading (no previous set)
    streak: int
    open: bool
    forced: bool               # opened by the deadline, not by stability


class StabilityGate:
    def __init__(self, min_overlap: float, stable_checks: int, min_decisions: int, deadline_frac: float) -> None:
        self.min_overlap = min_overlap
        self.stable_checks = stable_checks
        self.min_decisions = min_decisions
        self.deadline_frac = deadline_frac
        self.reset()

    def reset(self) -> None:
        self._prev: Optional[FrozenSet[int]] = None
        self._streak = 0
        self._n = 0

    def observe(self, topk: FrozenSet[int], frac: float) -> GateReading:
        self._n += 1
        overlap = None if self._prev is None else set_overlap(self._prev, topk)
        if overlap is not None and overlap >= self.min_overlap:
            self._streak += 1
        else:
            self._streak = 0
        self._prev = topk
        stable = self._n >= self.min_decisions and self._streak >= self.stable_checks
        forced = (not stable) and reached(frac, self.deadline_frac)
        return GateReading(overlap, self._streak, stable or forced, forced)
