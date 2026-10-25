"""
DriftAuditor: after commit, checks that the committed set is still where the
gradient signal is.

Frozen layers get no gradient during normal training, so the audit uses a
"shadow pass" supplied by the trainer (forward/backward with every layer
differentiable, no weight update) at each decision point. Observations feed a
SHORT-memory tracker so a real shift shows up within a few decision points.
A trigger needs `consecutive` violations in a row, so one noisy batch cannot
fire it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Sequence

from .config import GVConfig
from .gate import set_overlap
from .tracker import ImportanceTracker


@dataclass(frozen=True)
class AuditReading:
    overlap: Optional[float]   # None until enough observations
    violations: int
    triggered: bool
    topk: Optional[FrozenSet[int]]


class DriftAuditor:
    def __init__(self, cfg: GVConfig) -> None:
        self.cfg = cfg
        self.tracker = ImportanceTracker(cfg.num_layers, cfg.audit_halflife_intervals, cfg.normalize_observations)
        self._committed: FrozenSet[int] = frozenset()
        self._violations = 0

    def arm(self, committed: FrozenSet[int], reference: Optional[FrozenSet[int]] = None) -> None:
        # What the audit watches is whether the RANKING has moved, so compare the current Top-k with the
        # Top-k at commit time (`reference`). When the chosen set is not the Top-k (e.g. middle-k won the
        # verify), comparing against the chosen set would raise a false alarm. Default: the committed set.
        self._reference = frozenset(committed if reference is None else reference)
        self._violations = 0
        self.tracker.reset()

    def observe(self, norms: Optional[Sequence[float]]) -> AuditReading:
        self.tracker.update(norms)
        if self.tracker.n_obs < self.cfg.audit_min_obs:
            return AuditReading(None, 0, False, None)
        topk = self.tracker.topk(self.cfg.k)
        ov = set_overlap(self._reference, topk)
        if ov < self.cfg.audit_min_overlap:
            self._violations += 1
        else:
            self._violations = 0
        return AuditReading(ov, self._violations, self._violations >= self.cfg.audit_consecutive, topk)
