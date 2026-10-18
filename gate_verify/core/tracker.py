"""
ImportanceTracker: a short-memory estimate of per-layer importance.

Each observation is a vector of per-layer gradient L2 norms. Observations are
(optionally) turned into shares of their total, so the slow global decay of
gradient magnitude during training does not bias the ranking, and then folded
into a bias-corrected exponential moving average.

Why not a cumulative mean: a cumulative mean has unbounded memory, so it is
stable by construction (consecutive values share almost all their data) and
reacts to a real change in importance only many checkpoints later. A short
half-life keeps the estimate quiet enough to rank on yet quick enough to audit.
"""

from __future__ import annotations

import heapq
import math
from typing import FrozenSet, List, Optional, Sequence, Tuple


class ImportanceTracker:
    def __init__(self, num_layers: int, halflife_obs: float, normalize: bool = True) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if halflife_obs <= 0:
            raise ValueError("halflife_obs must be > 0")
        self.num_layers = num_layers
        self.normalize = normalize
        self._alpha = 1.0 - 0.5 ** (1.0 / halflife_obs)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._num: List[float] = [0.0] * self.num_layers
        self._den: float = 0.0
        self.n_obs: int = 0
        self.n_rejected: int = 0

    # ----------------------------------------------------------------- update
    def update(self, norms: Optional[Sequence[float]]) -> bool:
        """Fold one observation in. Returns False (and counts a rejection) when
        the observation is missing, has the wrong length, or is not finite and
        non-negative (e.g. an fp16 overflow step)."""
        if norms is None or len(norms) != self.num_layers:
            self.n_rejected += 1
            return False
        vals = [float(x) for x in norms]
        if any((not math.isfinite(v)) or v < 0.0 for v in vals):
            self.n_rejected += 1
            return False
        if self.normalize:
            total = sum(vals)
            if total <= 0.0:
                self.n_rejected += 1
                return False
            vals = [v / total for v in vals]
        a = self._alpha
        self._num = [(1.0 - a) * n + a * v for n, v in zip(self._num, vals)]
        self._den = (1.0 - a) * self._den + a
        self.n_obs += 1
        return True

    # ------------------------------------------------------------------ query
    def scores(self) -> Tuple[float, ...]:
        if self._den <= 0.0:
            return tuple([0.0] * self.num_layers)
        return tuple(n / self._den for n in self._num)

    def ranking(self) -> List[int]:
        """Layer indices, most important first; ties broken by lower index."""
        s = self.scores()
        return sorted(range(self.num_layers), key=lambda i: (-s[i], i))

    def topk(self, k: int) -> FrozenSet[int]:
        if not 1 <= k <= self.num_layers:
            raise ValueError("k out of range")
        s = self.scores()
        return frozenset(heapq.nsmallest(k, range(self.num_layers), key=lambda i: (-s[i], i)))
