"""
Verifier: turns paired probe losses into a commit / fall-back decision.

Rule (pre-registered, not tuned on test data):
  1. Candidates considered for commit: top_k and middle_k (controls such as
     bottom_k are logged only).
  2. Take the candidate with the lowest probe loss. If top_k and middle_k are
     within `tie_margin_rel` of each other it is a tie, resolved by `tie_prefers`.
  3. Commit it only if its loss is within `tol_rel` of the full-FT reference
     probe (loss <= (1 + tol_rel) * reference). Otherwise fall back to full FT.
  A non-finite reference or a non-finite winner is never trusted -> full FT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Mapping, Optional

from .actions import ProbePlan
from .config import GVConfig


@dataclass(frozen=True)
class VerifyDecision:
    commit: bool
    chosen: Optional[str]                 # candidate name, None when falling back
    layers: Optional[FrozenSet[int]]      # None -> all layers (full FT)
    reason: str
    losses: Mapping[str, float] = field(default_factory=dict)


class Verifier:
    COMMITTABLE = ("top_k", "middle_k")

    def __init__(self, cfg: GVConfig) -> None:
        self.cfg = cfg

    def make_plan(self, candidates: Mapping[str, FrozenSet[int]], probe_index: int) -> ProbePlan:
        return ProbePlan(
            candidates=dict(candidates),
            reference="full_ft",
            steps=self.cfg.probe_steps,
            seed=self.cfg.seed * 1000 + probe_index,
            probe_index=probe_index,
        )

    def decide(self, plan: ProbePlan, losses: Mapping[str, float]) -> VerifyDecision:
        losses = {k: float(v) for k, v in losses.items()}
        ref = losses.get(plan.reference)
        if ref is None or not math.isfinite(ref):
            return VerifyDecision(False, None, None, "reference probe missing or non-finite", losses)

        eligible = {
            n: losses[n]
            for n in self.COMMITTABLE
            if n in plan.candidates and n in losses and math.isfinite(losses[n])
        }
        if not eligible:
            return VerifyDecision(False, None, None, "no finite committable candidate", losses)

        best = min(eligible, key=lambda n: (eligible[n], n))
        if "top_k" in eligible and "middle_k" in eligible:
            a, b = eligible["top_k"], eligible["middle_k"]
            if abs(a - b) <= self.cfg.tie_margin_rel * max(abs(a), abs(b), 1e-12):
                best = self.cfg.tie_prefers

        bound = (1.0 + self.cfg.verify_tol_rel) * ref
        if eligible[best] <= bound:
            return VerifyDecision(
                True, best, frozenset(plan.candidates[best]),
                f"{best} loss {eligible[best]:.4f} <= {bound:.4f} (full-FT {ref:.4f} + {self.cfg.verify_tol_rel:.0%})",
                losses,
            )
        return VerifyDecision(
            False, None, None,
            f"best {best} loss {eligible[best]:.4f} > {bound:.4f}; falling back to full FT",
            losses,
        )
