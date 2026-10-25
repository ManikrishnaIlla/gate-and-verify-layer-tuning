"""
Configuration for Gate-and-Verify Layer Tuning.

Pure Python (no torch). One frozen dataclass holds every tunable of the
protocol, so a run is fully described by (GVConfig, seed) and can be logged,
compared and reproduced. Defaults are the v2 design values; they are tuned on
the POC / simulation runs and must be evaluated on fresh seeds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Tuple

# Decision points are step // decide_every, so their fraction of training falls
# just under the nominal value (e.g. 48/321 = 0.1495 for "15%"). Compare with
# this tolerance so "at 15%" means the decision point nearest 15%, not the next
# one. Decisions are 0.05 apart, so 0.005 can never pull in an earlier one.
FRAC_EPS = 0.005


def reached(frac: float, nominal: float) -> bool:
    """True once `frac` of training has reached `nominal`, within rounding."""
    return frac + FRAC_EPS >= nominal
@dataclass(frozen=True)
class GVConfig:
    # ---- model / selection --------------------------------------------------
    num_layers: int = 24            # transformer blocks that can be frozen / selected
    k: int = 8                      # trainable blocks after commit

    # ---- schedule -----------------------------------------------------------
    decisions_per_run: int = 20     # decision points, evenly spaced over training
    observe_every: int = 10         # optimizer steps between warm-up gradient-norm observations

    # ---- importance estimate (warm-up) ----------------------------------------
    ema_halflife_intervals: float = 1.5   # memory of the ranking, in decision intervals
    normalize_observations: bool = True   # rank on each layer's SHARE of the total norm

    # ---- gate ---------------------------------------------------------------
    gate_min_overlap: float = 0.875   # successive Top-k sets must share >= this fraction (7/8 at k=8)
    gate_stable_checks: int = 2       # ... for this many consecutive decision points
    gate_min_decisions: int = 2       # never open the gate before this decision point
    gate_deadline_frac: float = 0.30  # force the verify step by this fraction of training

    # ---- verify -------------------------------------------------------------
    probe_steps: int = 100            # optimizer steps per probe candidate
    probe_warm_start: bool = True     # probes start from a copy of the real Adam moments (False = cold AdamW)
    verify_tol_rel: float = 0.05      # commit only if probe loss <= (1 + tol) * full-FT probe loss
    tie_margin_rel: float = 0.01      # top_k vs middle_k closer than this (relative) is a tie
    tie_prefers: str = "top_k"        # who wins a tie: "top_k" (the ranking) or "middle_k" (the free rule)
    controls: Tuple[str, ...] = ()    # extra diagnostic candidates, e.g. ("bottom_k",); logged, never chosen

    # ---- audit (after commit) -----------------------------------------------
    audit_halflife_intervals: float = 1.0  # short memory: must notice a real shift quickly
    audit_min_obs: int = 2                 # audit observations needed before judging
    audit_min_overlap: float = 0.625       # committed set vs current Top-k (5/8 at k=8)
    audit_consecutive: int = 2             # violations in a row needed to trigger
    audit_reopen_cap: int = 1              # re-verifications allowed before falling back to full FT
    audit_reopen_cutoff_frac: float = 0.85  # after this fraction of training, drift is logged but never acted on

    # ---- misc ---------------------------------------------------------------
    seed: int = 0

    def __post_init__(self) -> None:
        def need(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"GVConfig: {msg}")

        need(self.num_layers >= 2, "num_layers must be >= 2")
        need(1 <= self.k < self.num_layers, "k must satisfy 1 <= k < num_layers")
        need(self.decisions_per_run >= 2, "decisions_per_run must be >= 2")
        need(self.observe_every >= 1, "observe_every must be >= 1")
        need(self.ema_halflife_intervals > 0, "ema_halflife_intervals must be > 0")
        need(0.0 < self.gate_min_overlap <= 1.0, "gate_min_overlap must be in (0, 1]")
        need(self.gate_stable_checks >= 1, "gate_stable_checks must be >= 1")
        need(self.gate_min_decisions >= 1, "gate_min_decisions must be >= 1")
        need(0.0 < self.gate_deadline_frac < 1.0, "gate_deadline_frac must be in (0, 1)")
        need(self.probe_steps >= 1, "probe_steps must be >= 1")
        need(self.verify_tol_rel >= 0.0, "verify_tol_rel must be >= 0")
        need(self.tie_margin_rel >= 0.0, "tie_margin_rel must be >= 0")
        need(self.tie_prefers in ("top_k", "middle_k"), "tie_prefers must be 'top_k' or 'middle_k'")
        need(all(c in ("bottom_k", "random_k") for c in self.controls), "controls may contain bottom_k / random_k only")
        need(self.audit_halflife_intervals > 0, "audit_halflife_intervals must be > 0")
        need(self.audit_min_obs >= 1, "audit_min_obs must be >= 1")
        need(0.0 < self.audit_min_overlap <= 1.0, "audit_min_overlap must be in (0, 1]")
        need(self.audit_consecutive >= 1, "audit_consecutive must be >= 1")
        need(self.audit_reopen_cap >= 0, "audit_reopen_cap must be >= 0")
        need(0.0 < self.audit_reopen_cutoff_frac <= 1.0, "audit_reopen_cutoff_frac must be in (0, 1]")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["controls"] = list(self.controls)
        return d

    def with_overrides(self, **kw: Any) -> "GVConfig":
        valid = {f.name for f in fields(self)}
        unknown = set(kw) - valid
        if unknown:
            raise ValueError(f"GVConfig: unknown field(s) {sorted(unknown)}")
        return replace(self, **kw)


@dataclass(frozen=True)
class Schedule:
    """Step arithmetic derived once the total number of optimizer steps is known."""

    total_steps: int
    decide_every: int
    observe_every: int

    @staticmethod
    def build(total_steps: int, cfg: GVConfig) -> "Schedule":
        if total_steps < cfg.decisions_per_run:
            raise ValueError(
                f"total_steps={total_steps} is smaller than decisions_per_run={cfg.decisions_per_run}"
            )
        decide_every = max(1, total_steps // cfg.decisions_per_run)
        observe_every = max(1, min(cfg.observe_every, decide_every))
        return Schedule(total_steps, decide_every, observe_every)

    @property
    def obs_per_interval(self) -> float:
        return self.decide_every / self.observe_every
