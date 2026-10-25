"""Baselines as Policies, so the same trainer, schedule and data run them."""

from __future__ import annotations

from typing import FrozenSet, Optional, Sequence

from ..core.actions import Action, Services
from ..core.config import GVConfig, Schedule, reached
from ..core.events import EventLog
from ..core.policy import Policy
from ..core.selectors import build_selector
from ..core.tracker import ImportanceTracker


class FullFT(Policy):
    name = "full_ft"

    def __init__(self) -> None:
        self.log = EventLog()

    wants_observations = False

    def on_observation(self, step, norms): pass

    def on_decision(self, step, services: Services) -> Action:
        return Action.cont()


class FixedLayers(Policy):
    """Train a fixed layer set from step 0 (middle_k, random_k, bottom_k, or any explicit set)."""

    wants_observations = False

    def __init__(self, selector: str, cfg: GVConfig) -> None:
        self.name = f"fixed_{selector}"
        self._layers = build_selector(selector, cfg.seed).select(list(range(cfg.num_layers - 1, -1, -1)), cfg.k, cfg.num_layers)
        self.log = EventLog()
        self.log.add(0, 0.0, "fixed", "fixed_layers", layers=sorted(self._layers))

    def initial_layers(self) -> Optional[FrozenSet[int]]:
        return self._layers

    def on_observation(self, step, norms): pass

    def on_decision(self, step, services: Services) -> Action:
        return Action.cont()


# Selectors that need the importance ranking (so the warm-up observations). The others are positional.
RANKED_SELECTORS = ("top_k", "bottom_k")
FIXED_TIME_SELECTORS = ("top_k", "bottom_k", "middle_k", "last_k", "first_k", "random_k")


class FixedTimeTopK(Policy):
    """Importance-ranked Top-k committed at a fixed fraction of training, with no
    gate and no verify. The control that shows what the gate and verify add."""

    def __init__(self, cfg: GVConfig, schedule: Schedule, commit_frac: float = 0.25, selector: str = "top_k") -> None:
        self.name = f"fixed_time_{selector}_{round(commit_frac * 100)}"
        self.selector = selector
        self.cfg, self.schedule, self.commit_frac = cfg, schedule, commit_frac
        self.tracker = ImportanceTracker(cfg.num_layers, cfg.ema_halflife_intervals * schedule.obs_per_interval,
                                         cfg.normalize_observations)
        self.log = EventLog()
        self._done = False

    @property
    def wants_observations(self) -> bool:
        return not self._done and self.selector in RANKED_SELECTORS

    def on_observation(self, step: int, norms: Optional[Sequence[float]]) -> None:
        if not self._done:
            self.tracker.update(norms)

    def on_decision(self, step: int, services: Services) -> Action:
        frac = step / float(self.schedule.total_steps)
        if self._done or not reached(frac, self.commit_frac):
            return Action.cont()
        self._done = True
        if self.selector in RANKED_SELECTORS and self.tracker.n_obs == 0:
            self.log.add(step, frac, "fixed_time", "fallback", reason="no valid observations")
            return Action.set_trainable(None, note="no observations")
        layers = build_selector(self.selector, self.cfg.seed).select(self.tracker.ranking(), self.cfg.k, self.cfg.num_layers)
        self.log.add(step, frac, "fixed_time", "commit", chosen=self.selector, layers=sorted(layers))
        return Action.set_trainable(layers, note=f"fixed-time {self.selector}")


def build_policy(method: str, cfg: GVConfig, schedule: Schedule) -> Policy:
    from ..core.controller import GateVerifyController

    if method == "gate_verify":
        return GateVerifyController(cfg, schedule)
    if method == "full_ft":
        return FullFT()
    if method in ("middle_k", "random_k", "bottom_k", "top_k_oracle"):
        raise ValueError(f"'{method}' needs an explicit builder; use fixed_middle_k / fixed_random_k / fixed_bottom_k")
    if method.startswith("fixed_") and method[6:] in ("middle_k", "random_k", "bottom_k", "last_k", "first_k"):
        return FixedLayers(method[6:], cfg)
    for sel in FIXED_TIME_SELECTORS:
        if method.startswith(f"fixed_time_{sel}"):
            frac = int(method.rsplit("_", 1)[1]) / 100.0 if method[-2:].isdigit() else 0.25
            return FixedTimeTopK(cfg, schedule, frac, sel)
    raise ValueError(f"unknown method '{method}'")
