"""
GateVerifyController: the state machine of Gate-and-Verify Layer Tuning.

    WARMUP --gate opens--> VERIFYING --commit--> COMMITTED --drift--> VERIFYING (reopen, capped)
                               |                      |                       |
                               +--no candidate OK-----+--drift, cap spent-----+--> FALLBACK (full FT, terminal)

The controller never touches a model. The trainer feeds it observations and
decision points and carries out the Action it returns; that makes the whole
protocol testable with scripted numbers.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, Mapping, Optional, Sequence

from .actions import Action, ProbePlan, Services
from .auditor import DriftAuditor
from .config import GVConfig, Schedule, reached
from .events import EventLog
from .policy import Policy
from .gate import StabilityGate
from .selectors import build_selector
from .tracker import ImportanceTracker
from .verifier import Verifier, VerifyDecision


class State(str, Enum):
    WARMUP = "warmup"
    VERIFYING = "verifying"
    COMMITTED = "committed"
    FALLBACK = "fallback"


class GateVerifyController(Policy):
    def __init__(self, cfg: GVConfig, schedule: Schedule, log: Optional[EventLog] = None) -> None:
        self.cfg = cfg
        self.schedule = schedule
        self.log = log if log is not None else EventLog()
        self.state = State.WARMUP
        self.tracker = ImportanceTracker(
            cfg.num_layers, cfg.ema_halflife_intervals * schedule.obs_per_interval, cfg.normalize_observations
        )
        self.gate = StabilityGate(cfg.gate_min_overlap, cfg.gate_stable_checks, cfg.gate_min_decisions, cfg.gate_deadline_frac)
        self.verifier = Verifier(cfg)
        self.auditor = DriftAuditor(cfg)
        self.committed: Optional[FrozenSet[int]] = None
        self.commit_step: Optional[int] = None
        self.reopens = 0
        self._probe_index = 0
        self._pending_plan: Optional[ProbePlan] = None
        self._ref_topk: Optional[FrozenSet[int]] = None # Top-k when verify opened; the audit's reference
        
    # ------------------------------------------------------------- properties
    @property
    def wants_observations(self) -> bool:
        return self.state == State.WARMUP

    @property
    def active_layers(self) -> Optional[FrozenSet[int]]:
        """Layers training right now; None = all."""
        return self.committed if self.state == State.COMMITTED else None

    def _frac(self, step: int) -> float:
        return step / float(self.schedule.total_steps)

    # ------------------------------------------------------------ observation
    def on_observation(self, step: int, norms: Optional[Sequence[float]]) -> None:
        """Called every `observe_every` optimizer steps while warming up
        (the trainer has all layers trainable then)."""
        if self.state != State.WARMUP:
            return
        ok = self.tracker.update(norms)
        if not ok:
            self.log.add(step, self._frac(step), self.state.value, "obs_rejected")

    # --------------------------------------------------------------- decision
    def on_decision(self, step: int, services: Services) -> Action:
        frac = self._frac(step)
        if self.state == State.WARMUP:
            return self._decide_warmup(step, frac)
        if self.state == State.COMMITTED:
            return self._decide_audit(step, frac, services)
        return Action.cont()

    def _decide_warmup(self, step: int, frac: float) -> Action:
        if self.tracker.n_obs == 0:
            # No valid gradient observation yet: the "Top-k" would just be layers
            # 0..k-1 by tie-break. Do not feed that to the gate. The deadline still
            # applies, so the run always reaches a decision.
            forced = reached(frac, self.cfg.gate_deadline_frac)
            self.log.add(step, frac, self.state.value, "gate", topk=[], overlap=None, streak=0,
                         open=forced, forced=forced, n_obs=0)
            if not forced:
                return Action.cont()
            return self._open_verify(step, frac, self.tracker, reason="forced")
        topk = self.tracker.topk(self.cfg.k)
        r = self.gate.observe(topk, frac)
        self.log.add(step, frac, self.state.value, "gate", topk=sorted(topk), overlap=r.overlap,
                     streak=r.streak, open=r.open, forced=r.forced, n_obs=self.tracker.n_obs)
        if not r.open:
            return Action.cont()
        return self._open_verify(step, frac, self.tracker, reason="forced" if r.forced else "stable")

    def _open_verify(self, step: int, frac: float, tracker: ImportanceTracker, reason: str) -> Action:
        k, n = self.cfg.k, self.cfg.num_layers
        ranking = tracker.ranking()
        cands: Dict[str, FrozenSet[int]] = {}
        if tracker.n_obs > 0:
            cands["top_k"] = build_selector("top_k").select(ranking, k, n)
        cands["middle_k"] = build_selector("middle_k").select(ranking, k, n)
        if tracker.n_obs > 0:
            for c in self.cfg.controls:
                cands[c] = build_selector(c, self.cfg.seed).select(ranking, k, n)
        self._ref_topk = cands.get("top_k")
        plan = self.verifier.make_plan(cands, self._probe_index)
        self._probe_index += 1
        self._pending_plan = plan
        self.state = State.VERIFYING
        self.log.add(step, frac, self.state.value, "verify_start", reason=reason, probe_index=plan.probe_index,
                     candidates={k_: sorted(v) for k_, v in cands.items()})
        return Action.run_probes(plan, note=reason)

    # ------------------------------------------------------------ probe result
    def on_probe_result(self, step: int, losses: Mapping[str, float]) -> Action:
        if self.state != State.VERIFYING or self._pending_plan is None:
            raise RuntimeError("on_probe_result called outside the VERIFYING state")
        plan, self._pending_plan = self._pending_plan, None
        d: VerifyDecision = self.verifier.decide(plan, losses)
        frac = self._frac(step)
        if d.commit:
            self.committed = d.layers
            self.commit_step = step
            self.state = State.COMMITTED
            self.auditor.arm(d.layers, self._ref_topk)
            self.log.add(step, frac, self.state.value, "commit", chosen=d.chosen, layers=sorted(d.layers),
                         reason=d.reason, losses=dict(d.losses))
            return Action.set_trainable(d.layers, note=f"commit {d.chosen}")
        self.committed = None
        self.state = State.FALLBACK
        self.log.add(step, frac, self.state.value, "fallback", reason=d.reason, losses=dict(d.losses))
        return Action.set_trainable(None, note="fallback: " + d.reason)

    # ------------------------------------------------------------------ audit
    def _decide_audit(self, step: int, frac: float, services: Services) -> Action:
        norms = services.shadow_layer_norms()
        r = self.auditor.observe(norms)
        self.log.add(step, frac, self.state.value, "audit", overlap=r.overlap, violations=r.violations,
                     triggered=r.triggered, topk=None if r.topk is None else sorted(r.topk))
        if not r.triggered:
            return Action.cont()
        if frac >= self.cfg.audit_reopen_cutoff_frac:
            self.log.add(step, frac, self.state.value, "late_drift_ignored", overlap=r.overlap)
            return Action.cont(note="late drift ignored")
        if self.reopens < self.cfg.audit_reopen_cap:
            self.reopens += 1
            self.committed = None  # probes run with every layer open; selection is redone
            return self._open_verify(step, frac, self.auditor.tracker, reason="drift")
        self.committed = None
        self.state = State.FALLBACK
        self.log.add(step, frac, self.state.value, "fallback", reason="drift after reopen cap")
        return Action.set_trainable(None, note="fallback: drift, reopen cap spent")
