import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gate_verify.core import (ActionKind, DriftAuditor, EventLog, GateVerifyController, GVConfig,
                              ImportanceTracker, Schedule, StabilityGate, State, Verifier, build_selector)


def norms_peak(layers, n=24, hi=2.0, lo=1.0):
    return [hi if i in layers else lo for i in range(n)]


class FakeServices:
    def __init__(self, seq):
        self.seq = list(seq)
        self.calls = 0

    def shadow_layer_norms(self):
        v = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        return v

    def layer_weight_deltas(self):
        return [0.0] * 24


# ---------------------------------------------------------------- config
def test_config_validation():
    with pytest.raises(ValueError):
        GVConfig(k=24)
    with pytest.raises(ValueError):
        GVConfig(tie_prefers="x")
    with pytest.raises(ValueError):
        GVConfig().with_overrides(nope=1)
    assert GVConfig().with_overrides(k=4).k == 4


def test_schedule():
    s = Schedule.build(1000, GVConfig())
    assert s.decide_every == 50 and s.observe_every == 10
    with pytest.raises(ValueError):
        Schedule.build(5, GVConfig())


# --------------------------------------------------------------- tracker
def test_tracker_ranking_and_rejection():
    t = ImportanceTracker(4, 2.0)
    assert t.update([1, 4, 3, 2])
    assert t.ranking() == [1, 2, 3, 0]
    assert not t.update([1, float("nan"), 1, 1])
    assert not t.update(None)
    assert not t.update([1, 2])
    assert not t.update([0, 0, 0, 0])
    assert t.n_obs == 1 and t.n_rejected == 4


def test_tracker_short_memory_follows_shift():
    t = ImportanceTracker(4, 1.0)
    for _ in range(10):
        t.update([10, 1, 1, 1])
    assert t.topk(1) == frozenset({0})
    for _ in range(6):
        t.update([1, 1, 1, 10])
    assert t.topk(1) == frozenset({3})


def test_tracker_normalisation_removes_global_decay():
    t = ImportanceTracker(3, 3.0, normalize=True)
    for s in (10, 5, 2.5, 1.2):
        t.update([3 * s, 2 * s, 1 * s])
    assert t.ranking() == [0, 1, 2]


# ------------------------------------------------------------- selectors
def test_selectors():
    rank = list(range(23, -1, -1))
    assert build_selector("top_k").select(rank, 8, 24) == frozenset(range(16, 24))
    assert build_selector("bottom_k").select(rank, 8, 24) == frozenset(range(0, 8))
    assert build_selector("middle_k").select(rank, 8, 24) == frozenset(range(8, 16))
    r1 = build_selector("random_k", 1).select(rank, 8, 24)
    assert len(r1) == 8 and r1 == build_selector("random_k", 1).select(rank, 8, 24)
    with pytest.raises(ValueError):
        build_selector("zzz")


# ------------------------------------------------------------------ gate
def test_gate_stable_and_deadline():
    g = StabilityGate(0.875, 2, 2, 0.3)
    a = frozenset(range(8))
    assert not g.observe(a, 0.05).open
    assert not g.observe(a, 0.10).open        # streak 1
    r = g.observe(a, 0.15)
    assert r.open and not r.forced            # streak 2
    g = StabilityGate(0.875, 2, 2, 0.3)
    g.observe(frozenset(range(8)), 0.05)
    g.observe(frozenset(range(8, 16)), 0.10)
    r = g.observe(frozenset(range(16, 24)), 0.30)
    assert r.open and r.forced


# -------------------------------------------------------------- verifier
def _plan(cfg):
    return Verifier(cfg).make_plan({"top_k": frozenset(range(8)), "middle_k": frozenset(range(8, 16))}, 0)


def test_verifier_commit_tie_and_fallback():
    cfg = GVConfig()
    v = Verifier(cfg)
    p = _plan(cfg)
    d = v.decide(p, {"full_ft": 0.50, "top_k": 0.51, "middle_k": 0.60})
    assert d.commit and d.chosen == "top_k"
    d = v.decide(p, {"full_ft": 0.50, "top_k": 0.5100, "middle_k": 0.5102})   # tie -> top_k
    assert d.chosen == "top_k"
    d = Verifier(cfg.with_overrides(tie_prefers="middle_k")).decide(p, {"full_ft": 0.5, "top_k": 0.5100, "middle_k": 0.5102})
    assert d.chosen == "middle_k"
    d = v.decide(p, {"full_ft": 0.50, "top_k": 0.60, "middle_k": 0.70})
    assert not d.commit and d.layers is None
    assert not v.decide(p, {"full_ft": float("nan"), "top_k": 0.5, "middle_k": 0.5}).commit
    assert v.decide(p, {"full_ft": 0.5, "top_k": float("inf"), "middle_k": 0.51}).chosen == "middle_k"
    assert not v.decide(p, {"top_k": 0.5}).commit


# --------------------------------------------------------------- auditor
def test_auditor_needs_consecutive_violations():
    cfg = GVConfig(audit_halflife_intervals=0.5)
    a = DriftAuditor(cfg)
    a.arm(frozenset(range(8)))
    good, bad = norms_peak(range(8)), norms_peak(range(16, 24))
    assert not a.observe(good).triggered
    assert not a.observe(good).triggered
    r = a.observe(bad)
    assert not r.triggered or r.violations >= 1
    a2 = DriftAuditor(cfg)
    a2.arm(frozenset(range(8)))
    for _ in range(3):
        a2.observe(good)
    seen = [a2.observe(bad).triggered for _ in range(5)]
    assert any(seen)


# ------------------------------------------------------------ controller
def run_controller(cfg, total, warm_norms, probe_losses, audit_norms=None):
    sched = Schedule.build(total, cfg)
    c = GateVerifyController(cfg, sched, EventLog())
    svc = FakeServices(audit_norms or [warm_norms])
    acts = []
    for step in range(1, total + 1):
        if c.state == State.WARMUP and step % sched.observe_every == 0:
            c.on_observation(step, warm_norms)
        if step % sched.decide_every == 0:
            a = c.on_decision(step, svc)
            if a.kind == ActionKind.RUN_PROBES:
                a = c.on_probe_result(step, probe_losses(a.plan))
            if a.kind != ActionKind.CONTINUE:
                acts.append((step, a))
    return c, acts


def test_controller_commit_path():
    cfg = GVConfig()
    c, acts = run_controller(cfg, 1000, norms_peak(range(16, 24)),
                             lambda p: {"full_ft": 0.5, "top_k": 0.5, "middle_k": 0.6})
    assert c.state == State.COMMITTED and c.committed == frozenset(range(16, 24))
    assert acts[0][1].kind == ActionKind.SET_TRAINABLE
    assert c.commit_step is not None and c.commit_step <= 0.3 * 1000 + c.schedule.decide_every


def test_controller_fallback_when_verify_fails():
    c, acts = run_controller(GVConfig(), 1000, norms_peak(range(16, 24)),
                             lambda p: {"full_ft": 0.5, "top_k": 0.9, "middle_k": 0.9})
    assert c.state == State.FALLBACK and acts[-1][1].layers is None


def test_controller_drift_reopen_then_fallback():
    cfg = GVConfig(audit_reopen_cap=1)
    good, bad = norms_peak(range(16, 24)), norms_peak(range(0, 8))
    seq = [good] * 3 + [bad] * 40
    c, acts = run_controller(cfg, 2000, good, lambda p: {"full_ft": 0.5, "top_k": 0.5, "middle_k": 0.6}, seq)
    kinds = [e["kind"] for e in c.log.as_dicts()]
    assert "verify_start" in kinds and c.reopens == 1
    assert kinds.count("commit") == 2          # initial + after reopen
    assert c.state in (State.COMMITTED, State.FALLBACK)


def test_controller_no_valid_observations_uses_middle_only():
    cfg = GVConfig()
    sched = Schedule.build(1000, cfg)
    c = GateVerifyController(cfg, sched)
    svc = FakeServices([None])
    plans = []
    for step in range(sched.decide_every, 1001, sched.decide_every):
        c.on_observation(step, None)
        a = c.on_decision(step, svc)
        if a.kind == ActionKind.RUN_PROBES:
            plans.append(a.plan)
            break
    assert plans and set(plans[0].candidates) == {"middle_k"}


def test_probe_result_outside_verify_raises():
    c = GateVerifyController(GVConfig(), Schedule.build(1000, GVConfig()))
    with pytest.raises(RuntimeError):
        c.on_probe_result(10, {})


def test_event_log_json(tmp_path):
    log = EventLog()
    log.add(1, 0.1, "warmup", "gate", topk=frozenset({1, 2}))
    log.dump_jsonl(tmp_path / "e.jsonl")
    assert "gate" in (tmp_path / "e.jsonl").read_text()


def test_late_drift_is_ignored_not_acted_on():
    cfg = GVConfig()   # cutoff 0.85
    good, bad = norms_peak(range(16, 24)), norms_peak(range(0, 8))
    seq = [good] * 12 + [bad] * 10      # the shift starts at ~80% of training
    c, _ = run_controller(cfg, 2000, good, lambda p: {"full_ft": 0.5, "top_k": 0.5, "middle_k": 0.6}, seq)
    ev = c.log.as_dicts()
    late = [e for e in ev if e["kind"] == "late_drift_ignored"]
    assert late and all(e["frac"] >= 0.85 for e in late)
    assert [e["kind"] for e in ev].count("verify_start") == 1      # no reopen
    assert c.state == State.COMMITTED and c.reopens == 0


def test_early_drift_still_reopens():
    good, bad = norms_peak(range(16, 24)), norms_peak(range(0, 8))
    c, _ = run_controller(GVConfig(), 2000, good, lambda p: {"full_ft": 0.5, "top_k": 0.5, "middle_k": 0.6}, [good] * 3 + [bad] * 40)
    assert c.reopens == 1
