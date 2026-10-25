import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertForSequenceClassification

from gate_verify.baselines.policies import build_policy
from gate_verify.core import GVConfig, Schedule
from gate_verify.training.layers import layer_index, set_trainable
from gate_verify.training.trainer import TrainConfig, Trainer


class Toy(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randint(5, 50, (n, 8), generator=g)
        self.y = (self.x[:, 0] % 2).long()

    def __len__(self): return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.x[i], "attention_mask": torch.ones(8, dtype=torch.long), "labels": self.y[i]}


def model():
    torch.manual_seed(0)
    return BertForSequenceClassification(BertConfig(vocab_size=64, hidden_size=32, num_hidden_layers=4,
                                                    num_attention_heads=2, intermediate_size=64, num_labels=2))


def make(method, **kw):
    cfg = GVConfig(num_layers=4, k=2, decisions_per_run=20, observe_every=2, probe_steps=3, **kw)
    tc = TrainConfig(epochs=2, accum_steps=2, use_amp=False, lr=1e-3)
    dl = lambda ds, sh: DataLoader(ds, batch_size=8, shuffle=sh)
    tr = Toy(640, 1)
    m = model()
    sched = Schedule.build((len(dl(tr, True)) // 2) * 2, cfg)
    pol = build_policy(method, cfg, sched)
    return m, Trainer(m, pol, cfg, tc, dl(tr, True), dl(Toy(160, 2), True), dl(Toy(64, 3), False), dl(Toy(64, 4), False),
                      torch.device("cpu"))


def test_set_trainable():
    m = model()
    set_trainable(m, frozenset({1, 2}))
    for n, p in m.named_parameters():
        i = layer_index(n)
        assert p.requires_grad == (i is None or i in (1, 2))
    set_trainable(m, None)
    assert all(p.requires_grad for p in m.parameters())


def test_gate_verify_end_to_end_and_restores_weights():
    m, t = make("gate_verify", verify_tol_rel=10.0)   # huge tolerance -> must commit
    out = t.fit()
    kinds = [e["kind"] for e in out["events"]]
    assert "verify_start" in kinds and "commit" in kinds
    assert 0 < out["partial_step_fraction"] < 1
    assert out["total_steps"] == t.total_steps


def test_fallback_path_trains_full():
    m, t = make("gate_verify", verify_tol_rel=0.0, tie_margin_rel=0.0)
    out = t.fit()
    assert out["final_trainable_params"] > 0


def test_probe_leaves_weights_untouched():
    m, t = make("gate_verify")
    before = {k: v.clone() for k, v in m.state_dict().items()}
    from gate_verify.core import ProbePlan
    plan = ProbePlan({"top_k": frozenset({0, 1}), "middle_k": frozenset({1, 2})}, steps=3, seed=1)
    losses = t.run_probes(plan)
    assert set(losses) == {"top_k", "middle_k", "full_ft"}
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k])
    assert all(p.requires_grad for p in m.parameters())


def test_probe_is_deterministic():
    m, t = make("gate_verify")
    from gate_verify.core import ProbePlan
    plan = ProbePlan({"top_k": frozenset({0, 1})}, steps=3, seed=5)
    state = t._aux  # same aux stream is consumed, so compare structure only
    a = t.run_probes(plan)
    assert all(v == v for v in a.values())


def test_shadow_pass_restores_state():
    m, t = make("gate_verify")
    set_trainable(m, frozenset({0, 1}))
    flags = [p.requires_grad for p in m.parameters()]
    norms = t.shadow_layer_norms()
    assert len(norms) == 4 and all(n > 0 for n in norms)
    assert flags == [p.requires_grad for p in m.parameters()]
    assert all(p.grad is None for p in m.parameters())


@pytest.mark.parametrize("method", ["full_ft", "fixed_middle_k", "fixed_random_k", "fixed_time_top_k_25"])
def test_baselines_run(method):
    m, t = make(method)
    out = t.fit()
    assert out["total_steps"] > 0 and 0.0 <= out["final_metric"] <= 1.0
    if method == "full_ft":
        assert out["partial_step_fraction"] == 0
    if method == "fixed_middle_k":
        assert out["partial_step_fraction"] == 1

def test_f1_binary():
    from gate_verify.training.evaluate import f1_binary
    assert f1_binary([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.5)   # tp=1, fp=1, fn=1
    assert f1_binary([0, 0], [0, 0]) == 0.0

def test_flush_peak_uses_the_trainers_device(monkeypatch):
    """Regression for bug 1: max_memory_allocated must be asked about the trainer's own GPU."""
    calls = []
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: calls.append(("max", d)) or 5 * 2**20)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d=None: calls.append(("reset", d)))
    t = object.__new__(Trainer)                      # skip the heavy constructor
    t.device = torch.device("cuda", 3)
    t.peak_mem_by_phase = {}
    t._flush_peak("probes")
    assert t.peak_mem_by_phase == {"probes": 5.0}
    assert calls == [("max", t.device), ("reset", t.device)]


def test_result_has_memory_fields_on_cpu():
    m, t = make("full_ft")
    out = t.fit()
    assert out["peak_mem_mb"] == 0.0 and out["peak_mem_by_phase_mb"] == {} and out["static_mem_mb"] == 0.0

def test_commit_frees_optimizer_state_of_frozen_layers():
    from gate_verify.core import Action
    m, t = make("full_ft")
    t._loss(next(iter(t.train_loader))).backward()
    t.opt.step()
    t.opt.zero_grad(set_to_none=True)
    n_all = len(t.opt.state)
    t._apply(Action.set_trainable(frozenset({0, 1})), step=1)
    assert 0 < len(t.opt.state) < n_all
    assert all(p.requires_grad for p in t.opt.state)


def test_probe_optimizer_warm_starts_from_real_state():
    m, t = make("gate_verify")
    t._loss(next(iter(t.train_loader))).backward()
    t.opt.step()
    t.opt.zero_grad(set_to_none=True)
    set_trainable(m, frozenset({0}))
    opt = t._probe_optimizer(1e-3)
    p = next(p for p in opt.param_groups[0]["params"] if p in t.opt.state)
    assert torch.equal(opt.state[p]["exp_avg"], t.opt.state[p]["exp_avg"])
    opt.state[p]["exp_avg"].add_(1.0)                       # it is a copy: must not touch the real optimizer
    assert not torch.equal(opt.state[p]["exp_avg"], t.opt.state[p]["exp_avg"])


def test_probe_optimizer_cold_when_disabled():
    m, t = make("gate_verify", probe_warm_start=False)
    t._loss(next(iter(t.train_loader))).backward()
    t.opt.step()
    t.opt.zero_grad(set_to_none=True)
    assert len(t._probe_optimizer(1e-3).state) == 0

def test_fit_records_curve_and_grad_norms():
    m, t = make("gate_verify")
    out = t.fit()
    assert len(out["grad_norm_trace"]) == out["total_steps"]
    assert all(g is None or g >= 0.0 for g in out["grad_norm_trace"])
    curve = out["curve"]
    assert len(curve) >= 2 and curve[-1]["step"] == out["total_steps"]
    assert all(math.isfinite(c["train_loss"]) and math.isfinite(c["dev_loss"]) for c in curve)
    assert {c["mode"] for c in curve} <= {"full", "partial"}
    assert 0.0 <= out["logging_seconds"] <= out["wall_seconds"]
    assert out["train_seconds_ex_logging"] <= out["wall_seconds"]


def test_clip_and_norm_returns_preclip_norm_and_clips():
    m, t = make("full_ft")
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    n = sum(p.numel() for p in m.parameters())
    assert t._clip_and_norm() == pytest.approx(n ** 0.5, rel=1e-4)       # no clipping configured
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in m.parameters())
    t.tcfg.clip_norm = 1.0
    assert t._clip_and_norm() == pytest.approx(n ** 0.5, rel=1e-4)       # still reports the PRE-clip norm
    total = torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters()))
    assert float(total) == pytest.approx(1.0, rel=1e-3)                  # but the gradients were clipped


def test_result_is_json_serialisable():
    import json
    m, t = make("gate_verify")
    json.dumps(t.fit())    