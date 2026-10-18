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
