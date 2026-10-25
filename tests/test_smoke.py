"""End-to-end tiny run on CPU: every new result field is present and JSON-safe, and a saved model reloads to the
same predictions. Needs torch and transformers (skipped otherwise)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertForSequenceClassification

from gate_verify.baselines.policies import build_policy
from gate_verify.core import GVConfig, Schedule
from gate_verify.experiments.provenance import collect
from gate_verify.experiments.run import committed_layers, save_model
from gate_verify.training.trainer import TrainConfig, Trainer


class Toy(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randint(5, 50, (n, 8), generator=g)
        self.y = (self.x[:, 0] % 2).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.x[i], "attention_mask": torch.ones(8, dtype=torch.long), "labels": self.y[i]}


def _run():
    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig(vocab_size=64, hidden_size=32, num_hidden_layers=4,
                                                     num_attention_heads=2, intermediate_size=64, num_labels=2))
    cfg = GVConfig(num_layers=4, k=2, decisions_per_run=20, observe_every=2, probe_steps=3, verify_tol_rel=10.0)
    tc = TrainConfig(epochs=2, accum_steps=2, use_amp=False, lr=1e-3)
    dl = lambda ds, sh: DataLoader(ds, batch_size=8, shuffle=sh)
    train = Toy(640, 1)
    sched = Schedule.build((len(dl(train, True)) // 2) * 2, cfg)
    t = Trainer(model, build_policy("gate_verify", cfg, sched), cfg, tc, dl(train, True), dl(Toy(160, 2), True),
                dl(Toy(64, 3), False), dl(Toy(64, 4), False), torch.device("cpu"))
    res = t.fit()
    res.update(dataset="toy", method="gate_verify", seed=0, model="tiny", config=cfg.to_dict(),
               train_config=asdict(tc), provenance=collect({"args": {}}))
    return model, res


def test_smoke_end_to_end_fields():
    _, res = _run()
    for key in ("provenance", "train_config", "curve", "grad_norm_trace", "peak_mem_by_phase_mb", "static_mem_mb",
                "final_f1", "final_accuracy", "logging_seconds", "train_seconds_ex_logging", "history", "events"):
        assert key in res, key
    json.dumps(res, default=str)
    assert any(e["kind"] == "commit" for e in res["events"])
    assert committed_layers(res["events"]) is not None


def test_save_model_roundtrip(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    class _Tok:
        def save_pretrained(self, path):
            (Path(path) / "tokenizer_config.json").write_text("{}")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: _Tok()))
    model, res = _run()
    info = save_model(model, "dummy-base", tmp_path / "model", res)
    d = Path(info["path"])
    meta = json.loads((d / "metadata.json").read_text())
    assert meta["method"] == "gate_verify" and meta["trained_layers_1_based"] == [i + 1 for i in committed_layers(res["events"])]
    assert meta["fell_back_to_full_finetuning"] == any(e["kind"] == "fallback" for e in res["events"])
    reloaded = BertForSequenceClassification.from_pretrained(d)
    model.eval()
    reloaded.eval()
    x = Toy(8, 9).x
    with torch.no_grad():
        assert torch.allclose(model(input_ids=x).logits, reloaded(input_ids=x).logits, atol=1e-6)
