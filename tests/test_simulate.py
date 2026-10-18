import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gate_verify.experiments import simulate_v2 as sim


def make_data(root: Path, gv: Path, datasets=("mrpc", "cola"), seeds=(42, 123)):
    rng = np.random.default_rng(0)
    base = np.ones(24)
    base[9:17] = 2.0
    for ds in datasets:
        for s in seeds:
            d = root / "bert-large" / ds / "monitored" / f"seed{s}"
            d.mkdir(parents=True)
            with open(d / "importance_log.jsonl", "w") as f:
                for i in range(20):
                    v = base * np.exp(rng.normal(0, 0.25, 24)) * (1.5 - 0.02 * i)
                    f.write(json.dumps({"step": (i + 1) * 10, "pct_of_training": 5.0 * (i + 1),
                                        "importance": {str(l): float(v[l]) for l in range(24)}}) + "\n")
            g = gv / "bert-large" / ds / "gate_verify" / f"seed{s}"
            g.mkdir(parents=True)
            with open(g / "events.jsonl", "w") as f:
                f.write(json.dumps({"step": 30, "frac": 0.15, "kind": "commit", "chosen": "top_k",
                                    "losses": {"top_k": 0.50, "middle_k": 0.52, "full_ft": 0.51}}) + "\n")
            for m, sc in (("gate_verify", 0.85), ("full_ft", 0.86), ("fixed_middle_k", 0.84), ("fixed_time_top_k_25", 0.85)):
                p = gv / "bert-large" / ds / m / f"seed{s}"
                p.mkdir(parents=True, exist_ok=True)
                (p / "result.json").write_text(json.dumps({"final_metric": sc}))


def test_simulate_end_to_end(tmp_path, monkeypatch, capsys):
    res, gv = tmp_path / "results", tmp_path / "results_gv"
    make_data(res, gv)
    monkeypatch.setattr(sys, "argv", ["x", "--results-dir", str(res), "--gv-dir", str(gv),
                                      "--datasets", "mrpc", "cola", "--seeds", "42", "123", "--draws", "50"])
    sim.main()
    out = capsys.readouterr().out
    assert "A. GATE" in out and "B. DRIFT AUDIT" in out and "C. VERIFY" in out
    payload = json.loads((res / "bert-large" / "simulation" / "simulation_v2.json").read_text())
    assert payload["gate"]["baselines"]["gate_overlap"] is not None
    # a real shift of all 8 committed layers must be caught more often than a shift of 2
    a = payload["audit"]["1.0|0.625|2"]
    assert a["det8"] >= a["det2"]
    assert not (tmp_path / "results" / "bert-large" / "simulation" / "simulation_summary.json").exists()


def test_swap_drift_moves_importance():
    rng = np.random.default_rng(0)
    scores = np.tile(np.arange(1.0, 25.0), (20, 1))
    committed = frozenset(range(16, 24))
    out = sim.swap_drift(scores, committed, 10, 8, rng)
    assert np.allclose(out[:10], scores[:10])
    assert set(sim.topk_of(out[15], 8)) == set(range(0, 8))


def test_load_run_skips_bad_rows(tmp_path):
    d = tmp_path / "bert-large" / "mrpc" / "monitored" / "seed1"
    d.mkdir(parents=True)
    with open(d / "importance_log.jsonl", "w") as f:
        for i in range(8):
            imp = {str(l): 1.0 for l in range(4)}
            if i == 3:
                imp["2"] = float("nan")
            f.write(json.dumps({"step": i, "pct_of_training": 12.5 * (i + 1), "importance": imp}) + "\n")
    run = sim.load_run(tmp_path, "bert-large", "mrpc", 1)
    assert run["scores"].shape == (7, 4)
