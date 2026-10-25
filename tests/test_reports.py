"""Tests for the tables, figures, data checks and upload card. Pure python + matplotlib; no torch."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gate_verify.experiments.data_checks import class_balance, duplicate_report, truncation_stats  # noqa: E402
from gate_verify.experiments.report_tables import load_results, table_cost, table_layers, table_main  # noqa: E402


def _write(root, dataset, method, seed, metric, **extra):
    d = Path(root) / "bert-large" / dataset / method / f"seed{seed}"
    d.mkdir(parents=True)
    res = {"dataset": dataset, "method": method, "seed": seed, "final_metric": metric, "final_f1": metric + 0.05,
           "total_steps": 100, "wall_seconds": 100.0, "train_seconds_ex_logging": 90.0, "peak_mem_mb": 9000.0,
           "static_mem_mb": 1300.0, "peak_mem_by_phase_mb": {"train_full": 9000.0, "train_partial": 5000.0},
           "curve": [{"step": 10 * i, "frac": 0.1 * i, "train_loss": 1.0 / i, "dev_loss": 1.1 / i, "dev_metric": 0.5,
                      "mode": "full"} for i in range(1, 11)],
           "grad_norm_trace": [1.0 / (1 + i) for i in range(100)], "history": [{"step": 20, "set_trainable": [1, 2]}],
           "events": [], "energy": {"available": True, "gpu_energy_j": 50000.0, "other_processes_max": 0}}
    res.update(extra)
    (d / "result.json").write_text(json.dumps(res))


@pytest.fixture()
def results_dir(tmp_path):
    for s, (f, g) in zip((1, 2, 3), ((0.80, 0.79), (0.82, 0.82), (0.84, 0.85))):
        _write(tmp_path, "mrpc", "full_ft", s, f)
        _write(tmp_path, "mrpc", "gate_verify", s, g, events=[
            {"kind": "gate", "frac": 0.15, "open": True, "forced": False},
            {"kind": "verify_start"}, {"kind": "commit", "chosen": "top_k", "layers": [8, 9, 10, 11, 12, 13, 14, 20]}])
    return tmp_path


def test_table_main_sample_std_and_paired_ci(results_dir):
    header, rows = table_main(load_results(results_dir))
    full = next(r for r in rows if r[0] == "full_ft")
    gv = next(r for r in rows if r[0] == "gate_verify")
    assert "0.8200±0.0200 (n=3)" in full[1]                  # sample std of .80/.82/.84 is 0.02 (population: 0.0163)
    assert gv[2].startswith("+0.0000 [-0.0248, +0.0248]")    # diffs -.01, 0, +.01: mean 0, t(2)=4.303, sd .01
    assert header[-1] == "mrpc F1" and full[-1] == "0.8700"


def test_table_cost_and_layers(results_dir):
    res = load_results(results_dir)
    _, cost = table_cost(res)
    row = next(r for r in cost if r[1] == "gate_verify")
    assert row[3] == "9000" and row[4] == "5000" and row[8] == "50.0" and row[9] == "3/3"
    _, layers = table_layers(res)
    assert len(layers) == 3 and all(r[1] == "gate_verify" for r in layers)      # full_ft has no picked layers
    r = layers[0]
    assert r[4] == "9 10 11 12 13 14 15 21" and r[5] == "7/8" and r[6] == "0.15" and r[7] == "no" and r[8] == "1"


def test_figure_scripts_run(results_dir, tmp_path):
    for script, extra in (("plot_training_curves.py", ["--seed", "1"]), ("plot_cost.py", ["--x", "energy"])):
        out = tmp_path / script.replace(".py", "")
        p = subprocess.run([sys.executable, str(ROOT / "figures" / script), str(results_dir), "--out", str(out), *extra],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert Path(f"{out}.pdf").stat().st_size > 1000 and Path(f"{out}.png").stat().st_size > 1000


def test_duplicate_report():
    train = ["The cat sat.", "the  cat sat", "A dog barked!", "Something else"]
    val = ["A DOG BARKED", "Unseen sentence"]
    r = duplicate_report(train, val, [1, 0, 1, 1])
    assert r["train_internal_duplicates"] == 1 and r["val_in_train"] == 1
    assert r["val_in_train_frac"] == 0.5 and r["train_label_conflict_groups"] == 1
    assert class_balance([1, 1, 1, 0])["majority_frac"] == 0.75
    t = truncation_stats([10, 128, 129, 300], 128)
    assert t["n_truncated"] == 2 and t["max_length_seen"] == 300


def test_model_card_renders():
    spec = importlib.util.spec_from_file_location("upload_to_hf", ROOT / "scripts" / "upload_to_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = {"base_model": "bert-large-uncased", "dataset": "mrpc", "method": "gate_verify", "seed": 1001,
            "metric_name": "accuracy", "final_metric": 0.8431, "final_f1": 0.8901, "fell_back_to_full_finetuning": False,
            "trained_layers_1_based": [9, 10, 11, 12, 13, 14, 15, 16], "code": {"commit": "abc1234"}}
    card = mod.render_card(meta, mod.TEMPLATE.read_text(encoding="utf-8"))
    assert "0.8431" in card and "9 10 11 12 13 14 15 16 (of 24)" in card and "abc1234" in card and "$" not in card
    assert mod.check_folder(Path("/nonexistent")) != []
