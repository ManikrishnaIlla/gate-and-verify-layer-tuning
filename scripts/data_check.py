"""
Data-quality report for the three GLUE tasks (no GPU, no training). Needs internet the first time (datasets
downloads GLUE and the tokenizer; afterwards it uses the local cache).

    python scripts/data_check.py                      # prints the table, writes data_check.json
    python scripts/data_check.py --out my_check.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gate_verify.experiments.data_checks import class_balance, duplicate_report, truncation_stats  # noqa: E402

TASKS = {"mrpc": ("sentence1", "sentence2"), "cola": ("sentence",), "sst2": ("sentence",)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-large-uncased")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", default="data_check.json")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    report = {}
    for task, fields in TASKS.items():
        raw = load_dataset("nyu-mll/glue", task)
        join = lambda split: [" ||| ".join(row[f] for f in fields) for row in raw[split]]
        train_t, val_t = join("train"), join("validation")
        lengths = [len(tok(*[row[f] for f in fields])["input_ids"]) for row in raw["train"]]
        report[task] = {
            "duplicates": duplicate_report(train_t, val_t, raw["train"]["label"]),
            "class_balance_train": class_balance(raw["train"]["label"]),
            "class_balance_val": class_balance(raw["validation"]["label"]),
            "truncation_train": truncation_stats(lengths, a.max_len),
        }
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"{'task':6} {'train':>7} {'val':>6} {'dup(train)':>11} {'val in train':>13} {'conflicts':>10} "
          f"{'majority':>9} {'truncated':>10}")
    for task, r in report.items():
        d, c, t = r["duplicates"], r["class_balance_train"], r["truncation_train"]
        print(f"{task:6} {d['train_size']:>7} {d['val_size']:>6} {d['train_internal_duplicates']:>11} "
              f"{d['val_in_train']:>13} {d['train_label_conflict_groups']:>10} {c['majority_frac']:>9.3f} "
              f"{t['frac_truncated']:>10.4f}")
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
