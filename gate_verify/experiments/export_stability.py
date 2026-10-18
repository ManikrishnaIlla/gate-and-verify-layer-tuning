"""
Export the ranking-stability curves from the POC importance logs to one CSV (numpy only, no plotting).

For every run it replays the logged gradient-norm observations through the REAL ImportanceTracker
(same EMA as the simulation) and writes, per checkpoint:
  succ_overlap    Top-k overlap between this checkpoint's Top-k and the previous checkpoint's (what the gate sees)
  target_overlap  Top-k overlap with the second-half target (Top-k of the mean share over >= 50% of training);
                  only for checkpoints < 50%, so no data is shared with the target
  ceiling         split-half agreement inside the second half (best overlap that is possible at all)

Usage (from ~/capstone-project, venv active, env.sh sourced):
    python -m gate_verify.experiments.export_stability
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..core import GVConfig
from ..core.gate import set_overlap
from .simulate_v2 import decision_indices, load_run, make_tracker, second_half


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-large")
    ap.add_argument("--datasets", nargs="+", default=["mrpc", "cola", "sst2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="stability_curve.csv")
    args = ap.parse_args()

    rows = []
    for ds in args.datasets:
        for seed in args.seeds:
            run = load_run(Path(args.results_dir), args.model, ds, seed)
            if run is None:
                print(f"[skip] no importance log for {ds}/seed{seed}")
                continue
            cfg = GVConfig(num_layers=run["scores"].shape[1], k=args.k)
            sh = second_half(run, cfg)
            if sh is None:
                print(f"[skip] {ds}/seed{seed}: too few second-half checkpoints")
                continue
            target, ceiling = sh
            tr, prev = make_tracker(cfg), None
            for t in decision_indices(run["pct"]):
                tr.update(run["scores"][t])
                cur = tr.topk(cfg.k)
                pct = float(run["pct"][t])
                rows.append([ds, seed, pct,
                             "" if prev is None else f"{set_overlap(prev, cur):.4f}",
                             f"{set_overlap(cur, target):.4f}" if pct < 50.0 else "",
                             f"{ceiling:.4f}"])
                prev = cur
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seed", "pct", "succ_overlap", "target_overlap", "ceiling"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
