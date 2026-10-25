"""
Ranking report (numpy only). Answers: is the Top-8 just "the deepest layers", and is the middle-8 control
really different from the Top-8?

For every (dataset, seed) importance log it prints:
  top8        the 8 layers (numbered 1..24) with the largest mean share of the gradient norm over the
              second half of training (>= 50%), the same target the simulation uses
  mid / last / first   overlap (of 8) of that Top-8 with layers 9-16, 17-24, 1-8
  rho_depth   Spearman correlation between a layer's mean share and its depth (+1 = deeper layer, more gradient)
It also prints, per seed, the Top-8 overlap between datasets, and (if --gv-dir is given) the 8 layers that
Gate-and-Verify / the fixed-time runs really committed to, with their overlap with layers 9-16.

usage:
    python ranking_report.py <importance-log root, e.g. results or poc/results> [--gv-dir results_gv] > ranking_report.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np

K, L = 8, 24
MIDDLE = set(range((L - K) // 2, (L - K) // 2 + K))     # 0-based 8..15 = layers 9..16
LAST, FIRST = set(range(L - K, L)), set(range(K))


def load(root, model, ds, seed):
    p = Path(root) / model / ds / "monitored" / f"seed{seed}" / "importance_log.jsonl"
    if not p.exists():
        return None
    rows, pct = [], []
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        v = [r["importance"].get(str(i)) for i in range(L)]
        if any(x is None for x in v):
            continue
        a = np.array(v, float)
        if np.all(np.isfinite(a)) and a.sum() > 0:
            rows.append(a / a.sum())
            pct.append(float(r["pct_of_training"]))
    return (np.array(rows), np.array(pct)) if len(rows) >= 6 else None


def top(vec):
    return set(np.argsort(-vec, kind="stable")[:K].tolist())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def show(s):
    return " ".join(f"{i + 1:2d}" for i in sorted(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--gv-dir", default=None)
    ap.add_argument("--model", default="bert-large")
    ap.add_argument("--datasets", nargs="+", default=["mrpc", "cola", "sst2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    a = ap.parse_args()

    tops = {}
    print("== Top-8 of the second half of training (layers numbered 1-24)")
    print(f"{'dataset':6} {'seed':>5}  {'top8 layers':<26} {'mid(9-16)':>9} {'last(17-24)':>11} {'first(1-8)':>10} {'rho_depth':>9}")
    for ds in a.datasets:
        for seed in a.seeds:
            r = load(a.root, a.model, ds, seed)
            if r is None:
                continue
            sh, pct = r
            m = sh[pct >= 50.0].mean(0)
            t = top(m)
            tops[(ds, seed)] = t
            print(f"{ds:6} {seed:>5}  {show(t):<26} {len(t & MIDDLE):>7}/8 {len(t & LAST):>9}/8 {len(t & FIRST):>8}/8 {spearman(m, np.arange(L)):>9.2f}")

    print("\n== Top-8 overlap between datasets (same seed), out of 8")
    for seed in a.seeds:
        for i, d1 in enumerate(a.datasets):
            for d2 in a.datasets[i + 1:]:
                if (d1, seed) in tops and (d2, seed) in tops:
                    print(f"seed {seed:>5}  {d1} vs {d2}: {len(tops[(d1, seed)] & tops[(d2, seed)])}/8")

    if a.gv_dir:
        print("\n== Layers really committed by the real runs (layers 1-24) and overlap with layers 9-16")
        for f in sorted(Path(a.gv_dir).glob(f"{a.model}/*/*/seed*/result.json")):
            method = f.parent.parent.name
            if not (method == "gate_verify" or method.startswith("fixed_time")):
                continue
            res = json.loads(f.read_text())
            ev = [e for e in res.get("events", []) if e.get("kind") == "commit"]
            if not ev:
                print(f"{f.parent.parent.parent.name:6} {method:22} {f.parent.name:9} no commit (fallback)")
                continue
            e = ev[0]
            lay = e.get("layers")
            if lay:
                s = set(int(x) for x in lay)
                print(f"{f.parent.parent.parent.name:6} {method:22} {f.parent.name:9} {str(e.get('chosen')):9} "
                      f"frac={e.get('frac', float('nan')):.2f}  layers: {show(s)}  mid-overlap {len(s & MIDDLE)}/8")
            else:
                print(f"{f.parent.parent.parent.name:6} {method:22} {f.parent.name:9} {e.get('chosen')} (layers not logged)")


if __name__ == "__main__":
    main()
