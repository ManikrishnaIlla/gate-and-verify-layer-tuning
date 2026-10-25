"""Aggregate results_gv into one table: mean/std per (dataset, method), plus gate-verify decisions."""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def main(root: str = "results_gv") -> None:
    rows = defaultdict(list)
    for f in sorted(Path(root).rglob("result.json")):
        r = json.loads(f.read_text())
        rows[(r["dataset"], r["method"])].append(r)
    print("± is the sample standard deviation (n-1) over seeds; f1 is the positive-class F1 (MRPC is reported with it).")
    print(f"{'dataset':8} {'method':22} {'n':>2} {'metric':>14} {'f1':>7} {'wall_s':>8} {'partial':>8} {'decision'}")
    for (ds, m), rs in sorted(rows.items()):
        v = [r["final_metric"] for r in rs]
        sd = st.stdev(v) if len(v) > 1 else 0.0
        f1s = [r["final_f1"] for r in rs if "final_f1" in r]
        f1 = f"{st.mean(f1s):.4f}" if len(f1s) == len(rs) else "-"
        dec = ""
        if m == "gate_verify":
            dec = ", ".join(
                (next((e.get("chosen") for e in r["events"] if e["kind"] == "commit"), "fallback")
                 + (f"@{next((e['frac'] for e in r['events'] if e['kind']=='commit'), 0):.2f}")) for r in rs)
        print(f"{ds:8} {m:22} {len(v):>2} {st.mean(v):.4f}±{sd:.4f} {f1:>7} {st.mean(r['wall_seconds'] for r in rs):8.0f} "
              f"{st.mean(r['partial_step_fraction'] for r in rs):8.2f} {dec}")

if __name__ == "__main__":
    main(*sys.argv[1:])
