"""Aggregate results_gv into one table: mean/std per (dataset, method), plus gate-verify decisions."""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def main(root: str = "results_gv") -> None:
    rows = defaultdict(list)
    for f in Path(root).glob("*/*/*/seed*/result.json"):
        r = json.loads(f.read_text())
        rows[(r["dataset"], r["method"])].append(r)
    print(f"{'dataset':8} {'method':22} {'n':>2} {'metric':>14} {'wall_s':>8} {'partial':>8} {'decision'}")
    for (ds, m), rs in sorted(rows.items()):
        v = [r["final_metric"] for r in rs]
        sd = st.pstdev(v) if len(v) > 1 else 0.0
        dec = ""
        if m == "gate_verify":
            dec = ", ".join(
                (next((e.get("chosen") for e in r["events"] if e["kind"] == "commit"), "fallback")
                 + (f"@{next((e['frac'] for e in r['events'] if e['kind']=='commit'), 0):.2f}")) for r in rs)
        print(f"{ds:8} {m:22} {len(v):>2} {st.mean(v):.4f}±{sd:.4f} {st.mean(r['wall_seconds'] for r in rs):8.0f} "
              f"{st.mean(r['partial_step_fraction'] for r in rs):8.2f} {dec}")


if __name__ == "__main__":
    main(*sys.argv[1:])
