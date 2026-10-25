"""
Paper tables from a results folder (every <...>/seed<N>/result.json under it):

  T1  main results   mean +- SAMPLE std per method and dataset, and the paired difference to full fine-tuning
                     (same seeds) with a 95% interval; MRPC F1 as an extra column
  T2  cost           peak GPU memory (overall, after commit, static), time without the logging evaluations,
                     GPU energy (only counted as clean when no other process shared the card)
  T4  picked layers  per run: layers trained (numbered 1-24), overlap with the middle block (layers 9-16),
                     when the gate opened, forced or not, number of Verify decisions, fallback

    python -m gate_verify.experiments.report_tables results_m3 [--latex] [--csv-dir tables]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path
from typing import Dict, List, Optional, Sequence

METHOD_ORDER = ["full_ft", "gate_verify", "fixed_time_top_k_15", "fixed_time_middle_k_15", "fixed_time_last_k_15",
                "fixed_time_bottom_k_15", "fixed_time_random_k_15", "fixed_time_first_k_15", "fixed_middle_k",
                "fixed_random_k", "fixed_time_top_k_25"]
MIDDLE_0BASED = set(range(8, 16))        # layers 9-16 of 24 (1-based)
# two-sided 95% Student-t critical values by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 25: 2.060, 30: 2.042}


def t_crit(df: int) -> float:
    keys = [k for k in _T95 if k <= df]
    return _T95[max(keys)] if keys and df <= 30 else (1.96 if df > 30 else float("nan"))


def load_results(root) -> List[Dict]:
    out = []
    for f in sorted(Path(root).rglob("result.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if all(k in r for k in ("dataset", "method", "seed", "final_metric")):
            out.append(r)
    return out


def mean_sd(v: Sequence[float]):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)


def _methods(results) -> List[str]:
    present = {r["method"] for r in results}
    return [m for m in METHOD_ORDER if m in present] + sorted(present - set(METHOD_ORDER))


def _by(results) -> Dict[tuple, Dict[int, Dict]]:
    d: Dict[tuple, Dict[int, Dict]] = {}
    for r in results:
        d.setdefault((r["dataset"], r["method"]), {})[r["seed"]] = r
    return d


def paired_diff(a: Dict[int, Dict], b: Dict[int, Dict]):
    """mean, low, high of (a - b) over the seeds both have; None if fewer than 2 shared seeds."""
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return None
    d = [a[s]["final_metric"] - b[s]["final_metric"] for s in seeds]
    m, sd = mean_sd(d)
    half = t_crit(len(d) - 1) * sd / len(d) ** 0.5
    return m, m - half, m + half, len(d)


def table_main(results):
    by, methods = _by(results), _methods(results)
    datasets = sorted({r["dataset"] for r in results})
    header = ["method"]
    for ds in datasets:
        header += [ds, f"{ds} diff vs full FT [95% CI]"]
    if any("final_f1" in r for r in results if r["dataset"] == "mrpc"):
        header.append("mrpc F1")
    rows = []
    for m in methods:
        row = [m]
        for ds in datasets:
            runs = by.get((ds, m), {})
            if not runs:
                row += ["-", "-"]
                continue
            mu, sd = mean_sd([r["final_metric"] for r in runs.values()])
            row.append(f"{mu:.4f}±{sd:.4f} (n={len(runs)})")
            ref = by.get((ds, "full_ft"))
            pd = paired_diff(runs, ref) if (ref and m != "full_ft") else None
            row.append("-" if pd is None else f"{pd[0]:+.4f} [{pd[1]:+.4f}, {pd[2]:+.4f}]")
        if "mrpc F1" in header:
            f1 = [r["final_f1"] for r in by.get(("mrpc", m), {}).values() if "final_f1" in r]
            row.append(f"{st.mean(f1):.4f}" if f1 else "-")
        rows.append(row)
    return header, rows


def table_cost(results):
    header = ["dataset", "method", "n", "peak MB", "peak after commit MB", "static MB", "wall s", "train s (no logging)",
              "GPU energy kJ", "energy runs clean/total"]
    rows = []
    by = _by(results)
    for (ds, m), runs in sorted(by.items(), key=lambda kv: (kv[0][0], (METHOD_ORDER + [kv[0][1]]).index(kv[0][1])
                                                              if kv[0][1] in METHOD_ORDER else 99)):
        rs = list(runs.values())
        f = lambda key, scale=1.0: (f"{st.mean(r[key] for r in rs if key in r) / scale:.0f}"
                                    if any(key in r for r in rs) else "-")
        part = [r["peak_mem_by_phase_mb"].get("train_partial") for r in rs if r.get("peak_mem_by_phase_mb")]
        part = [p for p in part if p]
        en = [r["energy"] for r in rs if r.get("energy", {}).get("available")]
        clean = [e for e in en if e.get("other_processes_max", 0) == 0]
        rows.append([ds, m, str(len(rs)), f("peak_mem_mb"), f"{st.mean(part):.0f}" if part else "-", f("static_mem_mb"),
                     f("wall_seconds"), f("train_seconds_ex_logging"),
                     f"{st.mean(e['gpu_energy_j'] for e in clean) / 1000:.1f}" if clean else "-",
                     f"{len(clean)}/{len(rs)}" if en else "-"])
    return header, rows


def table_layers(results):
    header = ["dataset", "method", "seed", "chosen", "layers trained (1-24)", "overlap with 9-16", "gate opened at",
              "forced", "verify decisions", "fallback"]
    rows = []
    for r in sorted(results, key=lambda r: (r["dataset"], r["method"], r["seed"])):
        if r["method"] == "full_ft":
            continue
        ev = r.get("events", [])
        commit = next((e for e in ev if e["kind"] in ("commit", "fixed_layers")), None)
        gate = next((e for e in ev if e["kind"] == "gate" and e.get("open")), None)
        layers = sorted(commit["layers"]) if commit else []
        rows.append([r["dataset"], r["method"], str(r["seed"]),
                     str(commit.get("chosen", "-")) if commit else "-",
                     " ".join(str(i + 1) for i in layers) if layers else "-",
                     f"{len(set(layers) & MIDDLE_0BASED)}/8" if layers else "-",
                     f"{gate['frac']:.2f}" if gate else "-",
                     ("yes" if gate.get("forced") else "no") if gate else "-",
                     str(sum(1 for e in ev if e["kind"] == "verify_start")) if r["method"] == "gate_verify" else "-",
                     "yes" if any(e["kind"] == "fallback" for e in ev) else "no"])
    return header, rows


def render(header, rows) -> str:
    cols = list(zip(*([header] + rows))) if rows else [[h] for h in header]
    w = [max(len(str(x)) for x in c) for c in cols]
    line = lambda r: "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r))
    return "\n".join([line(header), "  ".join("-" * x for x in w)] + [line(r) for r in rows])


def to_latex(header, rows, caption: str = "", label: str = "") -> str:
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")
    spec = "l" * len(header)
    out = [r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}" if caption else "",
           f"\\label{{{label}}}" if label else "", r"\small", f"\\begin{{tabular}}{{{spec}}}", r"\hline",
           " & ".join(esc(h) for h in header) + r" \\", r"\hline"]
    out += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(x for x in out if x)


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--latex", action="store_true", help="also print LaTeX tables")
    ap.add_argument("--csv-dir", default=None, help="write t1_main.csv, t2_cost.csv, t4_layers.csv here")
    a = ap.parse_args(argv)
    results = load_results(a.root)
    if not results:
        raise SystemExit(f"no result.json found under {a.root}")
    tables = [("T1 main results (± is the sample std over seeds; diff is paired by seed)", "t1_main", table_main(results)),
              ("T2 cost (energy = GPU board power only; 'clean' = no other process on the card)", "t2_cost",
               table_cost(results)),
              ("T4 layers trained (numbered 1-24; 9-16 is the middle block)", "t4_layers", table_layers(results))]
    for title, stem, (h, rows) in tables:
        print(f"\n== {title}\n{render(h, rows)}")
        if a.latex:
            print("\n" + to_latex(h, rows, caption=title, label=f"tab:{stem}"))
        if a.csv_dir:
            Path(a.csv_dir).mkdir(parents=True, exist_ok=True)
            write_csv(Path(a.csv_dir) / f"{stem}.csv", h, rows)


if __name__ == "__main__":
    main()
