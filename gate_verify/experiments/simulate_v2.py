"""
Corrected offline simulation of Gate-and-Verify Layer Tuning (CPU only, no training).

It replays the importance logs of the POC runs and the real probe results of the
Gate-and-Verify runs through the REAL algorithm classes (ImportanceTracker,
StabilityGate, DriftAuditor, Verifier), so the simulation tests the code that was run.

Fixes over simulate_gate_verify.py (v1):
  1. Fair target. Every commit is scored against the Top-k of the SECOND HALF of
     training (checkpoints >= 50%), which shares no data with any commit made at <= 35%.
     A noise ceiling (split-half agreement inside the second half) shows the best
     overlap that is possible at all, and chance (k/L) the worst.
  2. Short-memory ranking: the same EMA the real run uses (no cumulative mean).
  3. Fixed-time commit baselines (15/25/35%) and the free middle-k rule, so the gate
     is compared with what it is supposed to beat.
  4. Audit tested with INJECTED drift (known layers, known time): detection rate,
     detection delay, and false-alarm rate on undrifted runs.
  5. Verify tolerance rule tested on the REAL probe losses (decisions per tolerance,
     sensitivity to probe noise, agreement with later final scores).

Limitations (stated, not hidden): the logs hold ONE gradient-norm observation per 5%
decision interval, so the replay sees fewer observations than the real run (which
averages ~10 per interval); importance is a proxy for utility; injected drift is
synthetic; the verify check uses 9 real decisions.

Usage (from ~/capstone-project, venv active, env.sh sourced):
    python -m gate_verify.experiments.simulate_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional

import numpy as np

from ..core import DriftAuditor, GVConfig, ImportanceTracker, ProbePlan, StabilityGate, Verifier
from ..core.gate import set_overlap

DRIFT_FRACS = (0.5, 0.7)
DRIFT_SIZES = (8, 4, 2)
GATE_GRID = [(o, s) for o in (0.75, 0.875, 1.0) for s in (1, 2, 3)]
FIXED_FRACS = (0.15, 0.25, 0.35)
AUDIT_GRID = [(h, th, v) for h in (0.5, 1.0, 2.0) for th in (0.5, 0.625, 0.75) for v in (1, 2)]
PROBE_NOISE = (0.01, 0.02, 0.05)
TOLERANCES = (0.0, 0.01, 0.02, 0.05, 0.10)


# ----------------------------------------------------------------------------- data
def load_run(rdir: Path, model: str, ds: str, seed: int) -> Optional[dict]:
    p = rdir / model / ds / "monitored" / f"seed{seed}" / "importance_log.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(line) for line in open(p) if line.strip()]
    recs.sort(key=lambda r: r["step"])
    n_layers = len(recs[0]["importance"])
    rows, pcts = [], []
    for r in recs:
        vals = [r["importance"].get(str(layer)) for layer in range(n_layers)]
        if any(v is None for v in vals):
            continue
        a = np.array(vals, dtype=float)
        if not np.all(np.isfinite(a)) or a.sum() <= 0:
            continue
        rows.append(a)
        pcts.append(float(r["pct_of_training"]))
    if len(rows) < 6:
        return None
    return {"scores": np.array(rows), "pct": np.array(pcts)}


def shares(scores: np.ndarray) -> np.ndarray:
    return scores / scores.sum(axis=1, keepdims=True)


def topk_of(vec: np.ndarray, k: int) -> FrozenSet[int]:
    return frozenset(np.argsort(-vec, kind="stable")[:k].tolist())


def decision_indices(pct: np.ndarray) -> List[int]:
    """Decisions happen before the end of training (the real controller never decides at 100%)."""
    return [t for t in range(len(pct)) if pct[t] < 100.0 - 1e-9]


def make_tracker(cfg: GVConfig) -> ImportanceTracker:
    # one logged observation per decision interval -> half-life counted in observations
    return ImportanceTracker(cfg.num_layers, cfg.ema_halflife_intervals, cfg.normalize_observations)


# ----------------------------------------------------------------------------- A: gate
def replay_gate(run: dict, cfg: GVConfig) -> Optional[dict]:
    tr, gate = make_tracker(cfg), StabilityGate(cfg.gate_min_overlap, cfg.gate_stable_checks,
                                                cfg.gate_min_decisions, cfg.gate_deadline_frac)
    for t in decision_indices(run["pct"]):
        tr.update(run["scores"][t])
        r = gate.observe(tr.topk(cfg.k), run["pct"][t] / 100.0)
        if r.open:
            return {"idx": t, "pct": float(run["pct"][t]), "forced": r.forced, "set": tr.topk(cfg.k)}
    return None


def fixed_time_commit(run: dict, cfg: GVConfig, frac: float) -> Optional[dict]:
    tr = make_tracker(cfg)
    for t in decision_indices(run["pct"]):
        tr.update(run["scores"][t])
        if run["pct"][t] >= frac * 100.0 - 1e-9:
            return {"idx": t, "pct": float(run["pct"][t]), "set": tr.topk(cfg.k)}
    return None


def second_half(run: dict, cfg: GVConfig):
    idx = np.where(run["pct"] >= 50.0)[0]
    if len(idx) < 4:
        return None
    sh = shares(run["scores"])[idx]
    target = topk_of(sh.mean(0), cfg.k)
    ceiling = set_overlap(topk_of(sh[0::2].mean(0), cfg.k), topk_of(sh[1::2].mean(0), cfg.k))
    return target, ceiling


def middle_set(cfg: GVConfig) -> FrozenSet[int]:
    s = (cfg.num_layers - cfg.k) // 2
    return frozenset(range(s, s + cfg.k))


def phase_stability(run: dict, cfg: GVConfig) -> Dict[str, List[float]]:
    """Overlap of successive EMA Top-k sets, bucketed by training phase: does the ranking settle at all?"""
    tr, prev, out = make_tracker(cfg), None, {"<=15%": [], "15-30%": [], "30-50%": [], ">50%": []}
    for t in decision_indices(run["pct"]):
        tr.update(run["scores"][t])
        cur = tr.topk(cfg.k)
        if prev is not None:
            p = run["pct"][t]
            out["<=15%" if p <= 15 else "15-30%" if p <= 30 else "30-50%" if p <= 50 else ">50%"].append(set_overlap(prev, cur))
        prev = cur
    return out


def mean_or_none(xs):
    return float(np.mean(xs)) if len(xs) else None


def fmt(x, nd=2, pct=False):
    if x is None:
        return "  -  "
    return f"{x * 100:.0f}%" if pct else f"{x:.{nd}f}"


def run_gate_section(runs: Dict[tuple, dict], cfg0: GVConfig) -> dict:
    result = {"per_run": {}, "grid": {}, "baselines": {}, "phase": {}}
    chance = cfg0.k / cfg0.num_layers
    print(f"=== A. GATE vs BASELINES. Score = Top-{cfg0.k} overlap with the second-half target "
          f"(chance {chance:.2f}) ===")
    ceil_all, rows_all = [], {}
    for key, run in runs.items():
        sh = second_half(run, cfg0)
        if sh is None:
            continue
        target, ceiling = sh
        g = replay_gate(run, cfg0)
        entry = {"ceiling": ceiling, "middle": set_overlap(middle_set(cfg0), target)}
        if g:
            entry.update(gate_pct=g["pct"], gate_forced=g["forced"], gate_overlap=set_overlap(g["set"], target))
        for f in FIXED_FRACS:
            fx = fixed_time_commit(run, cfg0, f)
            if fx:
                entry[f"fixed_{int(f * 100)}"] = set_overlap(fx["set"], target)
        result["per_run"][f"{key[0]}/seed{key[1]}"] = entry
        ceil_all.append(ceiling)
        rows_all[key] = entry
    print("dataset/seed      gate@pct  forced  gate_ov  fixed15  fixed25  fixed35  middle  ceiling")
    for key, e in rows_all.items():
        print(f"{key[0]:5s}/seed{key[1]:<5d}  {fmt(e.get('gate_pct'), 0):>6}  {str(e.get('gate_forced', '-')):>6}  "
              f"{fmt(e.get('gate_overlap')):>7}  {fmt(e.get('fixed_15')):>7}  {fmt(e.get('fixed_25')):>7}  "
              f"{fmt(e.get('fixed_35')):>7}  {fmt(e['middle']):>6}  {fmt(e['ceiling']):>7}")
    print("\nMean over runs:")
    names = ["gate_overlap", "fixed_15", "fixed_25", "fixed_35", "middle", "ceiling"]
    for n in names:
        m = mean_or_none([e[n] for e in rows_all.values() if n in e])
        result["baselines"][n] = m
        print(f"  {n:13s} {fmt(m)}")
    forced = [e["gate_forced"] for e in rows_all.values() if "gate_forced" in e]
    gp = [e["gate_pct"] for e in rows_all.values() if "gate_pct" in e]
    print(f"  gate opens at {fmt(mean_or_none(gp), 0)}% on average; forced by deadline in "
          f"{sum(forced)}/{len(forced)} runs; earliest possible point is 15%")
    result["gate_open_pct_mean"] = mean_or_none(gp)

    print("\nGate parameter grid (min_overlap, stable_checks) - other settings default:")
    print("min_ov  checks   open@%   forced   overlap_vs_target")
    for ov, st in GATE_GRID:
        cfg = cfg0.with_overrides(gate_min_overlap=ov, gate_stable_checks=st)
        pcts, forced, ovs = [], [], []
        for run in runs.values():
            sh, g = second_half(run, cfg), replay_gate(run, cfg)
            if sh and g:
                pcts.append(g["pct"]); forced.append(g["forced"]); ovs.append(set_overlap(g["set"], sh[0]))
        tag = "  <- default" if (ov, st) == (cfg0.gate_min_overlap, cfg0.gate_stable_checks) else ""
        result["grid"][f"{ov}|{st}"] = {"open_pct": mean_or_none(pcts), "forced_rate": mean_or_none(forced),
                                         "overlap": mean_or_none(ovs)}
        print(f"{ov:5.3f}  {st:5d}   {fmt(mean_or_none(pcts), 0):>6}   {fmt(mean_or_none(forced), pct=True):>5}   "
              f"{fmt(mean_or_none(ovs)):>6}{tag}")

    print("\nDoes the ranking settle? Mean overlap of successive EMA Top-k sets by phase:")
    buckets: Dict[str, List[float]] = {}
    for run in runs.values():
        for b, v in phase_stability(run, cfg0).items():
            buckets.setdefault(b, []).extend(v)
    for b in ("<=15%", "15-30%", "30-50%", ">50%"):
        m = mean_or_none(buckets.get(b, []))
        result["phase"][b] = m
        print(f"  {b:7s} {fmt(m)}")
    return result


# ----------------------------------------------------------------------------- B: audit
def swap_drift(scores: np.ndarray, committed: FrozenSet[int], d: int, n: int, rng) -> np.ndarray:
    """From checkpoint d on, exchange the importance of n committed layers with the n least
    important layers outside the committed set (a known, hard shift of the gradient signal)."""
    out = scores.copy()
    if n <= 0:
        return out
    low = [int(layer) for layer in np.argsort(shares(scores).mean(0)) if int(layer) not in committed][:n]
    pick = rng.choice(sorted(committed), size=n, replace=False)
    for a, b in zip(pick, low):
        out[d:, [a, b]] = out[d:, [b, a]]
    return out


def audit_triggers(scores: np.ndarray, pct: np.ndarray, cfg: GVConfig, committed, c: int) -> List[int]:
    aud = DriftAuditor(cfg)
    aud.arm(committed)
    last = decision_indices(pct)[-1]
    return [t for t in range(c + 1, last + 1) if aud.observe(scores[t]).triggered]


def run_audit_section(runs: Dict[tuple, dict], cfg0: GVConfig, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    trials = []   # (scores, pct, committed, c, d, n)
    controls = []
    for key, run in runs.items():
        g = replay_gate(run, cfg0)
        if not g:
            continue
        c, committed = g["idx"], g["set"]
        controls.append((run["scores"], run["pct"], committed, c))
        last = decision_indices(run["pct"])[-1]
        for f in DRIFT_FRACS:
            d = int(np.argmax(run["pct"] >= f * 100.0 - 1e-9))
            if d < c + 2 or d > last - 2:
                continue
            for n in DRIFT_SIZES:
                trials.append((swap_drift(run["scores"], committed, d, n, rng), run["pct"], committed, c, d, n))
    print(f"\n=== B. DRIFT AUDIT with injected drift ({len(controls)} undrifted controls, {len(trials)} drifted trials) ===")
    print("Drift = n of the 8 committed layers swapped with the least important layers from 50% or 70% of training.")
    print("false-alarm = trigger on an UNDRIFTED run; det(n) = share of drifted trials caught, delay in 5% intervals;")
    print("late = share of triggers in the last 15% of training (a reopen there has no time to pay off).")
    print("halflife  min_ov  consec   false-alarm   late   det(8)  delay   det(4)  delay   det(2)")
    out = {}
    for h, th, v in AUDIT_GRID:
        cfg = cfg0.with_overrides(audit_halflife_intervals=h, audit_min_overlap=th, audit_consecutive=v)
        fa, late = [], []
        for scores, pct, committed, c in controls:
            tr = audit_triggers(scores, pct, cfg, committed, c)
            fa.append(len(tr) > 0)
            if tr:
                late.append(pct[tr[0]] >= 85.0)
        det = {n: [] for n in DRIFT_SIZES}
        delay = {n: [] for n in DRIFT_SIZES}
        for scores, pct, committed, c, d, n in trials:
            tr = audit_triggers(scores, pct, cfg, committed, c)
            if tr and tr[0] < d:
                continue            # false alarm before the drift: counted in the controls
            hit = [t for t in tr if t >= d]
            det[n].append(bool(hit))
            if hit:
                delay[n].append(hit[0] - d)
        row = {"false_alarm": mean_or_none(fa), "late": mean_or_none(late)}
        for n in DRIFT_SIZES:
            row[f"det{n}"], row[f"delay{n}"] = mean_or_none(det[n]), mean_or_none(delay[n])
        out[f"{h}|{th}|{v}"] = row
        tag = "  <- default" if (h, th, v) == (cfg0.audit_halflife_intervals, cfg0.audit_min_overlap, cfg0.audit_consecutive) else ""
        print(f"{h:7.1f}   {th:5.3f}   {v:4d}     {fmt(row['false_alarm'], pct=True):>8}    {fmt(row['late'], pct=True):>5}   "
              f"{fmt(row['det8'], pct=True):>5}  {fmt(row['delay8'], 1):>5}   {fmt(row['det4'], pct=True):>5}  "
              f"{fmt(row['delay4'], 1):>5}   {fmt(row['det2'], pct=True):>5}{tag}")
    return out


# ----------------------------------------------------------------------------- C: verify
def load_probe_decisions(gv_dir: Path, model: str, datasets, seeds) -> List[dict]:
    rows = []
    for ds in datasets:
        for seed in seeds:
            p = gv_dir / model / ds / "gate_verify" / f"seed{seed}" / "events.jsonl"
            if not p.exists():
                continue
            evs = [json.loads(line) for line in open(p) if line.strip()]
            first = next((e for e in evs if e["kind"] in ("commit", "fallback") and "losses" in e), None)
            if first is None or not all(k in first["losses"] for k in ("top_k", "middle_k", "full_ft")):
                continue
            finals = {}
            for m in ("gate_verify", "full_ft", "fixed_middle_k", "fixed_time_top_k_25"):
                rp = gv_dir / model / ds / m / f"seed{seed}" / "result.json"
                if rp.exists():
                    finals[m] = json.load(open(rp))["final_metric"]
            rows.append({"ds": ds, "seed": seed, "frac": first["frac"], "losses": first["losses"], "finals": finals})
    return rows


def decide_with(cfg: GVConfig, losses: dict) -> str:
    plan = ProbePlan({"top_k": frozenset(range(cfg.k)), "middle_k": frozenset(range(cfg.k, 2 * cfg.k))})
    d = Verifier(cfg).decide(plan, losses)
    return d.chosen if d.commit else "full_ft"


def run_verify_section(rows: List[dict], cfg0: GVConfig, draws: int, seed: int) -> dict:
    out = {}
    if not rows:
        print("\n[C skipped] no gate_verify events found in the results_gv directory.")
        return out
    print(f"\n=== C. VERIFY RULE on the {len(rows)} REAL probe decisions ===")
    print("dataset/seed   probe_frac   top      middle   full-FT   gap(top vs middle)   choice @ tolerance " +
          "/".join(f"{t:.0%}" for t in TOLERANCES))
    gaps, agree = [], []
    for r in rows:
        L = r["losses"]
        gap = (L["top_k"] - L["middle_k"]) / max(L["top_k"], L["middle_k"])
        gaps.append(abs(gap))
        choices = [decide_with(cfg0.with_overrides(verify_tol_rel=t), L)[:3] for t in TOLERANCES]
        f = r["finals"]
        if "fixed_middle_k" in f and "fixed_time_top_k_25" in f:
            probe_prefers_top = L["top_k"] < L["middle_k"]
            final_prefers_top = f["fixed_time_top_k_25"] > f["fixed_middle_k"]
            agree.append(probe_prefers_top == final_prefers_top)
        print(f"{r['ds']:5s}/seed{r['seed']:<5d}  {r['frac']:.2f}      {L['top_k']:.4f}  {L['middle_k']:.4f}  {L['full_ft']:.4f}   "
              f"{gap * 100:+5.1f}%             {'/'.join(choices)}")
    out["median_abs_gap"] = float(np.median(gaps))
    out["gaps_below_1pct"] = int(sum(g < 0.01 for g in gaps))
    out["gaps_below_2pct"] = int(sum(g < 0.02 for g in gaps))
    print(f"\n  |top-middle| probe gap: median {out['median_abs_gap'] * 100:.1f}%; below 1%: "
          f"{out['gaps_below_1pct']}/{len(rows)}; below 2%: {out['gaps_below_2pct']}/{len(rows)}")
    if agree:
        out["probe_vs_final_agree"] = [int(sum(agree)), len(agree)]
        print(f"  probe order (top vs middle) agrees with the later final-score order "
              f"(fixed-time Top-8 vs fixed middle-8): {sum(agree)}/{len(agree)}")
    rng = np.random.default_rng(seed)
    print("\n  Sensitivity to probe noise (relative noise on each probe loss; default rule, tolerance "
          f"{cfg0.verify_tol_rel:.0%}):")
    print("  noise   same choice as noiseless   top<->middle flips   fallback rate")
    out["noise"] = {}
    for sig in PROBE_NOISE:
        same = flips = fb = n = 0
        for r in rows:
            base = decide_with(cfg0, r["losses"])
            for _ in range(draws):
                noisy = {k: v * (1.0 + rng.normal(0.0, sig)) for k, v in r["losses"].items()}
                ch = decide_with(cfg0, noisy)
                same += ch == base
                flips += (ch != base and ch != "full_ft" and base != "full_ft")
                fb += ch == "full_ft"
                n += 1
        out["noise"][str(sig)] = {"same": same / n, "flip": flips / n, "fallback": fb / n}
        print(f"  {sig:5.0%}   {same / n:12.0%}               {flips / n:8.0%}            {fb / n:6.0%}")
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-large")
    ap.add_argument("--datasets", nargs="+", default=["mrpc", "cola", "sst2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--results-dir", default="results", help="POC results (importance logs)")
    ap.add_argument("--gv-dir", default="results_gv", help="Gate-and-Verify results (events, final scores)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = {}
    for ds in args.datasets:
        for s in args.seeds:
            r = load_run(Path(args.results_dir), args.model, ds, s)
            if r is None:
                print(f"[skip] no importance log for {ds}/seed{s}")
            else:
                runs[(ds, s)] = r
    if not runs:
        raise SystemExit("No importance logs found - check --results-dir.")
    n_layers = next(iter(runs.values()))["scores"].shape[1]
    cfg0 = GVConfig(num_layers=n_layers, k=args.k)
    print(f"Runs: {sorted(runs)}   layers={n_layers}   k={args.k}\n")

    payload = {"runs": [list(x) for x in sorted(runs)], "k": args.k}
    payload["gate"] = run_gate_section(runs, cfg0)
    payload["audit"] = run_audit_section(runs, cfg0, args.seed)
    payload["verify"] = run_verify_section(load_probe_decisions(Path(args.gv_dir), args.model, args.datasets, args.seeds),
                                           cfg0, args.draws, args.seed)
    out_dir = Path(args.results_dir) / args.model / "simulation"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "simulation_v2.json", "w") as f:
        json.dump(payload, f, indent=2, default=float)
    print(f"\nSaved: {out_dir / 'simulation_v2.json'}   (the v1 file simulation_summary.json is untouched)")


if __name__ == "__main__":
    main()
