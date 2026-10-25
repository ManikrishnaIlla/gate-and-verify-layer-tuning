"""
F3: score against cost, one panel per dataset, one point per method (mean over seeds, error bar = sample std).
  --x energy   GPU energy in kJ (only runs measured with --energy and no other process on the card)
  --x time     training seconds without the logging evaluations (noisy on a shared GPU)
  --x memory   peak GPU memory in MB (overall peak; the warm-up sets it for Gate-and-Verify)

    python figures/plot_cost.py results_m3 --x energy --out fig_cost
"""
import argparse
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from _common import METHOD_ORDER, color, load_results  # noqa: E402


def cost_of(r, which):
    if which == "energy":
        e = r.get("energy") or {}
        return e["gpu_energy_j"] / 1000.0 if e.get("available") and e.get("other_processes_max", 0) == 0 else None
    if which == "time":
        return r.get("train_seconds_ex_logging")
    return r.get("peak_mem_mb") or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--x", choices=["energy", "time", "memory"], default="energy")
    ap.add_argument("--out", default="fig_cost")
    a = ap.parse_args()
    results = load_results(a.root)
    if not results:
        raise SystemExit(f"no result.json under {a.root}")
    label = {"energy": "GPU energy (kJ)", "time": "training time without logging (s)", "memory": "peak GPU memory (MB)"}[a.x]
    datasets = sorted({r["dataset"] for r in results})
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        ax.set_title(ds)
        plotted = 0
        for m in [m for m in METHOD_ORDER] + sorted({r["method"] for r in results} - set(METHOD_ORDER)):
            rs = [r for r in results if r["dataset"] == ds and r["method"] == m]
            xs = [c for c in (cost_of(r, a.x) for r in rs) if c is not None]
            ys = [r["final_metric"] for r in rs]
            if not xs or not ys:
                continue
            plotted += 1
            ax.errorbar(st.mean(xs), st.mean(ys), yerr=st.stdev(ys) if len(ys) > 1 else 0,
                        xerr=st.stdev(xs) if len(xs) > 1 else 0, fmt="o", color=color(m), capsize=3, label=m)
        if not plotted:
            ax.text(0.5, 0.5, f"no {a.x} data", transform=ax.transAxes, ha="center")
        ax.set_xlabel(label)
        ax.set_ylabel("score" if ax is axes[0][0] else "")
        ax.grid(alpha=0.25)
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.savefig(f"{a.out}.pdf", bbox_inches="tight")
    fig.savefig(f"{a.out}.png", dpi=160, bbox_inches="tight")
    print(f"written: {a.out}.pdf / {a.out}.png")


if __name__ == "__main__":
    main()
