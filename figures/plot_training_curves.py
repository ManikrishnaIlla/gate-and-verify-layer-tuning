"""
F2: training behaviour of one seed per method, one column per dataset.
  top row    training loss (solid) and DEV-slice loss (dashed) against the fraction of training
  bottom row total gradient norm of the trainable parameters at every step (log scale)
A dotted vertical line marks the commit of a Gate-and-Verify run. After the commit the norm covers only the
trainable parameters, so it is not comparable with a full fine-tuning run across that line.

    python figures/plot_training_curves.py results_m3 --seed 1001 --out fig_curves
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import METHOD_ORDER, color, load_results, pick  # noqa: E402


def commit_fraction(res):
    for h in res.get("history", []):
        if h.get("set_trainable") is not None:
            return h["step"] / float(res["total_steps"])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--seed", type=int, default=None, help="default: the smallest seed present")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=["full_ft", "gate_verify", "fixed_time_middle_k_15"])
    ap.add_argument("--out", default="fig_curves")
    a = ap.parse_args()

    results = load_results(a.root)
    if not results:
        raise SystemExit(f"no result.json under {a.root}")
    seed = a.seed if a.seed is not None else min(r["seed"] for r in results)
    datasets = a.datasets or sorted({r["dataset"] for r in results})
    methods = [m for m in METHOD_ORDER + a.methods if m in a.methods]

    fig, axes = plt.subplots(2, len(datasets), figsize=(4.2 * len(datasets), 6.2), squeeze=False)
    for j, ds in enumerate(datasets):
        top, bot = axes[0][j], axes[1][j]
        top.set_title(f"{ds} (seed {seed})")
        any_data = False
        for m in methods:
            r = pick(results, ds, m, seed)
            if not r or not r.get("curve"):
                continue
            any_data = True
            x = [c["frac"] for c in r["curve"]]
            top.plot(x, [c["train_loss"] for c in r["curve"]], color=color(m), lw=1.6, label=m)
            top.plot(x, [c["dev_loss"] for c in r["curve"]], color=color(m), lw=1.6, ls="--")
            g = np.array([np.nan if v is None else v for v in r.get("grad_norm_trace", [])], float)
            if len(g):
                bot.plot(np.arange(1, len(g) + 1) / len(g), g, color=color(m), lw=0.6, alpha=0.8)
            cf = commit_fraction(r)
            if cf is not None:
                for ax in (top, bot):
                    ax.axvline(cf, color=color(m), ls=":", lw=1.2)
        if not any_data:
            top.text(0.5, 0.5, "no data", transform=top.transAxes, ha="center")
        bot.set_yscale("log")
        top.set_ylabel("loss  (solid: train, dashed: dev)" if j == 0 else "")
        bot.set_ylabel("grad norm (trainable params)" if j == 0 else "")
        bot.set_xlabel("fraction of training")
        for ax in (top, bot):
            ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(f"{a.out}.pdf", bbox_inches="tight")
    fig.savefig(f"{a.out}.png", dpi=160, bbox_inches="tight")
    print(f"written: {a.out}.pdf / {a.out}.png")


if __name__ == "__main__":
    main()
