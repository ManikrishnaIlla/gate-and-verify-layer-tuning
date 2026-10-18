"""
Per-layer importance over training, from the real POC logs (one panel per dataset).

Blue lines = the 8 layers in the second-half Top-8 (the later, trusted ranking). Grey = the other 16.
Dashed line = where the Gate-and-Verify gate opens when the logs are replayed through the real tracker and gate.

usage (repo root):
    python figures/plot_importance_lines.py <poc results dir> <seed> <out prefix>
    python figures/plot_importance_lines.py poc/results 42 fig_importance
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_verify.core import GVConfig
from gate_verify.experiments.simulate_v2 import load_run, replay_gate, second_half, shares

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 6.8})
NAME = {"mrpc": "MRPC", "cola": "CoLA", "sst2": "SST-2"}
BLUE, GREY = "#2F6DB5", "#B8B8B8"


def main(root, seed, out):
    cfg = GVConfig()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), sharey=False)
    for ax, ds in zip(axes, ["mrpc", "cola", "sst2"]):
        run = load_run(Path(root), "bert-large", ds, int(seed))
        if run is None:
            ax.set_title(f"{NAME[ds]}: no log", fontsize=7)
            continue
        sh = shares(run["scores"]) * 100.0
        target, _ = second_half(run, cfg)
        for l in range(sh.shape[1]):
            if l not in target:
                ax.plot(run["pct"], sh[:, l], color=GREY, lw=0.6, zorder=1)
        for l in sorted(target):
            ax.plot(run["pct"], sh[:, l], color=BLUE, lw=1.0, zorder=2)
        g = replay_gate(run, cfg)
        if g:
            ax.axvline(g["pct"], color="#C0504D", ls="--", lw=0.9, zorder=3)
            ax.text(g["pct"] + 1.5, ax.get_ylim()[1] * 0.97, f"gate opens\n{g['pct']:.0f}%", color="#C0504D",
                    fontsize=5.8, va="top")
        ax.set_title(NAME[ds], fontsize=7.2, loc="left")
        ax.set_xlabel("training progress (%)")
        ax.set_xlim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("layer share of gradient norm (%)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], color=BLUE, lw=1.4, label="the 8 layers in the later (second-half) Top-8"),
                        Line2D([0], [0], color=GREY, lw=1.0, label="the other 16 layers"),
                        Line2D([0], [0], color="#C0504D", lw=1.0, ls="--", label="gate opens (replayed)")],
               frameon=False, fontsize=6.2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1], pad=0.4)
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main(*sys.argv[1:4])