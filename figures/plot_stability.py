import csv, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 6.8})
COL = {"mrpc": "#2F6DB5", "cola": "#E08A1E", "sst2": "#3A9A5B"}
MK = {"mrpc": "o", "cola": "s", "sst2": "^"}
NAME = {"mrpc": "MRPC", "cola": "CoLA", "sst2": "SST-2"}


def load(path):
    succ, targ, ceil = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for r in csv.DictReader(open(path)):
        ds, seed, pct = r["dataset"], int(r["seed"]), float(int(round(float(r["pct"]) / 5.0) * 5))
        if r["succ_overlap"] != "":
            succ[ds][pct].append(float(r["succ_overlap"]))
        if r["target_overlap"] != "":
            targ[ds][pct].append(float(r["target_overlap"]))
        ceil[ds][seed] = float(r["ceiling"])
    return succ, targ, ceil


def curve(d):
    xs = sorted(d)
    m = np.array([np.mean(d[x]) for x in xs]); lo = np.array([np.min(d[x]) for x in xs]); hi = np.array([np.max(d[x]) for x in xs])
    return np.array(xs), m, lo, hi


def main(csv_path, out_pdf, out_png):
    succ, targ, ceil = load(csv_path)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={"wspace": 0.22})
    order = [d for d in ("mrpc", "cola", "sst2") if d in succ]
    for ax, data, title in ((a, succ, "(a) Does the ranking settle?"), (b, targ, "(b) Is an early Top-8 close to the later one?")):
        for ds in order:
            x, m, lo, hi = curve(data[ds])
            ax.fill_between(x, lo, hi, color=COL[ds], alpha=0.15, lw=0)
            ax.plot(x, m, color=COL[ds], marker=MK[ds], ms=3, lw=1.1, label=NAME[ds])
        ax.axhline(8 / 24, color="#777", ls=":", lw=0.8)
        ax.axvline(15, color="#999", ls="--", lw=0.6)
        ax.set_ylim(0, 1.05); ax.set_xlim(3, 97 if data is succ else 52)
        ax.set_xlabel("training progress (%)"); ax.set_title(title, fontsize=7.2, loc="left", pad=3)
        ax.tick_params(length=2, pad=1.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", lw=0.3, color="#ddd")
    from matplotlib.lines import Line2D
    a.set_ylabel("Top-8 overlap")
    a.axhline(0.875, color="#444", ls="--", lw=0.8)
    cm = float(np.mean([v for ds in order for v in ceil[ds].values()]))
    b.axhline(cm, color="#444", ls="--", lw=0.8)
    b.set_ylabel("overlap with Top-8 of 50-100%")
    ref_chance = Line2D([0], [0], color="#777", ls=":", lw=0.9, label="chance (1/3)")
    ref_gate15 = Line2D([0], [0], color="#999", ls="--", lw=0.7, label="earliest gate opening (15%)")
    ds_h = [Line2D([0], [0], color=COL[d], marker=MK[d], ms=3, lw=1.1, label=NAME[d]) for d in order]
    a.legend(handles=ds_h + [Line2D([0], [0], color="#444", ls="--", lw=0.9, label="gate threshold (7/8)"), ref_chance, ref_gate15],
             loc="lower right", frameon=False, fontsize=5.8, ncol=1, handlelength=1.8, labelspacing=0.35)
    b.legend(handles=[Line2D([0], [0], color="#444", ls="--", lw=0.9, label="noise ceiling (mean)"), ref_chance, ref_gate15],
             loc="lower right", frameon=False, fontsize=5.8, ncol=1, handlelength=1.8, labelspacing=0.35)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_png, dpi=200, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main(*sys.argv[1:4])
