import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 6.3})

BLUE, GREY, ORANGE, RED = "#2F6DB5", "#D6D6D6", "#E08A1E", "#C0504D"
INK = "#222222"


# ---------------------------------------------------------------- flowchart
def flowchart(path):
    fig = plt.figure(figsize=(7.16, 5.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")

    def panel(x0, x1, title, fc):
        ax.add_patch(FancyBboxPatch((x0, 1.5), x1 - x0, 69.5, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=fc, ec="#9a9a9a", lw=0.6, zorder=0))
        ax.text((x0 + x1) / 2, 72.3, title, ha="center", va="center", fontsize=7, fontweight="bold", color=INK)

    panel(1, 31, "WARM-UP: all layers train", "#EAF1FA")
    panel(34, 64, "VERIFY: probes are thrown away", "#FDF2E1")
    panel(69.8, 99.5, "COMMITTED: only 8 layers train", "#E9F5EA")

    def box(cx, cy, w, h, text, fc="white", ec=INK, bold=False):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1",
                                    fc=fc, ec=ec, lw=0.8, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", zorder=3, linespacing=1.25,
                fontweight="bold" if bold else "normal")

    def diamond(cx, cy, w, h, text):
        ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                             closed=True, fc="#FFFFFF", ec=INK, lw=0.8, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", zorder=3, linespacing=1.2)

    def line(pts, arrow=True, ls="-", color=INK):
        xs, ys = zip(*pts)
        if arrow:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=0.8, ls=ls, zorder=1, solid_capstyle="butt")
            ax.annotate("", xy=pts[-1], xytext=pts[-2],
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, shrinkA=0, shrinkB=0,
                                        mutation_scale=6, ls="-"), zorder=4)
        else:
            ax.plot(xs, ys, color=color, lw=0.8, ls=ls, zorder=1)

    def lab(x, y, s, ha="center", va="center", bold=True, color=INK, fs=6.2):
        ax.text(x, y, s, ha=ha, va=va, fontsize=fs, fontweight="bold" if bold else "normal", color=color, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))

    # ---- column A: warm-up
    cxA, wA = 16, 24
    box(cxA, 67, wA, 6, "Start: fine-tune all\n24 layers (BERT-large)")
    box(cxA, 57, wA, 8.5, "Every 10 steps: gradient norm\nof each layer → share of the\ntotal → smoothed (EMA)")
    box(cxA, 47, wA, 6.5, "Every 5% of training (decision\npoint): take the Top-8 layers")
    diamond(cxA, 34, wA, 13.5, "Top-8 stable?\n≥ 7 of 8 same as last\ntime, 2 checks in a row")
    diamond(cxA, 17, wA, 11, "30% of training\nreached?")
    line([(cxA, 64), (cxA, 61.25)]); line([(cxA, 52.75), (cxA, 50.25)])
    line([(cxA, 43.75), (cxA, 40.75)]); line([(cxA, 27.25), (cxA, 22.5)])
    lab(cxA + 2.6, 25, "No")
    # wait loop
    line([(cxA - wA / 2, 17), (2.4, 17), (2.4, 57), (cxA - wA / 2, 57)])
    lab(6.0, 19.4, "No")
    # to verify
    line([(cxA + wA / 2, 34), (32.2, 34), (32.2, 58), (36, 58)])
    lab(29.8, 36, "Yes")
    line([(cxA + wA / 2, 17), (32.2, 17), (32.2, 34)], arrow=False)
    lab(29.9, 14.0, "Yes\n(forced)", fs=5.4)

    # ---- column B: verify
    cxB, wB = 49, 26
    box(cxB, 58, wB, 14, "Verify: 3 short probe runs\nfrom a copy of the weights,\nsame batches each:\nTop-8 · middle-8 · full FT", fc="white")
    diamond(cxB, 40, wB, 13.5, "Best of Top-8 / middle-8\nwithin 5% of full-FT\ndev loss?")
    box(cxB, 14, wB, 10, "Fallback: full\nfine-tuning to the end", fc="#F8E3E2", ec=RED, bold=True)
    line([(cxB, 51), (cxB, 46.75)])
    line([(cxB, 33.25), (cxB, 19)]); lab(cxB + 2.6, 26, "No")

    # ---- column C: committed
    cxC, wC = 84.5, 25
    box(cxC, 66, wC, 8, "Commit: train only the chosen\n8 layers (embeddings, classifier\nalso train); 16 are frozen")
    box(cxC, 54, wC, 8, "Every 5%: shadow pass over all\nlayers (no update) → Top-8 from\nshort-memory EMA")
    diamond(cxC, 42, wC, 12, "Drift? overlap with\nchosen set < 5/8,\ntwice in a row")
    diamond(cxC, 29, wC, 10, "Past 85% of\ntraining?")
    diamond(cxC, 15, wC, 10, "Reopen\nalready used?")
    line([(cxC, 62), (cxC, 58)]); line([(cxC, 50), (cxC, 48)])
    line([(cxC, 36), (cxC, 34)]); lab(cxC + 3.2, 35, "Yes")
    line([(cxC, 24), (cxC, 20)]); lab(cxC + 3.2, 22, "No")
    # keep-going loop (drift = No, or late drift ignored)
    line([(cxC + wC / 2, 42), (98.4, 42), (98.4, 54), (cxC + wC / 2, 54)])
    lab(97.7, 44.0, "No", fs=5.8)
    line([(cxC + wC / 2, 29), (98.4, 29), (98.4, 42)], arrow=False)
    lab(97.7, 30.9, "Yes", fs=5.8)
    # B2 yes -> commit
    line([(62, 40), (68.3, 40), (68.3, 66), (cxC - wC / 2, 66)])
    lab(65.2, 42.3, "Yes")
    # reopen (dashed) back to verify
    line([(cxC - wC / 2, 15), (65.6, 15), (65.6, 62), (cxB + wB / 2, 62)], ls=(0, (3, 2)))
    lab(68.9, 16.9, "No", fs=5.8)
    # cap spent -> fallback
    line([(cxC, 10), (cxC, 5.5), (cxB, 5.5), (cxB, 9)], color=RED)
    lab(cxC + 3.6, 7.6, "Yes", color=RED)

    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.replace(".pdf", ".png"), dpi=170, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- idea figure
def idea(path):
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 3.25), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1], "hspace": 0.42})
    n = 24
    chosen = {2, 3, 8, 9, 16, 17, 22, 23}          # example only (0-based layer ids)
    # (a) full fine-tuning
    for r in range(n):
        a.add_patch(Rectangle((0, r), 100, 1, fc=BLUE, ec="white", lw=0.15))
    a.set_title("(a) Full fine-tuning: every layer, every step", fontsize=6.6, loc="left", pad=3)
    # (b) gate and verify
    c0, c1 = 15, 19
    for r in range(n):
        b.add_patch(Rectangle((0, r), c0, 1, fc=BLUE, ec="white", lw=0.15))
        b.add_patch(Rectangle((c1, r), 100 - c1, 1, fc=BLUE if r in chosen else GREY, ec="white", lw=0.15))
    b.add_patch(Rectangle((c0, 0), c1 - c0, n, fc="#FBE3C4", ec=ORANGE, lw=0.5, hatch="////"))
    b.text(0, n + 6.4, "(b) Gate-and-Verify", fontsize=6.6, ha="left", va="bottom")
    for t in range(20, 100, 5):
        b.plot([t + 2.5], [n + 0.9], marker="v", ms=2.2, color=INK, clip_on=False)
    b.text(62, n + 2.6, "drift audit at every 5% checkpoint", ha="center", va="bottom", fontsize=5.4)
    b.text(6.5, -4.6, "warm-up", ha="center", va="top", fontsize=5.4)
    b.text(18.6, -4.6, "verify", ha="center", va="top", fontsize=5.4, color=ORANGE)
    b.text(62, -4.6, "committed: 8 layers train, 16 frozen", ha="center", va="top", fontsize=5.4)
    for ax_ in (a, b):
        ax_.set_xlim(0, 100); ax_.set_ylim(0, n)
        ax_.set_yticks([0.5, 7.5, 15.5, 23.5]); ax_.set_yticklabels(["1", "8", "16", "24"])
        ax_.set_ylabel("layer", fontsize=6.2, labelpad=1)
        ax_.tick_params(axis="both", length=2, labelsize=5.8, pad=1)
        for s in ax_.spines.values():
            s.set_linewidth(0.5)
    b.set_xlabel("training progress (%)", fontsize=6.2, labelpad=12)
    b.set_xticks([0, 20, 40, 60, 80, 100])
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(fc=BLUE, label="layer updates"), Patch(fc=GREY, label="layer frozen"),
                      Patch(fc="#FBE3C4", ec=ORANGE, hatch="////", label="probes (thrown away)")],
             loc="upper center", bbox_to_anchor=(0.5, -0.56), ncol=3, fontsize=5.4, frameon=False,
             handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    flowchart("fig_flowchart.pdf")
    idea("fig_idea.pdf")
    print("ok")
