"""Poster figure and table, black only (results/final/poster_v2/). Reads ladder_ci.csv and k95_v2.csv (src/eval/poster_v2.py).

Usage: .venv/bin/python src/eval/poster_figs.py   (also called at the end of poster_v2.py)
Writes fig_options_by_target.pdf/.png (4 panels: Gope, USK, j4ckdev, WS; 95% group-bootstrap CIs; 300 dpi) and
poster_table.png/.pdf (options ladder without WS; k95 with CIs). Rows that wait on teammate kernels (pooled + cut-off,
PatchCore) are drawn as marked placeholders until their results are in.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final/poster_v2"
K = "black"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
                     "axes.edgecolor": K, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
PANELS = [("Gope", "Gope"), ("USK", "USK"), ("j4ckdev (same photo)", "j4ckdev (same photo)"), ("WS", "WS (test scenes)")]
RUNGS = [("No fix, all 8 models", "Nothing"), ("Cut-off on 100 good beans, all 8 models", "Cut-off"),
         ("Pooled DINOv2-B + cut-off on 100 good beans", "Pooled\n+ cut-off"), ("PatchCore DINOv2-B, largest bank, cut-off on 50 good beans", "PatchCore"),
         ("Few-shot, 3 fine-tuned models", "25 + 25\nlabelled")]
TEAM = {"Pooled DINOv2-B + cut-off on 100 good beans", "PatchCore DINOv2-B, largest bank, cut-off on 50 good beans"}
N = {"Gope": "37 good, 255 defect", "USK": "858 good, 285 defect", "j4ckdev (same photo)": "28 good, 56 defect", "WS": "967 good, 694 defect"}


def figure(L):
    fig, axs = plt.subplots(1, 4, figsize=(16, 6.2), sharey=True)
    for ax, (scope, title) in zip(axs, PANELS):
        ax.axhline(90, color=K, lw=0.8, ls=(0, (4, 3)), zorder=1)
        for x, (row, lab) in enumerate(RUNGS):
            r = L[(L.row == row) & (L.scope == scope)].iloc[0]
            if r.status != "final":
                note = "not run: WS is a target only" if str(r.status).startswith("not run") else "placeholder: teammate run" if row in TEAM else "pending"
                ax.add_patch(plt.Rectangle((x - 0.34, 8), 0.68, 84, fill=False, ec=K, lw=0.8, ls=(0, (2, 2))))
                ax.text(x, 50, note, ha="center", va="center", fontsize=10, rotation=90)
                continue
            for dx, c, m, face in ((-0.17, "normal_recall", "o", K), (0.17, "defect_recall", "s", "white")):
                v, lo, hi = 100 * r[c], 100 * r[c + "_lo"], 100 * r[c + "_hi"]
                ax.errorbar(x + dx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=K, elinewidth=1.1, capsize=3, zorder=2)
                ax.scatter(x + dx, v, s=70, marker=m, facecolor=face, edgecolor=K, linewidth=1.4, zorder=3)
                ax.text(x + dx + (-0.07 if dx < 0 else 0.07), max(hi, v) + 2, f"{v:.0f}", ha="right" if dx < 0 else "left", va="bottom", fontsize=10)
        ax.set_xlim(-0.6, len(RUNGS) - 0.4)
        ax.set_ylim(0, 112)
        ax.set_xticks(range(len(RUNGS)), [lab for _, lab in RUNGS], fontsize=10)
        ax.tick_params(axis="y", labelsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{title}\n(test split: {N[scope]})", fontsize=12, loc="left")
    axs[0].set_ylabel("Share of target test beans (%)", fontsize=12)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color="none", markerfacecolor=K, markeredgecolor=K, markersize=9, label="Good beans kept"),
         Line2D([], [], marker="s", color="none", markerfacecolor="white", markeredgecolor=K, markersize=9, label="Defects found"),
         Line2D([], [], color=K, lw=0.8, ls=(0, (4, 3)), label="10% of good beans rejected")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.075))
    fig.text(0.5, 0.012, "Bars: 95% group-bootstrap intervals. Nothing and cut-off (rejects 10% of 100 good target beans): mean of 8 models, 2 or 3 sources, 3 seeds. "
             "Pooled: DINOv2-B trained on the other datasets (never WS), 3 seeds.\nPatchCore: DINOv2-B features, no source data, cut-off at the 95th percentile of 50 good beans. "
             "25 + 25: ResNet-50, Swin-T, DINOv2-B fine-tuned on 25 good and 25 defect target beans.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"fig_options_by_target.{e}", dpi=300)
    plt.close(fig)


def cell(r, c):
    return f"{100 * r[c]:.1f} [{100 * r[c + '_lo']:.1f}, {100 * r[c + '_hi']:.1f}]"


def table(L, KT):
    rows = [("Nothing", "No fix, all 8 models"), ("Nothing", "No fix, DINOv2-B fine-tuned"),
            ("Good beans only", "Cut-off on 100 good beans, all 8 models"), ("Good beans only", "Cut-off on 100 good beans, DINOv2-B fine-tuned"),
            ("Good beans only", "Pooled DINOv2-B + cut-off on 100 good beans"), ("Good beans only", "PatchCore DINOv2-B, largest bank, cut-off on 50 good beans"),
            ("25 + 25 labelled", "Few-shot, 3 fine-tuned models"), ("25 + 25 labelled", "Few-shot, DINOv2-B"),
            ("25 + 25 labelled", "Few-shot DINOv2-B + cut-off on 100 more good beans (A2)")]
    A = [["Option", "Method", "Good kept (%)", "Defects found (%)", "Balanced acc. (%)"]]
    for opt, row in rows:
        r = L[(L.row == row) & (L.scope == "without WS")].iloc[0]
        if r.status == "final":
            A.append([opt, row.replace("cut-off on 100 more good beans (A2)", "cut-off (A2)").replace("PatchCore DINOv2-B, largest bank, cut-off on 50 good beans", "PatchCore DINOv2-B (cut-off on 50 good beans)"), cell(r, "normal_recall"), cell(r, "defect_recall"), cell(r, "bal_acc")])
        else:
            A.append([opt, row, "PLACEHOLDER: teammate run" if row in TEAM else "pending", "", ""])
    B = [["Target", "Models", "Beans per class [95% CI]", "Cells reaching 95%"]]
    for t in ("gope", "usk_coffee", "j4ckdev_colombia"):
        for fam, nm in (("fine-tuned", "Fine-tuned (3)"), ("frozen", "Frozen + linear (3)")):
            r = KT[(KT.target == t) & (KT.models == fam)].iloc[0]
            B.append([{"gope": "Gope", "usk_coffee": "USK", "j4ckdev_colombia": "j4ckdev (same photo)"}[t], nm,
                      "pending" if pd.isna(r.k95_v2) else f"{r.k95_v2:g} [{r.k95_lo:g}, {r.k95_hi:g}]",
                      "pending" if pd.isna(r.cells_v2) else f"{r.reached_v2:g} of {r.cells_v2:g}"])
    fig = plt.figure(figsize=(12, 7.0))

    def draw(T, top, h, widths, title, note):
        fig.text(0.03, top + 0.035, title, fontsize=13, weight="bold")
        ax = fig.add_axes([0.03, top - h, 0.94, h])
        ax.axis("off")
        tb = ax.table(cellText=T[1:], colLabels=T[0], colWidths=widths, loc="upper left", cellLoc="left", colLoc="left")
        tb.auto_set_font_size(False)
        tb.set_fontsize(10)
        tb.scale(1, 1.45)
        for (i, j), c in tb.get_celld().items():
            c.set_edgecolor(K)
            c.set_linewidth(0.6 if i else 1.0)
            c.visible_edges = "B" if i else "TB"
            c.get_text().set_color(K)
            if i == 0:
                c.get_text().set_weight("bold")
            if "PLACEHOLDER" in c.get_text().get_text():
                c.get_text().set_style("italic")
        fig.canvas.draw()
        y0 = tb.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0
        fig.text(0.03, y0 - 0.02, note, fontsize=8.5, va="top")
        return y0

    y = draw(A, 0.90, 0.42, [0.15, 0.37, 0.16, 0.16, 0.16], "Options for a new site (USK, Gope, j4ckdev; target test splits)",
         "Mean over models, source datasets and seeds; [95% group-bootstrap interval]. Cut-off: rejects 10% of 100 good target train beans. "
         "j4ckdev is a same-photo test.\nPooled: DINOv2-B trained on the two other datasets (never WS), 3 seeds. PatchCore: no source data; largest bank of good "
         "target beans, cut-off at the 95th percentile\nof 50 held-out good beans, 10 draws." + ("\nPLACEHOLDER rows are filled from the teammates' runs (cs2-sf-lodo-s1..3, cs2-sf-patchcore)." if any("PLACEHOLDER" in a[2] for a in A) else ""))
    draw(B, y - 0.16, 0.26, [0.22, 0.22, 0.30, 0.20], "Labelled target beans per class to reach 95% of in-dataset accuracy (k95)",
         "Median over 2 source datasets x 3 models; [95% bootstrap interval over target test beans]. Gope test: 37 good and 255 defect beans.")
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"poster_table.{e}", dpi=300)
    plt.close(fig)


def main():
    L = pd.read_csv(OUT / "ladder_ci.csv")
    KT = pd.read_csv(OUT / "k95_v2.csv")
    figure(L)
    table(L, KT)
    print("poster figure and table written")


if __name__ == "__main__":
    main()
