"""Figure of the false-alarm fixes (results/shift_fixes/summary_methods.csv, written by src/eval/shift_fixes.py).

Usage: python src/figures/shift_fixes_figure.py
Writes results/shift_fixes/fig_shift_fixes.pdf/.png (paper style: black text, no titles) and
results/shift_fixes/poster_shift_fixes.png (300 dpi, >= 3000 px wide). Normal recall against defect recall, one
numbered point per method (95% group-bootstrap CIs as thin bars), the in-dataset point, and the line where 10% of
good beans are rejected. Colour gives what the method needs from the target; every point is also numbered and named
in the key, so colour never carries identity alone.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/figures"))
import make_figures as mf  # noqa: E402

SF = ROOT / "results/shift_fixes"
INK = "#000000"
GROUP = {"Reference": ("#22221f", "Reference"),
         "Needs nothing from the target": ("#2a78d6", "Needs nothing from the target"),
         "Needs unlabelled target beans": ("#eda100", "Needs unlabelled target beans"),
         "Needs normal target beans": ("#1baf7a", "Needs normal target beans only"),
         "Needs labelled target beans": ("#eb6834", "Needs labelled target beans")}
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def others(M, i):
    """Positions of all points except point i (labels must not land on any of them)."""
    return [(100 * r.normal_recall, 100 * r.defect_recall) for j, r in M.iterrows() if j != i]


def draw(fig, ax, kx, M, fs):
    ax.axvline(90, color=mf.MUTED, lw=0.8, ls="--", zorder=1)
    ax.text(89.2, 21.5, "10% of good\nbeans rejected", fontsize=fs - 1, color=INK, va="bottom", ha="right")
    placed, labels = [], []
    for i, r in M.iterrows():
        col = GROUP[r.group][0]
        x, y = 100 * r.normal_recall, 100 * r.defect_recall
        ax.errorbar(x, y, xerr=[[x - 100 * r.normal_recall_lo], [100 * r.normal_recall_hi - x]],
                    yerr=[[y - 100 * r.defect_recall_lo], [100 * r.defect_recall_hi - y]],
                    fmt="none", ecolor=col, elinewidth=0.6, alpha=0.6, zorder=2)
        star = r.label.startswith("In-dataset")
        ax.scatter(x, y, s=1.6 * fs ** 2 * (2.2 if star else 1), marker="*" if star else "o",
                   color=col if not star else INK, edgecolor="white", linewidth=1.0, zorder=6 if star else 3)
        if star:
            placed.append((x, y))
        else:
            near = any(abs(x - px) < 2.2 and abs(y - py) < 2.2 for px, py in placed + others(M, i))
            if near:  # overlapping point: number beside it, at the first free spot
                cands = [(4, -4), (4, 4), (-4, 4), (-4, -4), (6, 0), (-6, 0), (0, -6), (0, 6), (7, -7), (7, 7)]
                busy = placed + labels + others(M, i)
                dx, dy = next(((cx, cy) for cx, cy in cands
                               if all(abs(x + cx - bx) > 2.6 or abs(y + cy - by) > 2.6 for bx, by in busy)), cands[0])
                labels.append((x + dx, y + dy))
                ax.annotate(str(i + 1), (x, y), xytext=(x + dx, y + dy), fontsize=fs - 2, color=INK,
                            ha="center", va="center", zorder=4, fontweight="bold",
                            arrowprops={"arrowstyle": "-", "color": mf.MUTED, "lw": 0.6})
            else:
                ax.text(x, y, str(i + 1), fontsize=fs - 2.5, color="white", ha="center", va="center", zorder=4,
                        fontweight="bold")
            placed.append((x, y))
    ax.set_xlim(20, 100)
    ax.set_ylim(20, 102)
    ax.set_xlabel("Normal recall on the target test split (%)", fontsize=fs)
    ax.set_ylabel("Defect recall on the target test split (%)", fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    ax.grid(color=mf.GRID, lw=0.5)
    ax.set_axisbelow(True)
    # key
    kx.axis("off")
    yk, last = 1.0, None
    step = 1.0 / (len(M) + M.group.nunique() + 1)
    for i, r in M.iterrows():
        if r.group != last:
            kx.text(0, yk, GROUP[r.group][1], fontsize=fs - 1, color=GROUP[r.group][0], fontweight="bold",
                    transform=kx.transAxes, va="top")
            yk -= step
            last = r.group
        tag = "*" if r.label.startswith("In-dataset") else str(i + 1)
        kx.text(0.02, yk, f"{tag}  {r.label}", fontsize=fs - 1.5, color=INK, transform=kx.transAxes, va="top")
        yk -= step


def main():
    M = pd.read_csv(SF / "summary_methods.csv")
    fig, (ax, kx) = plt.subplots(1, 2, figsize=(7.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor(mf.SURF)
    ax.set_facecolor(mf.SURF)
    draw(fig, ax, kx, M, 8)
    fig.tight_layout()
    fig.savefig(SF / "fig_shift_fixes.pdf", bbox_inches="tight")
    fig.savefig(SF / "fig_shift_fixes.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    fig, (ax, kx) = plt.subplots(1, 2, figsize=(14, 7.6), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    draw(fig, ax, kx, M, 15)
    fig.tight_layout()
    fig.savefig(SF / "poster_shift_fixes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
