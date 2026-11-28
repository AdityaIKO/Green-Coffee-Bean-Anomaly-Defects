"""Figures of the per-class error analysis (results/error_analysis/, written by src/eval/error_analysis.py).

Usage: python src/figures/error_figures.py
Writes, in the style of make_figures.py (black text, no titles inside the plots):
  paper/figures/fig_confusion_pair.pdf/.png/.tif  confusion matrices of the best fine-tuned fine-grained model,
                                                  close pair next to distant pair (copies in results/error_analysis/)
  paper/figures/fig_defect_recall.pdf/.png/.tif   defect and normal recall, in-dataset vs unseen datasets, per model
  results/error_analysis/poster_confusion.png     one large matrix for the A1 poster (300 dpi, >= 3000 px wide)
"""
import pathlib
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/figures"))
import make_figures as mf  # noqa: E402

EA = ROOT / "results/error_analysis"
INK = "#000000"
CLASS = {"normal": "Normal", "peaberry": "Peaberry", "black": "Black", "cherry": "Dried cherry",
         "sour_brown": "Sour or brown", "broken": "Broken", "other_defect": "Other defect"}
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def pairs():
    """Close, distant and Gope pair from perclass_summary.md's rule (fine_pair_drops.csv)."""
    X = pd.read_csv(EA / "fine_pair_drops.csv")
    nong = X[(X.source != "gope") & (X.target != "gope")]
    close, far = nong.loc[nong["drop"].idxmin()], nong.loc[nong["drop"].idxmax()]
    gp = X[(X.source == "gope") | (X.target == "gope")].sort_values(["k", "n"], ascending=False).iloc[0]
    return close, far, gp


def best_ft():
    s = pd.read_csv(EA / "fine_model_choice.csv", index_col=0).iloc[:, 0]
    return s[[b for b in s.index if not b.endswith("_linear")]].idxmax()


def matrix(ax, bb, src, tgt, fs=7, labels=True):
    C = pd.read_csv(EA / f"confusion_{bb}_{src}-to-{tgt}.csv", index_col=0)
    names = [c[5:] for c in C.index]
    M = 100 * C.to_numpy()
    ax.imshow(M, vmin=0, vmax=100, cmap=CMAP)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=fs,
                    color="white" if M[i, j] > 55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(names)), [CLASS[c] for c in names], rotation=35, ha="right", fontsize=fs)
    ax.set_yticks(range(len(names)), [CLASS[c] for c in names], fontsize=fs)
    for s in ax.spines.values():
        s.set_visible(False)
    if labels:
        ax.set_xlabel("Predicted class", fontsize=fs + 0.5)
        ax.set_ylabel("True class", fontsize=fs + 0.5)
    return names


def fig_confusion_pair():
    bb = best_ft()
    close, far, _ = pairs()
    kc, kf = int(close.k), int(far.k)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [kc + 1.2, kf]})
    for ax, r, tag in zip(axes, (close, far), ("a", "b")):
        matrix(ax, bb, r.source, r.target)
        ax.set_title(f"({tag}) {mf.SHORT[r.source]} to {mf.SHORT[r.target]}", fontsize=7.5, loc="left", color=INK)
    fig.tight_layout()
    mf.save(fig, "fig_confusion_pair")
    for ext in ("pdf", "png"):
        shutil.copy(mf.OUT / f"fig_confusion_pair.{ext}", EA / f"fig_confusion_pair.{ext}")


def fig_defect_recall():
    """Defect recall (a) and normal recall (b), in-dataset vs unseen datasets, binary task."""
    S = pd.read_csv(EA / "binary_metrics_summary.csv").set_index("model").reindex(mf.ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(S))[::-1]
    for ax, key, lab, tag in zip(axes, ("defect_recall", "normal_recall"),
                                 ("Defect recall (%)", "Normal recall (%)"), ("a", "b")):
        for yi, (bb, r) in zip(y, S.iterrows()):
            c = mf.FAM[mf.NAMES[bb][1]]
            a, b = 100 * r[f"in_{key}"], 100 * r[f"cross_{key}"]
            ax.plot([b, a], [yi, yi], color=mf.GRID, lw=2, zorder=1)
            ax.scatter(a, yi, s=36, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            ax.scatter(b, yi, s=36, color="white", edgecolor=c, linewidth=1.8, zorder=3)
            ax.text(min(a, b) - 1.5, yi, f"{b - a:+.1f}", ha="right", va="center", fontsize=6.5, color=INK)
        ax.set_xlim(20, 100)
        ax.set_xlabel(lab)
        ax.set_title(f"({tag})", fontsize=7.5, loc="left", color=INK)
        ax.grid(axis="x", color=mf.GRID, lw=0.6)
    axes[0].set_yticks(y, [mf.NAMES[b][0] for b in S.index], fontsize=7)
    axes[1].scatter([], [], s=30, color="#6b6a63", label="in-dataset test split")
    axes[1].scatter([], [], s=30, color="white", edgecolor="#6b6a63", label="unseen datasets (mean of 12 pairs)")
    fig.tight_layout()
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    mf.save(fig, "fig_defect_recall")
    for ext in ("pdf", "png"):
        shutil.copy(mf.OUT / f"fig_defect_recall.{ext}", EA / f"fig_defect_recall.{ext}")


def poster_confusion():
    bb = best_ft()
    _, far, _ = pairs()
    fig, ax = plt.subplots(figsize=(11, 10))
    matrix(ax, bb, far.source, far.target, fs=22)
    ax.xaxis.label.set_size(24)
    ax.yaxis.label.set_size(24)
    fig.savefig(EA / "poster_confusion.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_confusion_pair()
    fig_defect_recall()
    poster_confusion()
    from PIL import Image
    print("poster px:", Image.open(EA / "poster_confusion.png").size)
