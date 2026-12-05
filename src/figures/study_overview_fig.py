"""Study overview figure (Methods Fig. 1): how the data are prepared and which analysis answers which question.

Usage: python src/figures/study_overview_fig.py [original] [tasks]
Writes results/final/poster_v2/fig_study_overview.{png,pdf} (original) and fig_study_overview_tasks.{png,pdf}
(variant: a dataset x task table between label harmonisation and the two task lanes, showing that the creators'
labels decide which task a dataset serves and which split version each task uses). No model results are shown.
Numbers come from paper/thesis/generated/chapter3.tex (datasets, audit, protocols, RQ4).
"""
import pathlib

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final/poster_v2"
DARK = "#3b2414"
PREP, BIN, FINE, SNI = "#f3ece4", "#e6eef7", "#e8f3e6", "#fbe7a8"
EDGE = {PREP: "#7a4a1e", BIN: "#2f5d8a", FINE: "#3f7a3a", SNI: "#a77b00"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
SCALE = 1.0  # font scale; tasks() uses a larger one for print legibility


def box(ax, x, y, w, h, title, body, fill, title_size=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fill, ec=EDGE[fill], lw=1.6, zorder=2))
    ax.text(x + 0.012, y + h - 0.022, title, ha="left", va="top", fontsize=title_size * SCALE, weight="bold",
            color=DARK, zorder=3)
    ax.text(x + 0.012, y + h - (0.068 if SCALE == 1 else 0.062), body, ha="left", va="top", fontsize=10 * SCALE,
            color=DARK, linespacing=1.35, zorder=3)


def tag(ax, x, y, text):
    ax.text(x, y, text, ha="left", va="center", fontsize=9.5 * SCALE, color=DARK, zorder=4,
            bbox=dict(boxstyle="round,pad=0.35", fc=SNI, ec=EDGE[SNI], lw=1.2))


def arrow(ax, p, q, rad=0.0, color=DARK, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.6, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=2, shrinkB=2))


def main():
    fig = plt.figure(figsize=(15, 8.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.015, 0.975, "Study overview: from public images to the four research questions", fontsize=15,
            weight="bold", color=DARK, va="top")

    # Column 1: data preparation, top to bottom.
    ax.text(0.015, 0.915, "DATA PREPARATION", fontsize=10, weight="bold", color=EDGE[PREP])
    x0, w0, h0 = 0.015, 0.255, 0.165
    ys = [0.725, 0.525, 0.325, 0.07]
    box(ax, x0, ys[0], w0, h0, "1  Six public datasets",
        "USK-Coffee, Gope, WS green_beans, j4ckdev,\nGCB (SCA), Himawan: photos + creator labels\n"
        "+ Amadea lot photos (graded lots; RQ4 only)", PREP)
    box(ax, x0, ys[1], w0, h0, "2  Bean crops",
        "creator's box + 10% padding, made square,\npadded with border colour, 224 x 224 px\n"
        "37,766 crops; raw files never changed", PREP)
    box(ax, x0, ys[2], w0, h0, "3  Label harmonisation",
        "original label -> shared class -> binary\nnormal, peaberry | black, cherry, sour/brown,\n"
        "broken, other defect (priority if several)", PREP)
    box(ax, x0, ys[3], w0, 0.2, "4  Duplicate audit and splits",
        "earlier splits: first audit\n-> defect-type task, lot grading\n"
        "v2 splits: rotation-aware audit\n(Gope 74%, WS 85% duplicates)\n-> 34,509 crops; binary benchmark", PREP)
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(ax, (x0 + w0 / 2, a), (x0 + w0 / 2, b + (0.2 if b == ys[3] else h0)))
    tag(ax, 0.150, ys[2] - 0.022, "SNI: class names")

    # Lane bands.
    lx = 0.305
    for (y, h, fill, label) in [(0.505, 0.395, BIN, "TASK 1  BINARY: normal vs defect"),
                                (0.04, 0.43, FINE, "TASK 2  DEFECT TYPE")]:
        ax.add_patch(FancyBboxPatch((lx, y), 0.68, h, boxstyle="round,pad=0,rounding_size=0.015",
                                    fc=fill, ec="none", alpha=0.45, zorder=0))
        ax.text(lx + 0.01, y + h - 0.012, label, fontsize=10, weight="bold", color=EDGE[fill], va="top")

    # Task 1 lane.
    by, bh = 0.6, 0.22
    box(ax, 0.32, by, 0.19, bh, "Datasets",
        "sources: USK, Gope v2,\nj4ckdev\nWS: unseen target only\n(split by scene)", BIN)
    box(ax, 0.545, by, 0.2, bh, "Cross-dataset benchmark",
        "train on A, test on A and B\n8 backbones (CNN, Swin-T,\nDINOv2, CLIP)\n9 pairs x 3 seeds\nRQ1 drop, RQ3 backbones", BIN)
    box(ax, 0.78, 0.725, 0.195, 0.145, "Why does it drop?",
        "factor tests: background,\nresolution, label scheme", BIN, title_size=11)
    box(ax, 0.78, 0.53, 0.195, 0.175, "What can be done?",
        "few-shot k = 10-200 (RQ2),\ncut-off, pooled training,\nAdaBN, PatchCore, consistency", BIN,
        title_size=11)
    arrow(ax, (0.51, by + bh / 2), (0.545, by + bh / 2))
    arrow(ax, (0.745, by + bh / 2 + 0.04), (0.78, 0.797))
    arrow(ax, (0.745, by + bh / 2 - 0.04), (0.78, 0.618))

    # Task 2 lane.
    fy, fh = 0.15, 0.24
    box(ax, 0.32, fy, 0.19, fh, "Datasets",
        "Gope, GCB (SCA),\nHimawan, j4ckdev\n(earlier splits)", FINE)
    box(ax, 0.545, fy, 0.2, fh, "Defect-type benchmark",
        "same train-on-A, test-on-B grid\nscored on shared classes\n"
        "chance-corrected\nbalanced accuracy", FINE)
    box(ax, 0.78, fy, 0.195, fh, "Lot grading (RQ4)",
        "per-bean predictions\n-> lot defect value\n-> SNI grade 1-6\nconformal interval\n"
        "field check: Amadea lots", FINE, title_size=11)
    arrow(ax, (0.51, fy + fh / 2), (0.545, fy + fh / 2))
    arrow(ax, (0.745, fy + fh / 2), (0.78, fy + fh / 2))
    tag(ax, 0.785, fy - 0.04, "SNI: Table 7 values, Table 6 grades")

    # Splits feed the two lanes.
    xe, xm, yb, yf = x0 + w0 + 0.004, 0.288, 0.245, 0.20
    ax.plot([xe, xm, xm], [yb, yb, by + 0.06], color=EDGE[BIN], lw=1.6, zorder=1, solid_joinstyle="round")
    arrow(ax, (xm, by + 0.06), (0.32, by + 0.06), color=EDGE[BIN])
    arrow(ax, (xe, yf), (0.32, yf), color=EDGE[FINE])
    ax.text(xm + 0.005, 0.42, "v2 splits", rotation=90, ha="left", va="center", fontsize=9.5, color=EDGE[BIN], weight="bold")
    ax.text(0.295, yf + 0.012, "earlier", ha="center", fontsize=9, color=EDGE[FINE], weight="bold")

    ax.text(0.015, 0.012, "SNI 01-2907-2008 enters at the two yellow points only: it names the defect classes and "
            "gives the defect values and grade bands. Every training image and label comes from a public dataset.",
            fontsize=9.5, color=DARK, style="italic")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_study_overview.{ext}", dpi=200)
    print("wrote", OUT / "fig_study_overview.png")


def tasks():
    """Variant with a dataset x task table between the data-preparation column and the task lanes."""
    global SCALE
    SCALE = 1.22
    fig = plt.figure(figsize=(18, 9.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.012, 0.975, "Study overview: from public images to the four research questions", fontsize=19.5,
            weight="bold", color=DARK, va="top")

    # Column 1: data preparation.
    ax.text(0.012, 0.915, "DATA PREPARATION", fontsize=12.2, weight="bold", color=EDGE[PREP])
    x0, w0, h0 = 0.012, 0.215, 0.165
    ys = [0.725, 0.525, 0.325, 0.07]
    box(ax, x0, ys[0], w0, h0, "1  Six public datasets",
        "USK-Coffee, Gope, WS green_beans,\nj4ckdev, GCB (SCA), Himawan:\nphotos + creator labels\n"
        "+ Amadea lot photos (RQ4 only)", PREP)
    box(ax, x0, ys[1], w0, h0, "2  Bean crops",
        "creator's box + 10%, made square,\nborder-colour padding, 224 x 224 px\n37,766 crops; raw files unchanged",
        PREP)
    box(ax, x0, ys[2], w0, h0, "3  Label harmonisation",
        "each crop keeps 3 labels:\noriginal -> shared class -> binary\n(priority rule if several defects)", PREP)
    box(ax, x0, ys[3], w0, 0.2, "4  Duplicate audit and splits",
        "earlier splits: first audit\nv2 splits: rotation-aware audit\n(Gope 74%, WS 85% of test\n"
        "crops had a copy in train)\n-> 34,509 crops", PREP)
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(ax, (x0 + w0 / 2, a), (x0 + w0 / 2, b + (0.2 if b == ys[3] else h0)))
    tag(ax, 0.125, ys[2] - 0.022, "SNI: class names")

    # Hinge: dataset x task table.
    tx, tw, ty, th = 0.255, 0.25, 0.1, 0.77
    ax.add_patch(FancyBboxPatch((tx, ty), tw, th, boxstyle="round,pad=0.004,rounding_size=0.0", fc="white",
                                ec=EDGE[PREP], lw=1.8, zorder=2))
    ax.text(tx + 0.012, ty + th - 0.02, "3b  Which task each dataset serves", fontsize=14.6, weight="bold",
            color=DARK, va="top", zorder=3)
    ax.text(tx + 0.012, ty + th - 0.062, "decided by the creators' labels, not by us", fontsize=12.2, color=DARK,
            va="top", style="italic", zorder=3)
    cx = {"name": tx + 0.012, "bin": tx + 0.107, "fine": tx + 0.143, "why": tx + 0.165}
    hy = ty + th - 0.125
    ax.text(cx["bin"], hy, "Binary", ha="center", fontsize=12.2, weight="bold", color=EDGE[BIN], zorder=3)
    ax.text(cx["fine"], hy, "Defect\ntype", ha="center", va="bottom", fontsize=12.2, weight="bold",
            color=EDGE[FINE], zorder=3, linespacing=1.0)
    ax.text(cx["why"], hy, "why", fontsize=12.2, weight="bold", color=DARK, zorder=3)
    rows = [("USK-Coffee", "Y", "-", "defects not typed"),
            ("Gope", "Y", "Y", "normal + types"),
            ("j4ckdev", "Y", "Y", "normal + types"),
            ("WS green_beans", "T", "-", "defects not typed"),
            ("GCB (SCA)", "-", "Y", "no normal class"),
            ("Himawan", "-", "Y", "no normal class"),
            ("Amadea", "-", "-", "lot grades only")]
    ax.plot([tx + 0.008, tx + tw - 0.008], [hy - 0.012] * 2, color=EDGE[PREP], lw=1, zorder=3)
    for i, (name, b, f, why) in enumerate(rows):
        y = hy - 0.05 - i * 0.056
        if i % 2 == 0:
            ax.add_patch(FancyBboxPatch((tx + 0.006, y - 0.022), tw - 0.012, 0.046, boxstyle="square,pad=0",
                                        fc=PREP, ec="none", zorder=2.5))
        ax.text(cx["name"], y, name, va="center", fontsize=12.8, color=DARK, zorder=3,
                weight="bold" if b == "Y" and f == "Y" else "normal")
        for key, v, col in (("bin", b, EDGE[BIN]), ("fine", f, EDGE[FINE])):
            mark = {"Y": "\u2713", "T": "\u2713", "-": "\u2013"}[v]
            ax.text(cx[key], y, mark, ha="center", va="center", fontsize=18.3 if v != "-" else 13.4,
                    color=col if v != "-" else "#aaa", weight="bold", zorder=3)
            if v == "T":
                ax.text(cx[key] + 0.011, y - 0.001, "target\nonly", va="center", fontsize=8.5, color=col, zorder=3,
                        linespacing=0.9)
        ax.text(cx["why"], y, why, va="center", fontsize=11.6, color=DARK, zorder=3)
    ny = hy - 0.05 - len(rows) * 0.056 + 0.01
    ax.text(tx + 0.012, ny, "Gope and j4ckdev feed both tasks, but each task\nhas its own models and label column; no model\n"
            "is tested across tasks.", fontsize=11.6, color=DARK, va="top", zorder=3, linespacing=1.3)
    sy = ty + 0.115
    ax.plot([tx + 0.008, tx + tw - 0.008], [sy + 0.02] * 2, color=EDGE[PREP], lw=1, zorder=3)
    ax.text(tx + 0.012, sy, "Split version per task (from step 4)", fontsize=12.2, weight="bold", color=DARK,
            va="top", zorder=3)
    ax.text(tx + 0.012, sy - 0.035, "binary: v2 splits (Gope one crop per bean;\nWS split by scene, target only)",
            fontsize=11.6, color=EDGE[BIN], va="top", zorder=3, linespacing=1.3)
    ax.text(tx + 0.012, sy - 0.09, "defect type, lot grading: earlier splits", fontsize=11.6, color=EDGE[FINE],
            va="top", zorder=3)

    arrow(ax, (x0 + w0, ys[2] + h0 / 2), (tx, ys[2] + h0 / 2))
    ax.text((x0 + w0 + tx) / 2, ys[2] + h0 / 2 + 0.012, "labels", ha="center", fontsize=10.4, color=DARK)
    arrow(ax, (x0 + w0, ys[3] + 0.1), (tx, ys[3] + 0.1))
    ax.text((x0 + w0 + tx) / 2, ys[3] + 0.112, "splits", ha="center", fontsize=10.4, color=DARK)

    # Lanes.
    lx, lw_ = 0.54, 0.45
    for (y, h, fill, label) in [(0.505, 0.395, BIN, "TASK 1  BINARY  \u00b7  v2 splits"),
                                (0.04, 0.43, FINE, "TASK 2  DEFECT TYPE  \u00b7  earlier splits")]:
        ax.add_patch(FancyBboxPatch((lx, y), lw_, h, boxstyle="round,pad=0,rounding_size=0.0",
                                    fc=fill, ec="none", alpha=0.45, zorder=0))
        ax.text(lx + 0.01, y + h - 0.012, label, fontsize=12.2, weight="bold", color=EDGE[fill], va="top")

    bx, bw, rx, rw = 0.553, 0.2, 0.778, 0.205
    by, bh = 0.56, 0.27
    box(ax, bx, by, bw, bh, "Cross-dataset benchmark",
        "sources USK, Gope v2, j4ckdev;\nWS green_beans as target\ntrain on A, test on A and B\n"
        "8 backbones (CNN, Swin-T,\nDINOv2, CLIP); 9 pairs x 3 seeds\nRQ1 drop, RQ3 backbones", BIN)
    box(ax, rx, 0.725, rw, 0.145, "Why does it drop?", "factor tests: background,\nresolution, label scheme",
        BIN, title_size=11.5)
    box(ax, rx, 0.53, rw, 0.175, "What can be done?",
        "few-shot k = 10-200 (RQ2),\ncut-off, pooled training,\nAdaBN, PatchCore, consistency", BIN,
        title_size=11.5)
    arrow(ax, (bx + bw, by + bh / 2 + 0.04), (rx, 0.797))
    arrow(ax, (bx + bw, by + bh / 2 - 0.04), (rx, 0.618))

    fy, fh = 0.15, 0.25
    box(ax, bx, fy, bw, fh, "Defect-type benchmark",
        "Gope, GCB, Himawan, j4ckdev\ntrain on A, test on B\nscored on shared classes\n"
        "chance-corrected\nbalanced accuracy", FINE)
    box(ax, rx, fy, rw, fh, "Lot grading (RQ4)",
        "Gope and j4ckdev models\nper-bean predictions\n-> lot defect value -> SNI grade\n"
        "conformal interval\nfield check: Amadea lots", FINE, title_size=11.5)
    arrow(ax, (bx + bw, fy + fh / 2), (rx, fy + fh / 2))
    tag(ax, rx + 0.005, fy - 0.04, "SNI: Table 7 values, Table 6 grades")

    # Table -> lanes.
    arrow(ax, (tx + tw, by + bh / 2), (bx, by + bh / 2), color=EDGE[BIN])
    ax.text((tx + tw + bx) / 2, by + bh / 2 + 0.014, "binary", ha="center", fontsize=10.4, color=EDGE[BIN],
            weight="bold")
    arrow(ax, (tx + tw, fy + fh / 2), (bx, fy + fh / 2), color=EDGE[FINE])
    ax.text((tx + tw + bx) / 2, fy + fh / 2 + 0.014, "type", ha="center", fontsize=10.4, color=EDGE[FINE],
            weight="bold")

    ax.text(0.012, 0.012, "SNI 01-2907-2008 enters at the two yellow points only: it names the defect classes and "
            "gives the defect values and grade bands. Every training image and label comes from a public dataset.",
            fontsize=11.6, color=DARK, style="italic")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_study_overview_tasks.{ext}", dpi=200)
    print("wrote", OUT / "fig_study_overview_tasks.png")
    SCALE = 1.0


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["original", "tasks"]
    if "original" in todo:
        main()
    if "tasks" in todo:
        tasks()
