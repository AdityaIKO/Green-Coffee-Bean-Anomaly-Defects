"""Paper figures from results/ (every number read from a results file).

Usage: python src/figures/make_figures.py
Writes paper/figures/fig_*.pdf and .png. Colours: one per backbone family (validated categorical palette,
light surface); every mark is also labelled by name, so colour never carries identity alone.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/figures"
SURF, INK, MUTED, GRID = "#fcfcfb", "#22221f", "#6b6a63", "#e6e5e0"
FAM = {"CNN": "#2a78d6", "Swin-T": "#eb6834", "DINOv2 fine-tuned": "#1baf7a", "Frozen + linear": "#eda100"}
NAMES = {"resnet50": ("ResNet-50", "CNN"), "efficientnet_b0": ("EfficientNet-B0", "CNN"), "swin_t": ("Swin-T", "Swin-T"),
         "dinov2_s14": ("DINOv2-S", "DINOv2 fine-tuned"), "dinov2_b14": ("DINOv2-B", "DINOv2 fine-tuned"),
         "dinov2_s14_linear": ("DINOv2-S probe", "Frozen + linear"), "dinov2_b14_linear": ("DINOv2-B probe", "Frozen + linear"),
         "clip_b16_linear": ("CLIP B/16 probe", "Frozen + linear")}
ORDER = list(NAMES)
SHORT = {"usk_coffee": "USK", "gope": "Gope", "ws_green_beans": "WS", "j4ckdev_colombia": "j4ckdev",
         "gcb_sca": "GCB", "himawan_sni": "Himawan"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.tif", dpi=400, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def fig_drop():
    """In-dataset vs cross-dataset balanced accuracy, all datasets and without WS (3-seed means)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, tag, title in zip(axes, ("all", "no_ws"), ("All four datasets", "Without WS")):
        D = pd.read_csv(ROOT / f"results/cross/binary_drop_{tag}.csv").set_index("backbone").reindex(ORDER).dropna(how="all")
        y = np.arange(len(D))[::-1]
        for yi, (bb, r) in zip(y, D.iterrows()):
            c = FAM[NAMES[bb][1]]
            ax.plot([100 * r.cross_bal_acc, 100 * r.in_bal_acc], [yi, yi], color=GRID, lw=2, zorder=1)
            ax.scatter(100 * r.in_bal_acc, yi, s=36, color=c, edgecolor=SURF, linewidth=1.5, zorder=3, marker="o")
            ax.scatter(100 * r.cross_bal_acc, yi, s=36, color=SURF, edgecolor=c, linewidth=1.8, zorder=3, marker="o")
            ax.text(100 * r.cross_bal_acc - 1.2, yi, f"-{100 * r.drop_bal_acc:.1f}", ha="right", va="center", color=MUTED, fontsize=7)
        ax.set_yticks(y, [NAMES[b][0] for b in D.index])
        ax.set_xlim(45, 100)
        ax.axvline(50, color=MUTED, lw=0.8, ls=":")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlabel("Balanced accuracy (%)")
        ax.grid(axis="x", color=GRID, lw=0.6)
    for ax in axes:
        ax.text(50.6, -0.75, "chance", color=MUTED, fontsize=6)
    axes[1].scatter([], [], s=30, color=MUTED, label="in-dataset test split (filled)")
    axes[1].scatter([], [], s=30, color=SURF, edgecolor=MUTED, label="unseen datasets, mean (open)")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=2, loc="lower center",
               bbox_to_anchor=(0.55, -0.1))
    save(fig, "fig_drop_binary")


def fig_matrix():
    """Source x target balanced accuracy, binary task, 3-seed mean with 95% CI width, four backbones."""
    CI = pd.read_csv(ROOT / "results/cross/binary_cells_ci.csv")
    sets = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
    show = ["resnet50", "swin_t", "dinov2_b14", "dinov2_b14_linear"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
    for ax, bb in zip(axes, show):
        M = np.full((4, 4), np.nan)
        for _, r in CI[CI.backbone == bb].iterrows():
            M[sets.index(r.source), sets.index(r.target)] = 100 * r.bal_acc
        ax.imshow(M, vmin=50, vmax=100, cmap=cmap)
        for i in range(4):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color=SURF if M[i, j] > 80 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(4), [SHORT[s] for s in sets], rotation=45, fontsize=6.5)
        ax.set_yticks(range(4), [SHORT[s] for s in sets] if bb == show[0] else [""] * 4, fontsize=6.5)
        ax.set_title(NAMES[bb][0], fontsize=7.5, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Trained on")
    fig.text(0.5, -0.08, "Tested on (diagonal: in-dataset test split; colour from 50% = chance to 100%)", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_matrix_binary")


def fig_background():
    """Factor tests: in-dataset and cross-dataset balanced accuracy per input variant (3 seeds)."""
    S = pd.read_csv(ROOT / "results/factor/background_summary.csv")
    variants = [("none", "original"), ("masked", "bean only"), ("bgonly", "background + outline"), ("border", "outer frame only")]
    srcs = ["usk_coffee", "j4ckdev_colombia", "gope", "ws_green_beans"]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.6), sharey=True)
    for col, src in enumerate(srcs):
        for row, (metric, lab) in enumerate((("in", "in-dataset"), ("cross", "unseen datasets"))):
            ax = axes[row, col]
            for k, bb in enumerate(("resnet50", "dinov2_b14")):
                c = FAM[NAMES[bb][1]]
                xs, ys, es = [], [], []
                for i, (v, _) in enumerate(variants):
                    r = S[(S.backbone == bb) & (S.source == src) & (S.variant == v)]
                    if len(r):
                        xs.append(i + (k - 0.5) * 0.3)
                        ys.append(100 * r[f"{metric}_mean"].iloc[0])
                        es.append(100 * (r[f"{metric}_sd"].iloc[0] if not np.isnan(r[f"{metric}_sd"].iloc[0]) else 0))
                ax.bar(xs, [y - 40 for y in ys], bottom=40, width=0.28, color=c, label=NAMES[bb][0] if (row, col) == (0, 0) else None)
                ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
            ax.axhline(50, color=MUTED, lw=0.8, ls=":")
            ax.set_ylim(40, 100)
            ax.set_xticks(range(4), [l for _, l in variants] if row == 1 else [""] * 4, rotation=40, ha="right", fontsize=6.5)
            if row == 0:
                ax.set_title(f"Trained on {SHORT[src]}", fontsize=7.5, loc="left")
            if col == 0:
                ax.set_ylabel(f"{lab}\nbalanced acc. (%)")
            ax.grid(axis="y", color=GRID, lw=0.6)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.04))
    for row in (0, 1):
        axes[row, 3].text(3, 45, "not run", rotation=90, ha="center", va="bottom", fontsize=6, color=MUTED)
    save(fig, "fig_factor_background")


def fig_resolution():
    T = pd.read_csv(ROOT / "results/factor/degrade_test_summary.csv")
    T["level"] = T.level.astype(str)
    lv = ["clean", "56", "39", "27"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for bb in ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14"]:
        r = T[(T.backbone == bb) & (T.role == "in_dataset_test")].set_index("level").reindex(lv)
        c = FAM[NAMES[bb][1]]
        ls = "--" if bb in ("efficientnet_b0", "dinov2_s14") else "-"
        ax.plot(range(4), 100 * r.bal_acc, color=c, lw=2, ls=ls, marker="o", ms=4)
        ax.text(3.08, 100 * r.bal_acc.iloc[-1], NAMES[bb][0], fontsize=6.5, va="center", color=INK)
    ax.set_xticks(range(4), ["original", "56 px", "39 px\n(WS median)", "27 px"])
    ax.set_xlim(-0.2, 4.0)
    ax.set_ylabel("In-dataset balanced acc. (%)")
    ax.set_xlabel("Bean size after shrinking")
    ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig_factor_resolution")


def fig_fewshot():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, task, ylab in zip(axes, ("binary", "fine"), ("Balanced accuracy (%)", "Chance-corrected balanced acc. (%)")):
        f = ROOT / f"results/fewshot/curve_{task}.csv"
        if not f.exists():
            continue
        C = pd.read_csv(f)
        ks = [0, 10, 25, 50, 100, 200]
        for bb in [b for b in ORDER if b in set(C.backbone)]:
            r = C[C.backbone == bb].set_index("k").reindex(ks)
            c = FAM[NAMES[bb][1]]
            ls = "--" if bb in ("efficientnet_b0", "dinov2_s14", "dinov2_s14_linear") else ":" if bb == "clip_b16_linear" else "-"
            ax.plot(range(len(ks)), 100 * r.score, color=c, lw=2, ls=ls, marker="o", ms=3.5, label=NAMES[bb][0])
        ax.legend(fontsize=6, frameon=False, loc="lower right", handlelength=2.6)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_xlim(-0.2, 5.2)
        ax.set_xlabel("Labelled target beans per class")
        ax.set_ylabel(ylab)
        ax.set_title("Binary (normal vs defect)" if task == "binary" else "Defect types (shared classes)", fontsize=8, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig_fewshot")


def fig_conformal():
    S = pd.read_csv(ROOT / "results/conformal/batch_grading_summary.csv")
    labels = [("in_domain", 0, "in-domain"), ("cross_source_calibrated", 0, "new dataset,\nsource calibration"),
              ("cross_recalibrated", 10, "recalibrated\nk=10"), ("cross_recalibrated", 25, "k=25"),
              ("cross_recalibrated", 50, "k=50")]
    show = ["resnet50", "swin_t", "dinov2_b14", "dinov2_b14_linear"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.18
    for j, bb in enumerate(show):
        ys = []
        for s, k, _ in labels:
            r = S[(S.backbone == bb) & (S.setting == s) & (S.k == k)]
            ys.append(100 * r.coverage.iloc[0] if len(r) else np.nan)
        xs = np.arange(len(labels)) + (j - 1.5) * w
        ax.bar(xs, ys, width=w * 0.9, color=FAM[NAMES[bb][1]], label=NAMES[bb][0],
               hatch="///" if bb == "dinov2_b14_linear" else None, edgecolor=SURF)
        for x, y in zip(xs, ys):
            if y < 3:
                ax.text(x, 1, f"{y:.0f}", ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.axhline(90, color=INK, lw=0.9, ls="--")
    ax.text(len(labels) - 0.45, 91.5, "target 90%", fontsize=6.5, ha="right")
    ax.set_xticks(range(len(labels)), [l for _, _, l in labels], fontsize=7)
    ax.set_ylabel("Coverage of the lot's\nSNI defect value (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "fig_conformal")


def fig_amadea():
    """Field check: predicted defect share per photo by real lot grade (frozen DINOv2-B probe)."""
    f = ROOT / "results/conformal/amadea_photos.csv"
    if not f.exists():
        return
    P = pd.read_csv(f)
    grades = ["specialty", "premium", "exchange", "below", "off"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, col, lab, c in ((axes[0], "share_dinov2_b14", "Predicted defect share (DINOv2-B probe)", FAM["Frozen + linear"]),
                            (axes[1], "boxes", "Annotated defect beans per photo", MUTED)):
        if col not in P:
            continue
        data = [P[P.grade == g][col].to_numpy() * (100 if col.startswith("share") else 1) for g in grades]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": INK, "lw": 1.5})
        for b in bp["boxes"]:
            b.set(facecolor=c, edgecolor=SURF, alpha=0.9)
        ax.set_xticks(range(1, 6), grades, rotation=20, fontsize=7)
        ax.set_ylabel(lab + (" (%)" if col.startswith("share") else ""), fontsize=7)
        ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig_amadea")


def fig_gradcam():
    import shutil
    for src in (ROOT / "results/runs/cs-gradcam/figures").glob("gradcam_*.png"):
        shutil.copy(src, OUT / f"fig_{src.name}")


if __name__ == "__main__":
    for f in (fig_drop, fig_matrix, fig_background, fig_resolution, fig_fewshot, fig_conformal, fig_amadea, fig_gradcam):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # one missing input must not stop the other figures
            print("FAILED", f.__name__, repr(e))
