"""Further Methods figures and the experiment matrix (no model results).

Usage: python src/figures/methods_figs_extra.py [factors] [consistency] [backbones] [matrix]
Writes results/final/poster_v2/
  fig_factor_inputs.{png,pdf}        the factor-test inputs: bean only, background and outline, outer frame only,
                                     beans shrunk to 56/39/27 px, strong augmentation; a real WS bean for reference
  fig_consistency_views.{png,pdf}    training views of consistency conditions A, C/D and B (AugMix) and the nine
                                     test perturbations
  fig_backbone_setup.{png,pdf}       fine-tuned backbones vs frozen backbone + linear head
  tab_experiment_matrix.{md,tex,png} every experiment: task, splits, data, backbones, seeds, question
The image operations are the training code itself: functions are read from src/prep/bean_mask.py,
src/train/train_template.py (degrade_batch), src/train/consistency_template.py (augment_base, AugMix) and
src/train/make_shift_kernels.py (strong_aug), so the pictures show exactly what the models saw.
"""
import ast
import math
import pathlib
import random
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final/poster_v2"
sys.path.insert(0, str(ROOT / "src/prep"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bean_mask import background_only, bean_masked  # noqa: E402
from poster_labelling_figs import BROWN, DARK, LIGHT  # noqa: E402

BIN_C, FINE_C = "#2f5d8a", "#3f7a3a"
SIZE = 224
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


# ---------------------------------------------------------------- code taken from the training scripts
def _functions(path, names, source=None):
    src = source if source is not None else path.read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and (
        getattr(n, "name", None) in names or (isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in n.targets)))]
    return "\n\n".join(ast.get_source_segment(src, n) for n in keep)


def training_ops():
    import torchvision.transforms.v2.functional as TF
    ns = {"torch": torch, "F": F, "np": np, "math": math, "random": random, "TF": TF, "SIZE": SIZE}
    exec(_functions(ROOT / "src/train/train_template.py", {"degrade_batch"}), ns)
    exec(_functions(ROOT / "src/train/consistency_template.py",
                    {"augment_base", "_lvl", "_sample_level", "_op", "AM_OPS", "augmix_one", "AM_SEVERITY",
                     "AM_WIDTH", "AM_DEPTH", "AM_ALPHA", "AM_SEVERITY, AM_WIDTH, AM_DEPTH, AM_ALPHA"}), ns)
    if "AM_SEVERITY" not in ns:
        ns.update(AM_SEVERITY=3, AM_WIDTH=3, AM_DEPTH=-1, AM_ALPHA=1.0)
    kern = (ROOT / "src/train/make_shift_kernels.py").read_text()
    m = re.search(r"(def strong_aug\(x\):.*?)\n'''", kern, re.S)
    exec(m.group(1), ns)
    return ns


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def crop(ds, crop_id=None, label=None, seed=5):
    idx = pd.read_csv(ROOT / f"data/crops/index_{ds}.csv")
    row = idx[idx.crop_id == crop_id].iloc[0] if crop_id else idx[idx.orig_label == label].sample(
        1, random_state=seed).iloc[0]
    im = Image.open(ROOT / row.path).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1).float().div(255).unsqueeze(0)


def to_a(t):
    return (t.squeeze(0).clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def show(ax, img, title=None, color=DARK, size=10.5, k=1.0):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#bbb")
    if title:
        ax.set_title(title, fontsize=size * k, color=color, pad=4)


def group_header(fig, axes, text, color, k=1.0, dy=0.085):
    a, b = axes[0].get_position(), axes[-1].get_position()
    y = a.y1 + dy
    fig.add_artist(plt.Line2D([a.x0, b.x1], [y - 0.012] * 2, color=color, lw=2.5, transform=fig.transFigure))
    fig.text((a.x0 + b.x1) / 2, y, text, ha="center", va="bottom", fontsize=12 * k, weight="bold", color=color)


# ---------------------------------------------------------------- M-D factor-test inputs
def factors():
    ops = training_ops()
    torch.manual_seed(3)
    random.seed(3)
    beans = [("Gope\n(v2 factor tests)", crop("gope", label="black", seed=11)),
             ("USK-Coffee\n(earlier splits)", crop("usk_coffee", label="defect", seed=2))]
    cols = ["original", "bean only", "background\n+ outline", "outer frame\nonly (7%)", "bean 56 px", "bean 39 px",
            "bean 27 px", "strong aug.\nexample 1", "strong aug.\nexample 2"]
    fig, axes = plt.subplots(2, len(cols) + 1, figsize=(21, 5.6),
                             gridspec_kw=dict(width_ratios=[1] * len(cols) + [1], wspace=0.06, hspace=0.12))
    for r, (name, a) in enumerate(beans):
        t = to_t(a)
        border = a.copy()
        w = round(SIZE * 0.07)
        border[w:SIZE - w, w:SIZE - w] = 128
        imgs = [a, bean_masked(a), background_only(a), border]
        imgs += [to_a(ops["degrade_batch"](t, px)) for px in (56, 39, 27)]
        imgs += [to_a(ops["strong_aug"](ops["augment_base"](t.clone()))) for _ in range(2)]
        for c, img in enumerate(imgs):
            show(axes[r, c], img, cols[c] if r == 0 else None, k=1.3)
        axes[r, 0].set_ylabel(name, fontsize=14.3, color=BROWN, weight="bold", labelpad=8)
        axes[r, -1].axis("off")
    show(axes[0, -1], crop("ws_green_beans", label="Defect", seed=21), "real WS bean\n(~39 px, enlarged)",
         color=BIN_C, k=1.3)
    axes[1, -1].text(0.05, 0.95, "For comparison:\nthe low-resolution\ndomain the\nresolution test\nimitates.",
                     transform=axes[1, -1].transAxes, va="top", fontsize=13.0, color=DARK)
    fig.canvas.draw()
    group_header(fig, list(axes[0, 1:4]), "Bean or background?  (train + test)", BROWN, k=1.15, dy=0.14)
    group_header(fig, list(axes[0, 4:7]), "Resolution  (test; WS bean sizes)", BIN_C, k=1.15, dy=0.14)
    group_header(fig, list(axes[0, 7:9]), "Strong augmentation  (train)", FINE_C, k=1.15, dy=0.14)
    fig.suptitle("Factor tests: the inputs the models were trained and tested on", fontsize=22.1, weight="bold",
                 color=DARK, y=1.17)
    fig.text(0.5, -0.04,
             "Bean only: background set to mid-grey with the bean mask (the crop segmentation rule). Background + outline: "
             "the bean, dilated by 3 px, set to mid-grey.\nOuter frame only: everything inside the outer 16 px set to grey "
             "(no shape left). Resolution: shrunk so the bean spans 56/39/27 px, then scaled back bicubically.\nStrong "
             "augmentation (fine-tuned DINOv2-B): standard augmentation + saturation, per-channel gain, brightness, blur "
             "and, in 30% of batches, shrinking to a 27-56 px bean.\nModels: ResNet-50 and DINOv2-B, three seeds. Images "
             "made with the training code itself.",
             ha="center", va="top", fontsize=13.7, color=DARK, linespacing=1.4)
    save(fig, "fig_factor_inputs")


# ---------------------------------------------------------------- M-F consistency views and perturbations
def consistency():
    ops = training_ops()
    torch.manual_seed(7)
    np.random.seed(7)
    a = crop("usk_coffee", label="defect", seed=4)
    t = to_t(a)
    fig = plt.figure(figsize=(21, 7.4))
    gs = fig.add_gridspec(2, 10, height_ratios=[1, 1], hspace=0.42, wspace=0.07, top=0.74, bottom=0.08)

    base = ops["augment_base"](t.clone())
    row1 = [("A", "one augmented view", base, BROWN)]
    g, s = 1.1, 0.02
    row1 += [("C / D", "base", ops["augment_base"](t.clone()), BIN_C),
             ("C / D", f"gain {g}", ops["augment_base"]((t * g).clamp(0, 1)), BIN_C),
             ("C / D", f"noise σ {s}", ops["augment_base"]((t + torch.randn_like(t) * s).clamp(0, 1)), BIN_C)]
    am = [ops["augmix_one"](base[0]).unsqueeze(0) for _ in range(2)]
    row1 += [("B", "clean view", base, FINE_C), ("B", "AugMix view 1", am[0], FINE_C),
             ("B", "AugMix view 2", am[1], FINE_C)]
    axs = []
    for c, (cond, lab, img, col) in enumerate(row1):
        ax = fig.add_subplot(gs[0, c + (c >= 1) + (c >= 4)])
        show(ax, to_a(img), lab, color=col, size=12.5)
        axs.append(ax)
    fig.canvas.draw()
    group_header(fig, axs[0:1], "A  baseline", BROWN, k=1.2)
    group_header(fig, axs[1:4], "C  three views, mean CE     D  = C + JS term (weight 1)", BIN_C, k=1.2)
    group_header(fig, axs[4:7], "B  AugMix: CE on clean + JS term (weight 12)", FINE_C, k=1.2)

    pert = [("original", None, None), ("dark 0.8", "gain", 0.8), ("dark 0.6", "gain", 0.6),
            ("dark 0.4", "gain", 0.4), ("bright 1.2", "gain", 1.2), ("bright 1.4", "gain", 1.4),
            ("bright 1.6", "gain", 1.6), ("noise 0.02", "noise", 0.02), ("noise 0.05", "noise", 0.05),
            ("noise 0.10", "noise", 0.10)]
    g0 = torch.Generator().manual_seed(0)
    axs = []
    for c, (lab, kind, v) in enumerate(pert):
        x = t if kind is None else (t * v).clamp(0, 1) if kind == "gain" else \
            (t + torch.randn(t.shape, generator=g0) * v).clamp(0, 1)
        ax = fig.add_subplot(gs[1, c])
        show(ax, to_a(x), lab, size=12.5)
        axs.append(ax)
    fig.canvas.draw()
    group_header(fig, axs, "Robustness test: nine fixed perturbations of the USK-Coffee test images "
                           "(a flip = the predicted class changes)", DARK, k=1.2)
    fig.suptitle("Consistency study (ResNet-50 trained on USK-Coffee): training views and test perturbations",
                 fontsize=21.2, weight="bold", color=DARK, y=0.995)
    fig.text(0.5, 0.925, "Gain in C/D is drawn from {0.9, 1.1} and noise σ from {0.01, 0.02}, one per image; "
             "every view also gets the standard rotation, scale, shift,\nflip and brightness/contrast augmentation. "
             "AugMix: nine operations, severity 3, width 3, depth 1-3. Perturbations act on the [0, 1] image before "
             "normalisation. Images made with the training code itself.",
             ha="center", va="top", fontsize=13.1, color=DARK, linespacing=1.4)
    save(fig, "fig_consistency_views")


# ---------------------------------------------------------------- M-G backbone set-up
def backbones():
    fig = plt.figure(figsize=(17, 7.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    bean = crop("gope", label="black", seed=7)

    def rbox(x, y, w, h, fc, ec, text, size=14.3, weight="normal", ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.0", fc=fc, ec=ec,
                                    lw=1.6, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=DARK, weight=weight,
                linespacing=1.3)

    def arr(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16, color=DARK, lw=1.5))

    rows = [(0.56, "Fine-tuned (5 backbones)", "#f6d7b0", "#c46a12", "backbone\nALL weights trained",
             "linear head\n(trained)", "ResNet-50, EfficientNet-B0, Swin-T (ImageNet, supervised)\n"
             "DINOv2-S/14, DINOv2-B/14 (self-supervised)\n\n"
             "AdamW, wd 0.05, head lr 10x, cosine, 1 warm-up epoch\nclass-weighted CE, batch 32, <= 15 epochs,\n"
             "early stop on source-val macro F1 (patience 3)\nbase lr fixed before any run; never tuned on a target"),
            (0.13, "Frozen + linear (3 backbones)", "#e3e3e3", "#777", "backbone\nFROZEN\n(not trained)",
             "L2-normalised\nembedding ->\nlogistic regression", "DINOv2-S/14, DINOv2-B/14 (self-supervised)\n"
             "CLIP ViT-B/16 (image-text)\n\n"
             "logistic regression, balanced class weights\ninverse regularisation C chosen on source val\n"
             "(control on earlier splits: frozen ImageNet ResNet-50)")]
    for y, title, fc, ec, bb, head, notes in rows:
        ax.text(0.015, y + 0.33, title, fontsize=19.5, weight="bold", color=ec)
        iax = fig.add_axes([0.02, y, 0.11, 0.25])
        show(iax, bean)
        iax.set_xlabel("224 px crop", fontsize=13.0)
        arr(0.135, 0.165, y + 0.125)
        rbox(0.17, y + 0.02, 0.15, 0.21, fc, ec, bb, size=15.6, weight="bold", ls="--" if "FROZEN" in bb else "-")
        arr(0.322, 0.352, y + 0.125)
        rbox(0.357, y + 0.02, 0.13, 0.21, "#fff", ec, head, size=14.3)
        arr(0.49, 0.52, y + 0.125)
        rbox(0.525, y + 0.055, 0.08, 0.14, LIGHT, BROWN, "normal /\ndefect\nor defect\ntype", size=13.0)
        ax.text(0.635, y + 0.27, notes, fontsize=13.7, color=DARK, va="top", linespacing=1.4)
    ax.text(0.015, 0.95, "Two ways to use a pretrained backbone (RQ3: do foundation backbones transfer better?)",
            fontsize=22.1, weight="bold", color=DARK)
    ax.text(0.015, 0.035, "Both use the same 224 x 224 crops, splits and three seeds. Few-shot (RQ2): fine-tuned models "
            "are fine-tuned further on the k labelled target beans; frozen models refit only the head on them.",
            fontsize=13.7, color=DARK, style="italic")
    save(fig, "fig_backbone_setup")


# ---------------------------------------------------------------- M-E experiment matrix
MATRIX = [
    # experiment, question, task, splits, data, backbones, seeds / repeats
    ("Cross-dataset benchmark", "RQ1, RQ3", "binary", "v2",
     "sources USK, Gope v2, j4ckdev; targets the other two + WS (9 pairs)", "8 (5 fine-tuned, 3 frozen)", "3"),
    ("Cross-dataset benchmark", "RQ1, RQ3", "binary", "earlier",
     "4 sources incl. WS (12 pairs)", "8 + frozen ResNet-50 control", "3"),
    ("Defect-type benchmark", "RQ1, RQ3", "defect type", "earlier",
     "Gope, GCB, Himawan, j4ckdev (12 pairs); shared classes only", "8", "3"),
    ("Few-shot adaptation", "RQ2", "binary", "v2",
     "targets USK, Gope v2, j4ckdev (6 cells); k = 10-200 per class", "ResNet-50, Swin-T, DINOv2-B + 3 frozen", "3"),
    ("Few-shot adaptation", "RQ2", "binary + defect type", "earlier", "all pairs; k = 10-200 per class",
     "as above", "3"),
    ("Factor tests: background, frame", "why", "binary", "v2 (Gope source)",
     "bean only, background + outline, outer frame only", "ResNet-50, DINOv2-B", "3"),
    ("Factor tests: resolution", "why", "binary", "v2 (Gope source)",
     "test beans at 56/39/27 px; training with random size -> WS", "ResNet-50, DINOv2-B", "3"),
    ("Strong augmentation", "why", "binary", "v2 (Gope source)", "colour, blur, shrinking on top of standard",
     "DINOv2-B (fine-tuned)", "3"),
    ("Grad-CAM", "why", "binary", "earlier", "USK source; original and outer-frame images",
     "ResNet-50, DINOv2-B", "-"),
    ("Adaptation options", "what to do", "binary", "v2",
     "AdaBN, pooled (leave one out), cut-off, PatchCore, 25+25 labelled", "per option (see Methods)", "3 / 10 draws"),
    ("Consistency study", "what to do", "binary", "v2", "USK source; conditions A, B (AugMix), C, D; 9 perturbations",
     "ResNet-50", "3"),
    ("Lot grading", "RQ4", "defect type", "earlier",
     "Gope and j4ckdev sources; 1,800-bean lots; in-domain / shift / k = 10, 25, 50", "all 8", "3"),
    ("Field check", "RQ4", "defect type", "earlier", "Amadea photos with real lot grades (900 photos)",
     "frozen DINOv2-B, CLIP ViT-B/16", "-"),
]
HEAD = ["Experiment", "Question", "Task", "Splits", "Data", "Backbones", "Seeds"]


def matrix():
    md = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    md += ["| " + " | ".join(r) + " |" for r in MATRIX]
    (OUT / "tab_experiment_matrix.md").write_text(
        "<!-- Generated by src/figures/methods_figs_extra.py; facts from thesis Ch. 3 (Protocols, Factor tests,"
        " Adaptation options, RQ4). -->\n" + "\n".join(md) + "\n")
    esc = lambda s: s.replace("&", "\\&").replace("%", "\\%").replace("->", "$\\to$").replace("+", "+")
    tex = ["% Generated by src/figures/methods_figs_extra.py", "\\begin{table}[htbp]", "\\centering", "\\small",
           "\\caption{Experiments in this study: question answered, task, split version, data, backbones and seeds. "
           "\\emph{Earlier} splits come from the first duplicate audit; \\emph{v2} splits from the rotation-aware "
           "audit.}", "\\label{tab:experiments}", "\\resizebox{\\linewidth}{!}{%",
           "\\begin{tabular}{lllllll}", "\\toprule", " & ".join(HEAD) + " \\\\", "\\midrule"]
    tex += [" & ".join(esc(c) for c in r) + " \\\\" for r in MATRIX]
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (OUT / "tab_experiment_matrix.tex").write_text("\n".join(tex) + "\n")
    print("wrote", OUT / "tab_experiment_matrix.md", "and .tex")

    widths = [0.15, 0.065, 0.12, 0.09, 0.315, 0.19, 0.07]
    fig = plt.figure(figsize=(24, 1.3 + 0.6 * len(MATRIX)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    n = len(MATRIX) + 1
    h = 0.88 / n
    xs = np.cumsum([0.008] + widths[:-1])
    for j, t in enumerate(HEAD):
        ax.text(xs[j] + 0.004, 0.9, t, fontsize=14.4, weight="bold", color=DARK, va="center")
    ax.plot([0.008, 0.992], [0.9 - h / 2] * 2, color=BROWN, lw=1.5)
    for i, r in enumerate(MATRIX):
        y = 0.9 - (i + 1) * h
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.008, y - h / 2), 0.984, h, color=LIGHT, zorder=0))
        for j, t in enumerate(r):
            col = DARK
            if j == 2:
                col = BIN_C if t == "binary" else FINE_C if t == "defect type" else BROWN
            if j == 3:
                col = "#b8322a" if t.startswith("v2") else "#666"
            ax.text(xs[j] + 0.004, y, t, fontsize=12.6, color=col, va="center",
                    weight="bold" if j in (0, 2) else "normal")
    ax.text(0.008, 0.985, "Experiment matrix: what was run, on which task and split, to answer which question",
            fontsize=19.2, weight="bold", color=DARK, va="top")
    ax.text(0.008, 0.015, "Earlier splits = first audit; v2 = rotation-aware audit (Gope one crop per bean, WS by "
            "scene and target only). 8 backbones = ResNet-50, EfficientNet-B0, Swin-T, DINOv2-S/B fine-tuned; "
            "DINOv2-S/B, CLIP ViT-B/16 frozen + linear.", fontsize=12.0, color=DARK, style="italic")
    save(fig, "tab_experiment_matrix")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["factors", "consistency", "backbones", "matrix"]:
        globals()[name]()
