"""Methods figures that come before any result.

Usage: python src/figures/methods_figs.py [gallery] [audit] [grading]
Writes results/final/poster_v2/
  fig_dataset_gallery.{png,pdf}   one stored image and two crops per dataset, with format and bean size
  fig_audit_example.{png,pdf}     one Gope bean whose rotated copies sit in train, val and test of the published
                                  split; three consecutive WS video frames split across train, val and test
  fig_grading_pipeline.{png,pdf}  RQ4: bean -> softmax -> expected SNI value -> 1,800-bean lot -> conformal
                                  interval -> set of SNI grades (illustrative numbers, marked as such)
Facts: data/crops/index_*.csv, paper/thesis/generated/chapter3.tex and chapter4.tex (tab:v2-leak),
results/final/resplit/audit/frames_ws_green_beans.csv, src/conformal/batch_grading.py.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from poster_labelling_figs import BROWN, DARK, LIGHT, coco  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final/poster_v2"
RAW = ROOT / "data/raw"
SPLIT_COL = {"train": "#2f5d8a", "valid": "#d08a1e", "val": "#d08a1e", "test": "#b8322a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def index(ds):
    return pd.read_csv(ROOT / f"data/crops/index_{ds}.csv")


def crop_of(ds, label, seed=4):
    idx = index(ds)
    row = idx[idx.orig_label == label].sample(1, random_state=seed).iloc[0]
    return Image.open(ROOT / row.path).convert("RGB")


def draw_boxes(ax, anns, color="#ffd23f", lw=0.8):
    for (x, y, w, h), _ in anns:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=lw))


def square(img, anns):
    """Centre square crop for display; boxes shifted to match."""
    s = min(img.size)
    x0, y0 = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((x0, y0, x0 + s, y0 + s)), [((x - x0, y - y0, w, h), c) for (x, y, w, h), c in anns
                                                 if x >= x0 and y >= y0 and x + w <= x0 + s and y + h <= y0 + s]


# ---------------------------------------------------------------- dataset gallery
GALLERY = [
    # name, task, stored-image loader, (label A, label B), facts
    ("USK-Coffee", "binary", lambda: (Image.open(RAW / "usk_coffee/test/defect/1600.jpg").convert("RGB"), []),
     "usk_coffee", ("premium", "defect"),
     "one bean per image\n8,000 images\nbean ~157 px\nnormal, peaberry,\ndefect (type not given)"),
    ("Gope", "binary + type", lambda: coco("gope_coffeebean", "b04263_png.rf.d7de88930a73a876b2286a7192fa770d.jpg"),
     "gope", ("good", "black"),
     "one bean per image\n5,295 images (published)\nbean ~415 px\nnormal, peaberry +\n4 defect types"),
    ("WS green_beans", "binary (target only)",
     lambda: coco("ws_green_beans", "frame_0430_idx2150_jpg.rf.6011f06db59bb696ed6f4ecd1abe485c.jpg"),
     "ws_green_beans", ("Arabica_Specialty", "Defect"),
     "video frames, boxes\n406 frames, 18,223 beans\nbean ~39 px (27-56)\nnormal vs defect"),
    ("j4ckdev", "binary + type", lambda: (Image.open(RAW / "j4ckdev_colombia/Normales.jpg").convert("RGB"), []),
     "j4ckdev_colombia", ("Normales", "Negros"),
     "one photo per class,\nno boxes: 11 photos,\n582 beans segmented by us\nbean ~143 px"),
    ("GCB (SCA)", "type", lambda: (Image.open(RAW / "gcb_sca/train/Fade/02Rv60vrxBDNH5C4Gxje_Fade_02.jpg").convert("RGB"), []),
     "gcb_sca", ("Full Black", "Dry Cherry"),
     "one bean per image\n966 images\nbean ~221 px\ndefect types only\n(no normal class)"),
    ("Himawan", "type", lambda: coco("himawan_sni", "DSC01143_JPG.rf.6bd2bdefe3839586773d348394e76b8d.jpg"),
     "himawan_sni", ("kopi-gelondong", "biji cokelat"),
     "bean heaps, only defect\nbeans boxed (centre shown)\n560 photos, 4,700 beans\nbean ~191 px\ncherry and brown only"),
]


def gallery():
    n = len(GALLERY)
    fig = plt.figure(figsize=(19, 12.2))
    gs = fig.add_gridspec(4, n, height_ratios=[1.25, 1, 1, 0.8], hspace=0.22, wspace=0.08,
                          top=0.84, bottom=0.04, left=0.06, right=0.995)
    for c, (name, task, load, ds, labs, facts) in enumerate(GALLERY):
        img, anns = square(*load())
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(img)
        draw_boxes(ax, anns, lw=0.7 if len(anns) > 20 else 1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{name}\n", fontsize=17.5, weight="bold", color=DARK, pad=2)
        ax.text(0.5, 1.02, f"task: {task}", transform=ax.transAxes, ha="center", va="bottom", fontsize=13.1,
                color=BROWN)
        for r, lab in enumerate(labs, start=1):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(crop_of(ds, lab))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"“{lab}”", fontsize=13.1, labelpad=3)
        ax = fig.add_subplot(gs[3, c])
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0.02), 1, 0.96, transform=ax.transAxes, fc=LIGHT, ec="#cbb9a6"))
        ax.text(0.06, 0.9, facts, transform=ax.transAxes, ha="left", va="top", fontsize=13.1, color=DARK,
                linespacing=1.4)
    for r, lab in enumerate(["as stored\n(boxes: creator's)", "crop, 224 px", "crop, 224 px", "format"]):
        fig.text(0.052, [0.72, 0.485, 0.27, 0.105][r], lab, ha="right", va="center", fontsize=13.8, color=BROWN,
                 weight="bold")
    fig.suptitle("The six public datasets: what each one looks like before and after cropping", fontsize=23.8,
                 weight="bold", color=DARK, y=1.0)
    fig.text(0.5, 0.925,
             "Each dataset was photographed with its own camera, background, lighting and bean size, so a model trained "
             "on one sees a different picture in the others (the dataset shift).\nAll crops are scaled to 224 x 224 px: a "
             "WS bean is enlarged about 6 times from ~39 px, a Gope bean shrunk about 2 times.\nBean size = median of the "
             "longer side of the box, in px. Labels are the creators'.",
             ha="center", va="center", fontsize=14.4, color=DARK)
    save(fig, "fig_dataset_gallery")


# ---------------------------------------------------------------- duplicate audit
def framed(ax, img, split, title):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(SPLIT_COL[split])
        s.set_linewidth(5)
    ax.set_title(title, fontsize=13.8, color=SPLIT_COL[split], weight="bold", pad=4)


def audit():
    fig = plt.figure(figsize=(19, 10.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.45], hspace=0.2, top=0.86, bottom=0.03, left=0.02, right=0.98)

    # (a) Gope: one bean, eight copies.
    g = index("gope")
    g = g[g.source_image.str.contains("/b04263")].copy()
    g["variant"] = g.source_image.str.extract(r"b04263_?_?([a-z0-9\-]*)_png")[0].replace("", "original")
    order = {"train": 0, "valid": 1, "test": 2}
    g = g.sort_values("published_split", key=lambda s: s.map(order))
    sub = gs[0].subgridspec(1, len(g) + 1, width_ratios=[1] * len(g) + [2.6], wspace=0.08)
    for i, (_, r) in enumerate(g.iterrows()):
        ax = fig.add_subplot(sub[0, i])
        split = {"valid": "val"}.get(r.published_split, r.published_split)
        framed(ax, Image.open(ROOT / r.path).convert("RGB"), r.published_split, f"{split}\n{r.variant}")
    ax = fig.add_subplot(sub[0, -1])
    ax.axis("off")
    ax.text(0.02, 0.98,
            "Published Gope split: the creator's rotated and\nflipped copies of one bean were split at random,\n"
            "so the model is tested on beans it trained on.\n\n"
            "533 of 721 test defects had a copy in train.\n\n"
            "v2: every copy of a bean is one group that a split\nnever divides; one crop is kept per defect bean\n"
            "(5,295 -> 2,038 crops). Test defects with a copy\nin train: 0 of 255.",
            transform=ax.transAxes, va="top", fontsize=14.4, color=DARK, linespacing=1.35)
    fig.text(0.02, 0.895, "(a)  Gope: one sour bean (b04263), eight copies", fontsize=18.8, weight="bold", color=DARK)

    # (b) WS: three consecutive video frames.
    frames = [("frame_0431_idx2155_jpg.rf.90917f1c23e6720a8e63d048c7e43ae8.jpg", "train", "frame 431"),
              ("frame_0432_idx2160_jpg.rf.1afe30ccddd26df46babbc07e35bcff8.jpg", "valid", "frame 432"),
              ("frame_0430_idx2150_jpg.rf.6011f06db59bb696ed6f4ecd1abe485c.jpg", "test", "frame 430")]
    sub = gs[1].subgridspec(2, 4, width_ratios=[1, 1, 1, 1.25], height_ratios=[1, 0.62], wspace=0.08, hspace=0.12)
    zoom = (150, 150, 330, 300)
    for i, (f, split, title) in enumerate(frames):
        img, anns = coco("ws_green_beans", f)
        ax = fig.add_subplot(sub[0, i])
        framed(ax, img, split, f"{ {'valid': 'val'}.get(split, split)}: {title}")
        draw_boxes(ax, anns, lw=0.6)
        ax.add_patch(Rectangle(zoom[:2], zoom[2] - zoom[0], zoom[3] - zoom[1], fill=False, ec="white", lw=2,
                               ls="--"))
        ax = fig.add_subplot(sub[1, i])
        framed(ax, img.crop(zoom), split, "")
        ax.set_title("zoom: the same beans", fontsize=12.5, color=DARK, pad=3)
    ax = fig.add_subplot(sub[:, 3])
    ax.axis("off")
    ax.text(0.04, 0.98,
            "WS green_beans is cut from videos. Neighbouring\nframes show the same beans in the same place\n"
            "(97 matched beans between frames 431 and 432),\nbut the published split put them in train, val\n"
            "and test. (Train also holds five augmented\ncopies of frame 431; the one shown is unaltered.)\n\n"
            "2,211 of 2,606 test crops match a training crop.\n"
            "The 18,223 crops hold only about 6,800 distinct\nbeans.\n\n"
            "v2: split by scene (31 scenes: 6 train, 13 val,\n12 test). WS is used only as an unseen target.",
            transform=ax.transAxes, va="top", fontsize=14.4, color=DARK, linespacing=1.35)
    fig.text(0.02, 0.61, "(b)  WS green_beans: three consecutive video frames", fontsize=18.8, weight="bold",
             color=DARK)

    fig.suptitle("Why there are two sets of splits: copies of the same bean across train and test",
                 fontsize=23.8, weight="bold", color=DARK, y=1.035)
    fig.text(0.5, 0.955, "Frame colour = split in the published dataset:", ha="right", fontsize=15.0, color=DARK)
    for i, (s, lab) in enumerate((("train", "train"), ("valid", "val"), ("test", "test"))):
        fig.text(0.505 + 0.05 * i, 0.955, f"■ {lab}", fontsize=15.0, color=SPLIT_COL[s], weight="bold")
    fig.text(0.68, 0.955, "Earlier splits = after the first audit; v2 = after this audit.", fontsize=15.0,
             color=DARK)
    save(fig, "fig_audit_example")


# ---------------------------------------------------------------- lot grading pipeline
CLASSES = ["normal", "peaberry", "black", "cherry", "sour/\nbrown", "broken", "other"]
WEIGHTS = [0, 0, 1, 1, 0.25, 0.2, None]
PROBS = [0.05, 0.01, 0.80, 0.04, 0.06, 0.03, 0.01]
GRADE_BANDS = [("1", 0, 11), ("2", 11, 25), ("3", 25, 44), ("4", 44, 80), ("5", 80, 150), ("6", 150, 225)]


def stage(fig, rect, num, title):
    ax = fig.add_axes(rect)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(BROWN)
        s.set_linewidth(1.4)
    ax.set_facecolor("white")
    fig.text(rect[0], rect[1] + rect[3] + 0.012, f"{num}  {title}", fontsize=16.2, weight="bold", color=DARK)
    return ax


def grading():
    fig = plt.figure(figsize=(20, 9.6))
    W, H, Y, gap = 0.148, 0.5, 0.33, 0.018
    xs = [0.01 + i * (W + gap) for i in range(6)]

    ax = stage(fig, [xs[0], Y, W, H], 1, "One bean")
    ax.imshow(crop_of("gope", "black", seed=7))
    ax.set_xlabel("224 px crop from a test split", fontsize=13.1)

    ax = stage(fig, [xs[1] + 0.03, Y + 0.08, W - 0.03, H - 0.08], 2, "Model output")
    ax.barh(range(7), PROBS, color=[BROWN if p == max(PROBS) else "#cbb9a6" for p in PROBS])
    ax.set_yticks(range(7), CLASSES, fontsize=12.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("softmax probability p(c)", fontsize=13.1)

    ax = stage(fig, [xs[2], Y, W, H], 3, "Expected SNI value")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=BROWN, lw=1.4))
    rows = "\n".join(f"{c.replace(chr(10), ''):<11}{'mean*' if w is None else w:>6}" for c, w in zip(CLASSES, WEIGHTS))
    ax.text(0.07, 0.95, "SNI Table 7 value w(c)", fontsize=13.1, weight="bold", va="top", color=DARK)
    ax.text(0.07, 0.86, rows, family="DejaVu Sans Mono", fontsize=12.5, va="top", color=DARK, linespacing=1.3)
    ax.text(0.07, 0.48, r"$\hat w = \sum_c\, p(c)\, w(c)$", fontsize=17.5, va="top", color=DARK)
    ax.text(0.07, 0.33, "here: 0.86", fontsize=13.8, va="top", color=DARK)
    ax.text(0.07, 0.07, "* mean of the source's training\n  other-defect beans", fontsize=10.6, va="top", color=BROWN)

    ax = stage(fig, [xs[3], Y, W, H], 4, "Simulated lot")
    rng = np.random.default_rng(1)
    n_side = 30
    gx, gy = np.meshgrid(np.arange(n_side), np.arange(n_side))
    defect = rng.random(gx.size) < 0.12
    ax.scatter(gx.ravel()[~defect], gy.ravel()[~defect], s=9, c="#cbb9a6")
    ax.scatter(gx.ravel()[defect], gy.ravel()[defect], s=11, c=DARK)
    ax.set_xlim(-1, n_side)
    ax.set_ylim(n_side + 9, -1)
    ax.text(n_side / 2, n_side + 4.6, "1,800 beans (~300 g),\nhalf shown; defect\nshare drawn from 0-30%",
            ha="center", va="center", fontsize=12.5, color=DARK)
    ax.set_xlabel(r"lot value $\hat V = \sum_{beans} \hat w$ = 27.3", fontsize=13.8)

    def numberline(ax, lo_hi=None):
        for g, a, b in GRADE_BANDS[:4]:
            ax.axvspan(a, b, color=LIGHT if int(g) % 2 else "#e6d8c6", zorder=0)
            ax.text((a + min(b, 60)) / 2, 0.9, g, ha="center", fontsize=15.0, color=BROWN, weight="bold",
                    transform=ax.get_xaxis_transform())
        ax.text(1, 0.97, "SNI grade:", fontsize=11.2, color=BROWN, va="top", transform=ax.get_xaxis_transform())
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("SNI defect value per 300 g", fontsize=13.1)

    ax = stage(fig, [xs[4], Y, W, H], 5, "Conformal interval")
    numberline(ax)
    ax.plot([27.3], [0.66], "o", color="#888", ms=9)
    ax.text(27.3, 0.72, r"$\hat V$ = 27.3", ha="center", fontsize=13.1, color="#555")
    ax.annotate("", (28.5, 0.47), (27.3, 0.63), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2))
    ax.text(31, 0.56, "+ median\nresidual 1.2", fontsize=11.9, color="#555", va="center")
    ax.errorbar([28.5], [0.42], xerr=[[6.4], [6.4]], fmt="o", color=DARK, capsize=6, lw=2.4, ms=9)
    ax.text(28.5, 0.32, "28.5 ± q (6.4)\n= [22.1, 34.9]", ha="center", va="top", fontsize=13.1, color=DARK)
    ax.text(28.5, 0.12, "90% interval", ha="center", fontsize=12.5, color=BROWN, weight="bold")

    ax = stage(fig, [xs[5], Y, W, H], 6, "Possible SNI grades")
    numberline(ax)
    ax.axvspan(22.1, 34.9, ymin=0.38, ymax=0.48, color=DARK, alpha=0.85)
    ax.text(30, 0.26, "grade set {2, 3}", ha="center", fontsize=15.6, weight="bold", color=DARK)
    ax.text(30, 0.06, "Arabica scale (Table 6)", ha="center", fontsize=11.9, color=BROWN)

    for i in range(5):
        fig.add_artist(FancyArrowPatch((xs[i] + W + 0.001, Y + H / 2), (xs[i + 1] - 0.001, Y + H / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, color=DARK,
                                       lw=1.6))

    # Bottom: truth, calibration and settings.
    def note(x, w, title, body, fill):
        fig.add_artist(FancyBboxPatch((x, 0.03), w, 0.19, boxstyle="round,pad=0.004,rounding_size=0.01",
                                      transform=fig.transFigure, fc=fill, ec=BROWN, lw=1.2))
        fig.text(x + 0.01, 0.2, title, fontsize=15.0, weight="bold", color=DARK, va="top")
        fig.text(x + 0.01, 0.16, body, fontsize=13.1, color=DARK, va="top", linespacing=1.4)

    note(0.01, 0.31, "True value (for calibration and checking)",
         "Each bean's true SNI value comes from its ORIGINAL label(s):\nblack 1, cherry 1, brown 1/4, broken 1/5, "
         "...; a bean\nwith several labels counts once (black + broken = 1/2,\nsour + broken = 1/5). True lot value "
         "V = sum over beans.", LIGHT)
    note(0.33, 0.31, "Calibration (bias-corrected split conformal)",
         "1,000 calibration lots give residuals V - V̂. Their median\ncorrects the bias; the 90% quantile of |residual "
         "- median|\nis q (α = 0.1). Coverage = share of 2,000 new lots whose\ntrue V falls inside the interval.", LIGHT)
    note(0.65, 0.34, "Three settings + field check",
         "in-domain: calibrate and evaluate on the source dataset\nafter shift: calibrate on source, evaluate on a "
         "new dataset\nrecalibrated: calibrate on k = 10, 25, 50 labelled beans\nper class of the new dataset. "
         "Field check: Amadea lot photos.", LIGHT)

    fig.suptitle("RQ4: from per-bean predictions to an SNI lot grade with a 90% interval", fontsize=23.8,
                 weight="bold", color=DARK, y=0.995)
    fig.text(0.5, 0.925, "Sources: Gope and j4ckdev defect-type models (earlier splits). Numbers in panels 2-6 are "
             "illustrative; SNI supplies only the values w(c) and the grade bands, no images.",
             ha="center", fontsize=15.0, color=DARK, style="italic")
    save(fig, "fig_grading_pipeline")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["gallery", "audit", "grading"]
    for name in todo:
        globals()[name]()
