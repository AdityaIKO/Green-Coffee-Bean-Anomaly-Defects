"""Poster figures that explain data preparation and labelling (no model results).

Usage: python src/figures/poster_labelling_figs.py
Writes results/final/poster_v2/fig_label_harmonisation.{png,pdf} and fig_preprocessing_pipeline.{png,pdf}.

fig_label_harmonisation: real crops from each dataset, grouped by the shared class their ORIGINAL label maps to
(labelmap/label_map.yaml), with the binary label and the SNI 01-2907-2008 Table 7 defect name and value.
The point it makes: every training image comes from a public dataset with its creator's label; SNI supplies
names and values, not images.
fig_preprocessing_pipeline: one Himawan photo -> boxes -> 224 x 224 crops -> label row; one Gope bean with
three labels -> priority rule; the SNI value of each.
"""
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final/poster_v2"
BROWN, DARK, LIGHT = "#7a4a1e", "#3b2414", "#f3ece4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

NAMES = {"usk_coffee": "USK-Coffee", "gope": "Gope", "j4ckdev_colombia": "j4ckdev", "ws_green_beans": "WS",
         "gcb_sca": "GCB (SCA)", "himawan_sni": "Himawan"}
# (shared class, binary, SNI text, [(dataset, original label), ...])
ROWS = [
    ("normal", "0  normal", "not a defect (value 0)",
     [("usk_coffee", "premium"), ("gope", "good"), ("j4ckdev_colombia", "Normales"), ("ws_green_beans", "Arabica_Specialty")]),
    ("peaberry", "0  normal", "bean shape, not a defect\n(SNI 4.5; value 0)",
     [("usk_coffee", "peaberry"), ("gope", "peaberry")]),
    ("black", "1  defect", "biji hitam = 1\nbiji hitam sebagian = 1/2",
     [("gope", "black"), ("j4ckdev_colombia", "Negros"), ("gcb_sca", "Full Black"), ("gcb_sca", "Partial Black")]),
    ("cherry", "1  defect", "kopi gelondong = 1",
     [("himawan_sni", "kopi-gelondong"), ("j4ckdev_colombia", "CerezaSeca"), ("gcb_sca", "Dry Cherry")]),
    ("sour / brown", "1  defect", "biji coklat = 1/4",
     [("gope", "sour"), ("j4ckdev_colombia", "MarronAVinagre"), ("gcb_sca", "Full Sour"), ("himawan_sni", "biji cokelat")]),
    ("broken", "1  defect", "biji pecah = 1/5",
     [("gope", "broken"), ("j4ckdev_colombia", "PMordidoCortado"), ("gcb_sca", "Broken"), ("gcb_sca", "Cut")]),
    ("other defect", "1  defect", "per original label, e.g.\nberlubang 1/10, muda 1/5,\nberkulit tanduk 1/2",
     [("gcb_sca", "Slight Insect Damage"), ("gcb_sca", "Immature"), ("j4ckdev_colombia", "Pergamino"), ("gcb_sca", "Husk")]),
    ("defect, type\nnot given", "1  defect", "no SNI value\n(binary task only)",
     [("usk_coffee", "defect"), ("ws_green_beans", "Defect")]),
]


def pick(ds, label, seed=3):
    idx = pd.read_csv(ROOT / f"data/crops/index_{ds}.csv")
    sub = idx[idx.orig_label == label]
    return Image.open(ROOT / sub.sample(1, random_state=seed).path.iloc[0]).convert("RGB")


def harmonisation():
    ncol = 4
    fig = plt.figure(figsize=(16, 21))
    gs = fig.add_gridspec(len(ROWS) + 1, ncol + 3, width_ratios=[1.35] + [1] * ncol + [0.9, 1.5],
                          height_ratios=[0.32] + [1] * len(ROWS), hspace=0.32, wspace=0.08,
                          top=0.925, bottom=0.05)
    heads = ["Shared class\n(our scheme)"] + ["Example crops: dataset / ORIGINAL label"] + [""] * (ncol - 1) + \
            ["Binary\nlabel", "SNI 01-2907-2008\nTable 7 name = value"]
    for c, h in enumerate(heads):
        if not h:
            continue
        ax = fig.add_subplot(gs[0, c] if c != 1 else gs[0, 1:1 + ncol])
        ax.axis("off")
        ax.text(0.5, 0.35, h, ha="center", va="center", fontsize=14, weight="bold", color=DARK)
    for r, (cls, binary, sni, ex) in enumerate(ROWS, start=1):
        shade = LIGHT if r % 2 else "white"
        ax = fig.add_subplot(gs[r, 0])
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0.08), 1, 0.84, color=BROWN, transform=ax.transAxes))
        ax.text(0.5, 0.5, cls, ha="center", va="center", fontsize=15, weight="bold", color="white")
        for c in range(ncol):
            ax = fig.add_subplot(gs[r, 1 + c])
            ax.axis("off")
            if c < len(ex):
                ds, lab = ex[c]
                ax.imshow(pick(ds, lab))
                ax.set_title(f"{NAMES[ds]}\n“{lab}”", fontsize=10.5, pad=3)
        for c, txt, size in ((ncol + 1, binary, 13), (ncol + 2, sni, 12)):
            ax = fig.add_subplot(gs[r, c])
            ax.axis("off")
            ax.add_patch(Rectangle((0, 0.08), 1, 0.84, color=shade, ec="#cbb9a6", transform=ax.transAxes))
            ax.text(0.5, 0.5, txt, ha="center", va="center", fontsize=size, color=DARK,
                    weight="bold" if c == ncol + 1 else "normal")
    fig.suptitle("How dataset labels become our training labels", fontsize=22, weight="bold", color=DARK, y=0.995)
    fig.text(0.5, 0.958,
             "All images are from the six public datasets, with the label their creators gave. SNI has no images: "
             "it supplies the defect names we map to\nand, for lot grading only, their defect values. "
             "Mapping is a fixed table (labelmap/label_map.yaml); no image was relabelled.",
             ha="center", fontsize=12.5, color=DARK)
    fig.text(0.5, 0.012,
             "Merged on purpose: Full and Partial Black -> black; Broken and Cut -> broken; insect, immature, parchment, "
             "husk, ... -> other defect. A bean with several labels\ntakes the most serious (black > cherry > sour/brown "
             "> broken), as SNI counts a multi-defect bean once at its largest value. For grading, each bean's true SNI "
             "value is read\nfrom its original label, so merged details are kept. Fade, fungus, floater, shell and "
             "withered have no Table 7 row (value 0, listed as a limitation).",
             ha="center", fontsize=11, color=DARK)
    save(fig, "fig_label_harmonisation")


def coco(ds, fname):
    for sp in ("train", "valid", "test"):
        f = ROOT / f"data/raw/{ds}/{sp}/_annotations.coco.json"
        j = json.loads(f.read_text())
        im = [i for i in j["images"] if i["file_name"] == fname]
        if im:
            cats = {c["id"]: c["name"] for c in j["categories"]}
            anns = [(a["bbox"], cats[a["category_id"]]) for a in j["annotations"] if a["image_id"] == im[0]["id"]]
            return Image.open(f.parent / fname).convert("RGB"), anns
    raise FileNotFoundError(fname)


def square_crop(img, box):
    """Same rule as src/prep/make_crops.py: box + 10% each side, square, padded with border colour, 224 px."""
    x, y, w, h = box
    px, py = 0.10 * w, 0.10 * h
    x0, y0, x1, y1 = x - px, y - py, x + w + px, y + h + py
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a = np.asarray(img)
    border = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), axis=0).astype(np.uint8)
    canvas = Image.new("RGB", (int(side), int(side)), tuple(int(v) for v in border))
    sx0, sy0 = int(cx - side / 2), int(cy - side / 2)
    canvas.paste(img.crop((max(sx0, 0), max(sy0, 0), min(sx0 + int(side), img.width), min(sy0 + int(side), img.height))),
                 (max(-sx0, 0), max(-sy0, 0)))
    return canvas.resize((224, 224), Image.BICUBIC)


def pipeline():
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 6, width_ratios=[2.3, 0.25, 1, 1, 1, 2.2], hspace=0.18, wspace=0.15, top=0.9)
    # Row 1: one Himawan photo with many beans
    img, anns = coco("himawan_sni", "DSC01143_JPG.rf.6bd2bdefe3839586773d348394e76b8d.jpg")
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(img)
    ax.axis("off")
    col = {"biji cokelat": "#d9480f", "kopi-gelondong": "#1971c2"}
    for (x, y, w, h), lab in anns:
        if lab in col:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=col[lab], lw=1.6))
    ax.set_title("1  Original photo + creator's boxes\n(Himawan; orange = biji cokelat, blue = kopi-gelondong)",
                 fontsize=12, loc="left")
    chosen = [a for a in anns if a[1] == "biji cokelat"][:2] + [a for a in anns if a[1] == "kopi-gelondong"][:1]
    for k, (box, lab) in enumerate(chosen):
        ax2 = fig.add_subplot(gs[0, 2 + k])
        ax2.imshow(square_crop(img, box))
        ax2.axis("off")
        ax2.set_title(f"“{lab}”", fontsize=12, color=col[lab])
    fig.text(0.355, 0.84, "2  One bean per crop: box + 10%, square, 224 x 224 px", fontsize=12)
    ax = fig.add_subplot(gs[0, 5])
    ax.axis("off")
    rows = [("Original label", "biji cokelat", "kopi-gelondong"), ("Shared class", "sour / brown", "cherry"),
            ("Binary label", "1 defect", "1 defect"), ("SNI Table 7", "biji coklat = 1/4", "kopi gelondong = 1")]
    ax.text(0, 1.0, "3  Label row stored with each crop", fontsize=12, va="top")
    for i, (k, a, b) in enumerate(rows):
        y = 0.8 - i * 0.18
        ax.text(0.0, y, k, fontsize=11.5, weight="bold", color=DARK)
        ax.text(0.36, y, a, fontsize=11.5, color=col["biji cokelat"])
        ax.text(0.72, y, b, fontsize=11.5, color=col["kopi-gelondong"])
    # Row 2: one Gope bean with three labels
    gimg, ganns = coco("gope_coffeebean", "cb01615_jpg.rf.b4df90a9d5d56f173f2ed05f611575ce.jpg")
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(gimg)
    ax.axis("off")
    labs = sorted({lab for _, lab in ganns if lab != "coffee"})
    for (x, y, w, h), lab in ganns:
        if lab != "coffee":
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=BROWN, lw=2))
    ax.set_title("4  One Gope bean, several labelled defect boxes", fontsize=12, loc="left")
    ax = fig.add_subplot(gs[1, 2:])
    ax.axis("off")
    ax.text(0, 0.88, f"Labels on this photo: {' + '.join(labs)}", fontsize=13, weight="bold", color=DARK)
    ax.text(0, 0.66, "Training class = the most serious label: black  (priority black > cherry > sour/brown > broken;\n"
            "SNI counts a bean with several defects once, at its largest value).", fontsize=12.5, color=DARK)
    ax.text(0, 0.40, "SNI value for lot grading is read from the original labels: black + broken = biji hitam pecah\n"
            "= 1/2 for this bean (sour + broken alone would be biji pecah = 1/5).", fontsize=12.5, color=DARK)
    ax.text(0, 0.12, "Then: duplicate audit and re-split (Gope v2: one crop per bean; WS by scene), "
            "train on one dataset, test on the others.", fontsize=12.5, color=BROWN, weight="bold")
    fig.suptitle("Data preparation: from public photos to labelled 224 x 224 bean crops", fontsize=20, weight="bold",
                 color=DARK, y=0.995)
    for x0, x1 in ((0.315, 0.345),):
        fig.add_artist(FancyArrowPatch((x0, 0.72), (x1, 0.72), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=25, color=BROWN, lw=2.5))
    save(fig, "fig_preprocessing_pipeline")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    harmonisation()
    pipeline()
