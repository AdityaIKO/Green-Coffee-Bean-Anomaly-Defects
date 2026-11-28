"""One reference table image per training dataset: original label -> shared class, binary label, SNI weight,
crops per split. Reads splits/<ds>.csv (the crops used in the study), data/crops/index_<ds>.csv (original labels)
and labelmap/label_map.yaml. Writes docs/dataset_tables/<ds>.png.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/dataset_tables"
NAMES = {"usk_coffee": "USK-Coffee (Aceh, Indonesia)", "gope": "Gope (two Roboflow projects)",
         "ws_green_beans": "WS green_beans", "j4ckdev_colombia": "j4ckdev (Colombia)",
         "gcb_sca": "GCB (Thailand, SCA defect types)", "himawan_sni": "Himawan (Indonesia, SNI classes)"}
LM = yaml.safe_load(open(ROOT / "labelmap/label_map.yaml"))


def sni(ds, lab):
    """True SNI weight of a bean, with the same rule as true_weights() in src/conformal/batch_grading.py."""
    t = LM["sni_truth"].get(ds)
    if t is None:  # USK-Coffee and WS: normal classes, or one untyped "defect" class
        return "0" if LM["datasets"][ds]["map"].get(lab) in ("normal", "peaberry") else "n/a (no type)"
    if ds == "gope":
        s = set(lab.split("|"))
        if {"black", "broken"} <= s:
            return fmt(0.5)
        if {"sour", "broken"} <= s and "black" not in s:
            return fmt(0.2)
        return fmt(max(t["single"][x] for x in s))
    return fmt(float(t.get(lab, 0)))


def fmt(v):
    return {1: "1", 0.5: "1/2", 0.25: "1/4", 0.2: "1/5", 0.1: "1/10", 0: "0"}.get(v, str(v))


def table(ds):
    sp = pd.read_csv(ROOT / "splits" / f"{ds}.csv")
    ix = pd.read_csv(ROOT / "data/crops" / f"index_{ds}.csv", usecols=["crop_id", "orig_label"])
    d = sp.merge(ix, on="crop_id", how="left")
    d["orig_label"] = d.orig_label.fillna("?")
    g = d.groupby(["orig_label", "fine", "binary"]).split.value_counts().unstack(fill_value=0)
    for c in ("train", "val", "test"):
        if c not in g:
            g[c] = 0
    g = g.reset_index()
    g["total"] = g.train + g.val + g.test
    g["SNI weight"] = [sni(ds, lab) for lab in g.orig_label]
    g["binary"] = g.binary.map({0: "0 normal", 1: "1 defect"})
    g = g.sort_values(["binary", "fine", "total"], ascending=[True, True, False])
    rows = [[r.orig_label.replace("|", " + "), r.fine, r.binary, r["SNI weight"], f"{r.train:,}", f"{r.val:,}",
             f"{r.test:,}", f"{r.total:,}"] for _, r in g.iterrows()]
    rows.append(["Total", "", "", "", f"{g.train.sum():,}", f"{g.val.sum():,}", f"{g.test.sum():,}", f"{g.total.sum():,}"])
    head = ["Original label", "Shared class", "Binary", "SNI weight", "Train", "Val", "Test", "Crops"]
    tasks = " + ".join(LM["datasets"][ds]["tasks"])
    h = 0.3 * (len(rows) + 1)
    fig = plt.figure(figsize=(11, h + 0.9), dpi=200)
    ax = fig.add_axes([0.01, 0.55 / (h + 0.9), 0.98, h / (h + 0.9)])
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=head, bbox=[0, 0, 1, 1], cellLoc="left",
                  colWidths=[0.27, 0.15, 0.10, 0.14, 0.085, 0.085, 0.085, 0.085])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#c8c8c8")
        cell.set_linewidth(0.5)
        if c >= 4:
            cell.set_text_props(ha="right")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
        if r == len(rows):
            cell.set_text_props(weight="bold")
    ax.set_title(f"{NAMES[ds]}   |   task: {tasks}", loc="left", fontsize=11, fontweight="bold", pad=6)
    fig.text(0.01, 0.08 / (h + 0.9), "Crops as used in the study (splits/%s.csv). SNI weight: SNI 01-2907-2008 Table 7, "
             "true value per bean; several labels on one bean take the combination rule or the largest weight." % ds,
             fontsize=6.5, color="#555555")
    fig.savefig(OUT / f"{ds}.png", bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    return len(rows) - 1, int(g.total.sum())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in NAMES:
        print(ds, table(ds))
