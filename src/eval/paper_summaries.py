"""Small summaries the paper quotes that no other script writes.

Usage: python src/eval/paper_summaries.py
1. results/data/dataset_counts.csv: per dataset (from the released split files) crops, source photos or groups,
   normal and defect crops, crops per split, and fine-grained class counts.
2. results/factor/gradcam_summary.csv: Grad-CAM of the USK-trained models (kernel cs-gradcam): mean share of
   map mass inside the outer 7% frame (a uniform map gives (1 - 2 x 0.07)^2 = 0.74), and mean predicted defect
   probability of the original and the outer-frame-only model, by backbone, test dataset and true label.
"""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASETS = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia", "gcb_sca", "himawan_sni"]
FINE = ["normal", "peaberry", "black", "cherry", "sour_brown", "broken", "other_defect"]


def dataset_counts():
    rows = []
    for ds in DATASETS:
        d = pd.read_csv(ROOT / "splits" / f"{ds}.csv")
        r = {"dataset": ds, "crops": len(d), "groups": d.group.nunique(),
             "normal": int((d.binary == 0).sum()), "defect": int((d.binary == 1).sum())}
        for s in ("train", "val", "test"):
            r[f"n_{s}"] = int((d.split == s).sum())
        for c in FINE:
            r[f"fine_{c}"] = int((d.fine == c).sum())
        rows.append(r)
    D = pd.DataFrame(rows)
    tot = D.drop(columns="dataset").sum().astype(object)
    tot["dataset"] = "total"
    D = pd.concat([D, tot.to_frame().T], ignore_index=True)
    out = ROOT / "results/data"
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "dataset_counts.csv", index=False)
    print(D.to_string(index=False))


def gradcam():
    d = pd.read_csv(ROOT / "results/runs/cs-gradcam/figures/gradcam_cases.csv")
    d["role"] = (d.dataset == "usk_coffee").map({True: "in_dataset", False: "cross"})
    g = d.groupby(["backbone", "role", "y"]).agg(n=("crop_id", "size"), cam_inner=("cam_mass_inside_frame_orig", "mean"),
                                                 p_defect_orig=("p_defect_orig", "mean"),
                                                 p_defect_border=("p_defect_border", "mean")).reset_index()
    a = d.groupby("backbone").agg(n=("crop_id", "size"), cam_inner=("cam_mass_inside_frame_orig", "mean"),
                                  cam_inner_min=("cam_mass_inside_frame_orig", "min")).reset_index()
    a["role"], a["y"] = "all", -1
    G = pd.concat([g, a], ignore_index=True).round(3)
    G["uniform_reference"] = round((1 - 2 * 0.07) ** 2, 3)
    G.to_csv(ROOT / "results/factor/gradcam_summary.csv", index=False)
    print(G.to_string(index=False))


def split_sizes():
    """Rows per released split file (for example the single-label Gope subset)."""
    rows = [{"split_file": f.name, "rows": len(pd.read_csv(f))} for f in sorted((ROOT / "splits").glob("*.csv"))
            if not f.name.startswith("._")]
    pd.DataFrame(rows).to_csv(ROOT / "results/data/split_sizes.csv", index=False)


def ci_widths():
    """Width of the per-cell 95% CIs of binary_cells_ci.csv (photo groups resampled), overall and by target."""
    d = pd.read_csv(ROOT / "results/cross/binary_cells_ci.csv")
    d["width"] = d.bal_acc_hi - d.bal_acc_lo
    rows = [{"target": "all", "median_width": d.width.median(), "max_width": d.width.max()}]
    rows += [{"target": t, "median_width": g.width.median(), "max_width": g.width.max()} for t, g in d.groupby("target")]
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results/cross/binary_ci_widths.csv", index=False)


def drop_seed_sd():
    """SD over seeds of the drop (mean over sources of in-dataset minus mean cross), per backbone."""
    import numpy as np
    C = pd.read_csv(ROOT / "results/cross/binary_cells.csv")
    rows = []
    for bb, g in C.groupby("backbone"):
        per = []
        for sd, h in g.groupby("seed"):
            i = h[h.role == "in_dataset_test"].groupby("source").bal_acc.mean()
            x = h[h.role == "cross"].groupby("source").bal_acc.mean()
            per.append((i - x).mean())
        rows.append({"backbone": bb, "n_seeds": len(per), "drop_seed_sd": np.std(per, ddof=1) if len(per) > 1 else 0.0})
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results/cross/binary_drop_seed_sd.csv", index=False)


if __name__ == "__main__":
    drop_seed_sd()
    ci_widths()
    split_sizes()
    dataset_counts()
    gradcam()
