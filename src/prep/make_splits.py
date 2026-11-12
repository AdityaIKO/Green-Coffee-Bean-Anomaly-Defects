"""Build train/val/test splits grouped by source photo and near-duplicate cluster.

Groups come from results/leakage/clusters.csv (source photo + near-duplicate links).
Stratified by fine label with StratifiedGroupKFold (7 folds: 1 test, 1 val, 5 train; about 71/14/14).
Exception: j4ckdev_colombia has one class per photo, so its groups are near-duplicate clusters only.

Usage: python src/prep/make_splits.py
Writes splits/<dataset>.csv (crop_id, group, fine, binary, split) and, for USK-Coffee,
splits/usk_coffee_official.csv (published split) and splits/usk_coffee_official_clean.csv.
"""
import csv
import pathlib
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[2]
CROPS = ROOT / "data" / "crops"
LEAK = ROOT / "results" / "leakage"
OUT = ROOT / "splits"
SEED = 0


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(exist_ok=True)
    cluster = {r["crop_id"]: r["group"] for r in read(LEAK / "clusters.csv")}
    pairs = read(LEAK / "pairs.csv")
    report = []
    for f in sorted(CROPS.glob("index_*.csv")):
        if f.name.startswith("._"):
            continue
        rows = read(f)
        ds = rows[0]["dataset"]
        if ds == "j4ckdev_colombia":
            # one class per photo: grouping by photo would put a whole class in one split
            src_groups = {}
            for r in rows:
                src_groups[r["crop_id"]] = r["crop_id"]
            # still merge near-duplicate crops
            for p in pairs:
                if p["dataset_a"] == p["dataset_b"] == ds and p["kind"] != "cross-dataset":
                    src_groups[p["crop_b"]] = src_groups[p["crop_a"]]
            groups = np.array([src_groups[r["crop_id"]] for r in rows])
        else:
            groups = np.array([cluster[r["crop_id"]] for r in rows])
        y = np.array([r["fine"] for r in rows])
        sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
        folds = np.full(len(rows), -1)
        for k, (_, te) in enumerate(sgk.split(np.zeros(len(rows)), y, groups)):
            folds[te] = k
        split = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
        with (OUT / f"{ds}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["crop_id", "group", "fine", "binary", "split"])
            for r, g, s in zip(rows, groups, split):
                w.writerow([r["crop_id"], g, r["fine"], r["binary"], s])
        # check: no group in two splits
        gs = {}
        for g, s in zip(groups, split):
            gs.setdefault(g, set()).add(s)
        assert all(len(v) == 1 for v in gs.values()), ds
        c = Counter(split)
        report.append((ds, len(rows), len(set(groups)), c["train"], c["val"], c["test"]))

        if ds == "gope":
            # supplement check: beans that carry exactly one original defect label
            with (OUT / "gope_single_label.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["crop_id", "group", "fine", "binary", "split"])
                for r, g, s in zip(rows, groups, split):
                    if "|" not in r["orig_label"]:
                        w.writerow([r["crop_id"], g, r["fine"], r["binary"], s])

        if ds == "usk_coffee":
            twins = set()
            for p in pairs:
                if p["dataset_a"] == p["dataset_b"] == ds and {p["split_a"], p["split_b"]} != {p["split_a"]}:
                    for side in ("a", "b"):
                        if p[f"split_{side}"] in ("test", "val"):
                            twins.add(p[f"crop_{side}"])
            with (OUT / "usk_coffee_official.csv").open("w", newline="") as fh, \
                    (OUT / "usk_coffee_official_clean.csv").open("w", newline="") as fc:
                w, wc = csv.writer(fh), csv.writer(fc)
                for x in (w, wc):
                    x.writerow(["crop_id", "group", "fine", "binary", "split"])
                for r in rows:
                    s = {"valid": "val"}.get(r["published_split"], r["published_split"])
                    line = [r["crop_id"], r["source_image"], r["fine"], r["binary"], s]
                    w.writerow(line)
                    if r["crop_id"] not in twins:
                        wc.writerow(line)
            report.append(("usk_coffee_official_clean: removed val/test crops with a twin in another split", len(twins), "", "", "", ""))
    for r in report:
        print(r)


if __name__ == "__main__":
    main()
