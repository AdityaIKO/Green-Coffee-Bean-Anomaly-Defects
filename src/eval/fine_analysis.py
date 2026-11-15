"""Fine-grained cross-dataset scoring on shared classes, chance-corrected, with bootstrap CIs.

Usage: python src/eval/fine_analysis.py [--boot 1000]
For each run (source model) and target: k = classes shared by the source model and the target. Target beans
of those classes only; prediction = argmax over the shared-class logits. Balanced accuracy (BA) over the k
classes, chance-corrected BA_cc = (BA - 1/k) / (1 - 1/k) (0 = chance, 1 = perfect). In-dataset cells use the
source test split and all source classes. CIs: beans resampled within the cell (same draw for every seed),
statistic = mean over seeds. Linear probes are deterministic, so they have one seed.
Writes results/cross/fine_cells.csv, fine_cells_ci.csv, fine_drop.csv.
"""
import argparse
import glob
import json
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/cross"
FINE = ["normal", "peaberry", "black", "cherry", "sour_brown", "broken", "other_defect"]
ORDER = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14",
         "dinov2_s14_linear", "dinov2_b14_linear", "clip_b16_linear"]


def bal_acc(y, p, classes):
    return float(np.mean([(p[y == c] == c).mean() for c in classes if (y == c).any()]))


def load():
    runs = {}
    for mp in glob.glob(str(ROOT / "results/runs/*/metrics/fine__*.json")):
        if "smoke" in mp or pathlib.Path(mp).name.startswith("._"):
            continue
        r = json.load(open(mp))
        if r.get("variant", "none") != "none":
            continue
        pp = pathlib.Path(mp).parent.parent / "preds" / (pathlib.Path(mp).stem + ".csv.gz")
        d = pd.read_csv(pp)
        cls = [FINE.index(c) for c in r["classes"]]
        runs[(r["backbone"], r["seed"], r["source"])] = (cls, d)
    return runs


def main(boot):
    rng = np.random.default_rng(0)
    runs = load()
    cells, cache = [], {}
    for (bb, seed, src), (cls, d) in sorted(runs.items()):
        L = d[[c for c in d.columns if c.startswith("logit_")]].to_numpy()
        for tgt, g in d.groupby("dataset"):
            idx = g.index.to_numpy()
            y = g.y.to_numpy()
            if tgt == src:
                shared = [c for c in cls if (y == c).any()]
            else:
                shared = [c for c in cls if (y == c).any()]
            if len(shared) < 2:
                continue
            keep = np.isin(y, shared)
            cols = [cls.index(c) for c in shared]
            pred = np.array(shared)[L[idx][keep][:, cols].argmax(1)]
            yk = y[keep]
            k = len(shared)
            ba = bal_acc(yk, pred, shared)
            cells.append({"backbone": bb, "seed": seed, "source": src, "target": tgt,
                          "role": "in_dataset_test" if tgt == src else "cross", "k_shared": k,
                          "shared": "|".join(FINE[c] for c in shared), "n": int(keep.sum()),
                          "bal_acc": ba, "bal_acc_cc": (ba - 1 / k) / (1 - 1 / k)})
            cache[(bb, seed, src, tgt)] = (g.crop_id.to_numpy()[keep], yk, pred, shared)
    C = pd.DataFrame(cells)
    C["o"] = C.backbone.map(lambda b: ORDER.index(b) if b in ORDER else 99)
    C = C.sort_values(["o", "seed", "source", "target"]).drop(columns="o")
    OUT.mkdir(parents=True, exist_ok=True)
    C.round(4).to_csv(OUT / "fine_cells.csv", index=False)

    ci = []
    for (bb, src, tgt), g in C.groupby(["backbone", "source", "target"]):
        seeds = sorted(g.seed)
        items = [cache[(bb, s, src, tgt)] for s in seeds]
        ids0, y0, _, shared = items[0]
        # align every seed to the first seed's crop order
        preds = []
        for ids, yk, p, _ in items:
            order = pd.Series(np.arange(len(ids)), index=ids).reindex(ids0).to_numpy()
            preds.append(p[order])
        P = np.stack(preds)
        k = len(shared)
        bs = []
        for _ in range(boot):
            i = rng.integers(0, len(y0), len(y0))
            bs.append(np.mean([bal_acc(y0[i], P[j, i], shared) for j in range(len(seeds))]))
        bs = np.array(bs)
        pt = np.mean([bal_acc(y0, P[j], shared) for j in range(len(seeds))])
        cc = lambda v: (v - 1 / k) / (1 - 1 / k)  # noqa: E731
        ci.append({"backbone": bb, "source": src, "target": tgt, "role": g.role.iloc[0], "k_shared": k,
                   "n_seeds": len(seeds), "n": len(y0), "bal_acc": pt, "bal_acc_lo": np.percentile(bs, 2.5),
                   "bal_acc_hi": np.percentile(bs, 97.5), "bal_acc_cc": cc(pt), "bal_acc_cc_lo": cc(np.percentile(bs, 2.5)),
                   "bal_acc_cc_hi": cc(np.percentile(bs, 97.5))})
    CI = pd.DataFrame(ci)
    CI.round(4).to_csv(OUT / "fine_cells_ci.csv", index=False)

    rows = []
    for bb in [b for b in ORDER if b in set(C.backbone)]:
        B = C[C.backbone == bb]
        per = []
        for (sd, src), g in B.groupby(["seed", "source"]):
            i = g[g.role == "in_dataset_test"]
            c = g[g.role == "cross"]
            if len(i) and len(c):
                per.append({"in": i.bal_acc.iloc[0], "in_cc": i.bal_acc_cc.iloc[0], "cross": c.bal_acc.mean(),
                            "cross_cc": c.bal_acc_cc.mean()})
        P = pd.DataFrame(per)
        rows.append({"backbone": bb, "n_seeds": B.seed.nunique(), "in_bal_acc": P["in"].mean(),
                     "cross_bal_acc": P.cross.mean(), "in_cc": P.in_cc.mean(), "cross_cc": P.cross_cc.mean(),
                     "drop_cc": (P.in_cc - P.cross_cc).mean(), "drop_raw": (P["in"] - P.cross).mean()})
    D = pd.DataFrame(rows)
    D.round(4).to_csv(OUT / "fine_drop.csv", index=False)
    print((D.set_index("backbone") * 1).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    main(ap.parse_args().boot)
