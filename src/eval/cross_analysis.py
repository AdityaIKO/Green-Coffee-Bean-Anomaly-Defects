"""Threshold-free scores, recalibration and confidence intervals for the binary cross-dataset grid.

Usage: python src/eval/cross_analysis.py [--boot 1000]
Reads every binary prediction file (results/runs/*/preds/binary__<src>__<backbone>__s<seed>.csv.gz,
no factor variants) and writes to results/cross/:

  binary_cells.csv   one row per backbone x seed x source x target:
                     AUROC, balanced accuracy, macro F1, share predicted defect, on all target crops and on
                     the target test split; flag_threshold = AUROC >= 0.80 while balanced accuracy <= 0.60.
  binary_recal.csv   threshold recalibration: k = 10 and 25 labelled target beans per class drawn from the
                     target train+val splits (200 draws), threshold set to maximise their balanced accuracy,
                     scored on the target test split. Also the oracle threshold on the test split itself
                     (best any threshold can do). recovered = share of the drop won back.
  binary_cells_ci.csv per backbone x source x target: mean over seeds with 95% bootstrap CIs (photo groups resampled)
                     (beans resampled within the target, same draw for every seed).
  binary_drop_*.csv  per backbone: in-dataset vs cross mean, with all four datasets and without WS.
"""
import argparse
import csv
import glob
import pathlib
import re
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/cross"
ORDER = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14",
         "dinov2_s14_linear", "dinov2_b14_linear", "clip_b16_linear"]
KS = (10, 25)
DRAWS = 200
FLAG_AUC, FLAG_BAL = 0.80, 0.60


def auroc(y, s):
    """Mann-Whitney AUROC with ties handled by average ranks."""
    y = np.asarray(y)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bal_acc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


def macro_f1(y, p):
    f = []
    for c in (0, 1):
        if not (y == c).any():
            continue
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def best_threshold(y, s):
    """Threshold on score s maximising balanced accuracy on (y, s); midpoints between sorted scores."""
    u = np.unique(s)
    cand = np.concatenate([[u[0] - 1], (u[:-1] + u[1:]) / 2, [u[-1] + 1]])
    best, bt = -1, 0.0
    for t in cand:
        b = bal_acc(y, (s > t).astype(int))
        if b > best:
            best, bt = b, t
    return bt


def load_preds():
    runs = {}
    files = sorted(glob.glob(str(ROOT / "results/runs/*/preds/binary__*.csv.gz")),
                   key=lambda p: 2 if "cs-bin-fp32" in p else 1 if "cs-repredict" in p else 0)
    # load order: original runs, then fp32 re-predictions, then CNN retrains with fp32 validation (replace both)
    for p in files:
        if "smoke" in p or "/cs-sf-" in p:  # cs-sf-*: shift-fix experiments (results/shift_fixes), not the grid
            continue
        m = re.match(r"binary__(.+?)__(.+?)__s(\d+)\.csv\.gz$", pathlib.Path(p).name)
        if not m:  # factor variants have an extra suffix
            continue
        src, bb, seed = m.group(1), m.group(2), int(m.group(3))
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        if not np.isfinite(d.score).all():
            print(f"warning: {int((~np.isfinite(d.score)).sum())} non-finite scores in {pathlib.Path(p).name}")
        runs[(bb, seed, src)] = d
    return runs


GROUPS = {}


def group_members(ds, crop_ids):
    """Indices of crop_ids grouped by their split group (photo + duplicate cluster)."""
    if ds not in GROUPS:
        sp = pd.read_csv(ROOT / "splits" / f"{ds}.csv", usecols=["crop_id", "group"])
        GROUPS[ds] = dict(zip(sp.crop_id, sp.group))
    g = pd.Series([GROUPS[ds].get(c, c) for c in crop_ids])
    return [v.to_numpy() for _, v in g.groupby(g).groups.items()]


def main(boot):
    rng = np.random.default_rng(0)
    runs = load_preds()
    cells, recal = [], []
    for (bb, seed, src), d in sorted(runs.items()):
        ins = d[d.dataset == src]
        in_bal = bal_acc(ins.y.to_numpy(), (ins.score > 0).astype(int).to_numpy())
        for tgt, g in d.groupby("dataset"):
            y, s = g.y.to_numpy(), g.score.to_numpy()
            p = (s > 0).astype(int)
            te = (g.split == "test").to_numpy()
            row = {"backbone": bb, "seed": seed, "source": src, "target": tgt,
                   "role": "in_dataset_test" if tgt == src else "cross", "n": len(g),
                   "auroc": auroc(y, s), "bal_acc": bal_acc(y, p), "macro_f1": macro_f1(y, p),
                   "share_pred_defect": p.mean(), "share_true_defect": y.mean()}
            if tgt != src:
                row.update(test_auroc=auroc(y[te], s[te]), test_bal_acc=bal_acc(y[te], p[te]))
                row["flag_threshold"] = int(row["auroc"] >= FLAG_AUC and row["bal_acc"] <= FLAG_BAL)
                # recalibration on the target test split, thresholds from small labelled sets in train+val
                yt, st = y[te], s[te]
                pool = np.where(~te)[0]
                base = bal_acc(yt, (st > 0).astype(int))
                orac = bal_acc(yt, (st > best_threshold(yt, st)).astype(int))
                r = {"backbone": bb, "seed": seed, "source": src, "target": tgt, "n_test": int(te.sum()),
                     "in_dataset_bal_acc": in_bal, "cross_test_bal_acc": base, "oracle_threshold_bal_acc": orac,
                     "test_auroc": row["test_auroc"]}
                for k in KS:
                    vals = []
                    for _ in range(DRAWS):
                        pick = np.concatenate([rng.choice(pool[y[pool] == c], k, replace=False)
                                               for c in (0, 1) if (y[pool] == c).sum() >= k])
                        if len(np.unique(y[pick])) < 2:
                            continue
                        t = best_threshold(y[pick], s[pick])
                        vals.append(bal_acc(yt, (st > t).astype(int)))
                    r[f"k{k}_bal_acc"] = float(np.mean(vals)) if vals else np.nan
                    r[f"k{k}_bal_acc_sd"] = float(np.std(vals)) if vals else np.nan
                    gap = in_bal - base
                    r[f"k{k}_recovered"] = (r[f"k{k}_bal_acc"] - base) / gap if gap > 0.01 else np.nan
                r["oracle_recovered"] = (orac - base) / (in_bal - base) if in_bal - base > 0.01 else np.nan
                recal.append(r)
            cells.append(row)
    C = pd.DataFrame(cells)
    C["bb_order"] = C.backbone.map(lambda b: ORDER.index(b) if b in ORDER else 99)
    C = C.sort_values(["bb_order", "seed", "source", "target"]).drop(columns="bb_order")
    OUT.mkdir(parents=True, exist_ok=True)
    C.round(4).to_csv(OUT / "binary_cells.csv", index=False)
    R = pd.DataFrame(recal)
    R.round(4).to_csv(OUT / "binary_recal.csv", index=False)

    # bootstrap CIs of the seed mean, per cell. Resampling unit = group (source photo joined with its duplicate
    # clusters, splits/<ds>.csv), because beans from one photo are correlated; same draw for all seeds.
    ci = []
    for (bb, src), grp in C.groupby(["backbone", "source"]):
        seeds = sorted(grp.seed.unique())
        for tgt in grp.target.unique():
            ds = [runs[(bb, sd, src)] for sd in seeds]
            gs = [d[d.dataset == tgt].reset_index(drop=True) for d in ds]
            n = len(gs[0])
            y = gs[0].y.to_numpy()
            S = np.stack([g.score.to_numpy() for g in gs])
            members = group_members(tgt, gs[0].crop_id.to_numpy())
            ba, au = [], []
            for _ in range(boot):
                i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
                ba.append(np.mean([bal_acc(y[i], (S[j, i] > 0).astype(int)) for j in range(len(seeds))]))
                au.append(np.mean([auroc(y[i], S[j, i]) for j in range(len(seeds))]))
            pt_ba = np.mean([bal_acc(y, (S[j] > 0).astype(int)) for j in range(len(seeds))])
            pt_au = np.mean([auroc(y, S[j]) for j in range(len(seeds))])
            ci.append({"backbone": bb, "source": src, "target": tgt, "n_seeds": len(seeds), "n": n,
                       "bal_acc": pt_ba, "bal_acc_lo": np.percentile(ba, 2.5), "bal_acc_hi": np.percentile(ba, 97.5),
                       "bal_acc_seed_sd": float(np.std([bal_acc(y, (S[j] > 0).astype(int)) for j in range(len(seeds))])),
                       "auroc": pt_au, "auroc_lo": np.nanpercentile(au, 2.5), "auroc_hi": np.nanpercentile(au, 97.5)})
    pd.DataFrame(ci).round(4).to_csv(OUT / "binary_cells_ci.csv", index=False)

    # drop tables: all datasets and without WS
    for tag, excl in (("all", set()), ("no_ws", {"ws_green_beans"})):
        X = C[~C.source.isin(excl) & ~C.target.isin(excl)]
        rows = []
        for bb in [b for b in ORDER if b in set(X.backbone)]:
            B = X[X.backbone == bb]
            per = []
            for (sd, src), g in B.groupby(["seed", "source"]):
                i = g[g.role == "in_dataset_test"].iloc[0]
                c = g[g.role == "cross"]
                per.append({"in_bal": i.bal_acc, "cross_bal": c.bal_acc.mean(), "in_f1": i.macro_f1,
                            "cross_f1": c.macro_f1.mean(), "in_auc": i.auroc, "cross_auc": c.auroc.mean()})
            P = pd.DataFrame(per)
            rows.append({"backbone": bb, "n_seeds": B.seed.nunique(),
                         "in_bal_acc": P.in_bal.mean(), "cross_bal_acc": P.cross_bal.mean(),
                         "drop_bal_acc": (P.in_bal - P.cross_bal).mean(),
                         "in_macro_f1": P.in_f1.mean(), "cross_macro_f1": P.cross_f1.mean(),
                         "drop_macro_f1": (P.in_f1 - P.cross_f1).mean(),
                         "in_auroc": P.in_auc.mean(), "cross_auroc": P.cross_auc.mean(),
                         "drop_auroc": (P.in_auc - P.cross_auc).mean()})
        pd.DataFrame(rows).round(4).to_csv(OUT / f"binary_drop_{tag}.csv", index=False)
    print("written:", *sorted(p.name for p in OUT.glob("binary_*")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    main(ap.parse_args().boot)
