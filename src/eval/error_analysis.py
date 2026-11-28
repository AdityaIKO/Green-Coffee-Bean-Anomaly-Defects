"""Per-class error analysis, defect recall, threshold check, confusion matrices and calibration.

Usage: python src/eval/error_analysis.py [--boot 1000] [--step all|1|2|3|4|5]
Reads the saved per-bean predictions only (no retraining) and writes everything to results/error_analysis/.

Predictions: binary cross-dataset runs are chosen exactly as in src/eval/cross_analysis.py (fp32 retrains of
the CNNs first, then the fp32 re-predictions, then the original runs); a chosen file with a non-finite logit is
listed and skipped, never used. Fine-grained runs as in src/eval/fine_analysis.py. Few-shot runs from
results/runs/cs-fs-*/ and results/fewshot/probe_<task>.csv.

Scoring follows the paper: binary in-dataset cells on the source test split, cross cells on every crop of the
target (the cross_all role of Table 3); fine-grained cells on the classes shared by the source model and the
target, argmax over the shared classes. Seed means; bootstrap CIs resample split groups (a photo with its
duplicate clusters, splits/<ds>.csv), the same draw for every seed, as in the paper.

Steps
1 inventory.md / inventory.csv: every prediction file used, superseded or skipped.
2 binary_metrics.csv / .md: balanced accuracy (checked against results/cross/binary_cells_ci.csv within 0.1
  point), defect recall, normal recall, defect precision, defect F1, AUROC, predicted and true defect share.
3 threshold_check.md / threshold_flags.csv / threshold_repick.csv: cells with AUROC >= 0.80 and balanced
  accuracy <= 0.65; threshold re-picked on the same k labelled target beans as the few-shot runs (k = 10, 25,
  50; the draw of src/train/fewshot_part.py), scored on the target test split, against few-shot fine-tuning.
4 perclass_<model>.csv, confusion_<model>_<src>-to-<tgt>.csv/.png, perclass_summary.md: best frozen and best
  fine-tuned fine-grained model (mean shared-class macro F1 on unseen datasets).
5 calibration.csv, reliability_<model>.png: expected calibration error, 15 equal-width bins of the top-label
  confidence (softmax of the two logits), in-dataset and cross-dataset.
"""
import argparse
import glob
import hashlib
import json
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import cross_analysis as ca  # noqa: E402
import fine_analysis as fa  # noqa: E402

OUT = ROOT / "results/error_analysis"
ORDER = ca.ORDER
FINETUNED = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14"]
FINE = fa.FINE
BIN_SETS = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
FINE_SETS = ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]
NAME = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "swin_t": "Swin-T",
        "dinov2_s14": "DINOv2-S (fine-tuned)", "dinov2_b14": "DINOv2-B (fine-tuned)",
        "dinov2_s14_linear": "DINOv2-S (frozen + linear)", "dinov2_b14_linear": "DINOv2-B (frozen + linear)",
        "clip_b16_linear": "CLIP ViT-B/16 (frozen + linear)"}
DS = {"usk_coffee": "USK-Coffee", "gope": "Gope", "ws_green_beans": "WS", "j4ckdev_colombia": "j4ckdev",
      "gcb_sca": "GCB", "himawan_sni": "Himawan"}
CLASS = {"normal": "Normal", "peaberry": "Peaberry", "black": "Black", "cherry": "Dried cherry",
         "sour_brown": "Sour or brown", "broken": "Broken", "other_defect": "Other defect"}
KS = (10, 25, 50)
BINS = 15


# ------------------------------------------------------------------------------------------ step 1: inventory
def binary_files():
    """(backbone, seed, source) -> (chosen path, [superseded paths]) with the priority of cross_analysis.load_preds."""
    files = sorted(glob.glob(str(ROOT / "results/runs/*/preds/binary__*.csv.gz")),
                   key=lambda p: 2 if "cs-bin-fp32" in p else 1 if "cs-repredict" in p else 0)
    chosen = {}
    for p in files:
        if "smoke" in p or "/._" in p or "/cs-sf-" in p:  # cs-sf-*: shift-fix experiments, not the grid
            continue
        m = re.match(r"binary__(.+?)__(.+?)__s(\d+)\.csv\.gz$", pathlib.Path(p).name)
        if not m:
            continue
        key = (m.group(2), int(m.group(3)), m.group(1))
        old = chosen.get(key)
        chosen[key] = (p, (old[1] + [old[0]]) if old else [])
    return chosen


def fine_files():
    out = {}
    for mp in glob.glob(str(ROOT / "results/runs/*/metrics/fine__*.json")):
        if "smoke" in mp or "/._" in mp:
            continue
        r = json.load(open(mp))
        if r.get("variant", "none") != "none":
            continue
        pp = pathlib.Path(mp).parent.parent / "preds" / (pathlib.Path(mp).stem + ".csv.gz")
        out[(r["backbone"], r["seed"], r["source"])] = (str(pp), [FINE.index(c) for c in r["classes"]])
    return out


def finite(path):
    d = pd.read_csv(path)
    L = d[[c for c in d.columns if c.startswith("logit_")]].to_numpy(float)
    return d, int((~np.isfinite(L)).any(1).sum())


def rel(p):
    return str(pathlib.Path(p).relative_to(ROOT))


def step1():
    rows, skipped = [], []
    B = binary_files()
    for (bb, seed, src), (p, old) in sorted(B.items()):
        _, bad = finite(p)
        rows.append({"family": "cross_binary", "model": bb, "source": src, "target": "all", "seed": seed, "k": "",
                     "status": "skipped (non-finite logits)" if bad else "used", "n_nonfinite": bad, "path": rel(p)})
        if bad:
            skipped.append((rel(p), bad))
        for o in old:
            rows.append({"family": "cross_binary", "model": bb, "source": src, "target": "all", "seed": seed, "k": "",
                         "status": "superseded (fp16 prediction; fp32 file used)", "n_nonfinite": finite(o)[1],
                         "path": rel(o)})
    F = fine_files()
    for (bb, seed, src), (p, _) in sorted(F.items()):
        _, bad = finite(p)
        rows.append({"family": "cross_fine", "model": bb, "source": src, "target": "all", "seed": seed, "k": "",
                     "status": "skipped (non-finite logits)" if bad else "used", "n_nonfinite": bad, "path": rel(p)})
        if bad:
            skipped.append((rel(p), bad))
    for p in sorted(glob.glob(str(ROOT / "results/runs/cs-fs-*/preds/fs__*.csv.gz"))):
        if "/._" in p or "smoke" in p:
            continue
        m = re.match(r"fs__(binary|fine)__(.+?)__(.+?)__(.+?)__k(\d+)__s(\d+)\.csv\.gz$", pathlib.Path(p).name)
        d = pd.read_csv(p)
        L = d[[c for c in d.columns if c.startswith("logit_")]].to_numpy(float)
        bad = int((~np.isfinite(L)).any(1).sum())
        rows.append({"family": f"fewshot_{m.group(1)}", "model": m.group(4), "source": m.group(2), "target": m.group(3),
                     "seed": int(m.group(6)), "k": int(m.group(5)),
                     "status": "skipped (non-finite logits)" if bad else "used", "n_nonfinite": bad, "path": rel(p)})
        if bad:
            skipped.append((rel(p), bad))
    for task in ("binary", "fine"):
        P = pd.read_csv(ROOT / f"results/fewshot/probe_{task}.csv")
        for r in P[P.k >= 0].itertuples():
            rows.append({"family": f"fewshot_probe_{task}", "model": r.backbone, "source": r.source, "target": r.target,
                         "seed": r.seed, "k": r.k, "status": "used (score only; per-bean file holds k = 0 and in-dataset)",
                         "n_nonfinite": 0, "path": f"results/fewshot/probe_{task}.csv"})
    I = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    I.to_csv(OUT / "inventory.csv", index=False)

    # expected counts
    exp_bin = len(ORDER) * 3 * 4
    fin_pairs = fine_pairs()
    exp_fine = 5 * 3 * 4 + 3 * 1 * 4
    exp_fsb = 3 * 3 * 12 * 6
    exp_fsf = 3 * 3 * len(fin_pairs) * 6
    used = I[I.status.str.startswith("used")]
    got = {"cross_binary": (used.family == "cross_binary").sum(), "cross_fine": (used.family == "cross_fine").sum(),
           "fewshot_binary": (used.family == "fewshot_binary").sum(), "fewshot_fine": (used.family == "fewshot_fine").sum()}
    exp = {"cross_binary": exp_bin, "cross_fine": exp_fine, "fewshot_binary": exp_fsb, "fewshot_fine": exp_fsf}
    fine_seeds = I[I.family == "cross_fine"].groupby("model").seed.nunique().to_dict()
    L = ["# Prediction inventory", "",
         "Every per-bean prediction file found under results/runs/ (fp32 only; see the status column of",
         "inventory.csv for the full list with paths). Expected counts follow the design of the paper.", "",
         "| Family | Files used | Expected | Unit |", "|---|---|---|---|",
         f"| Cross-dataset, binary | {got['cross_binary']} | {exp_bin} | 8 models x 3 seeds x 4 sources (each file holds all targets) |",
         f"| Cross-dataset, fine-grained | {got['cross_fine']} | {exp_fine} | 5 fine-tuned x 3 seeds x 4 sources + 3 probes x 1 seed x 4 |",
         f"| Few-shot fine-tuned, binary | {got['fewshot_binary']} | {exp_fsb} | 3 models x 3 seeds x 12 pairs x k in 0,10,25,50,100,200 |",
         f"| Few-shot fine-tuned, fine-grained | {got['fewshot_fine']} | {exp_fsf} | 3 models x 3 seeds x {len(fin_pairs)} pairs with >= 2 shared classes x 6 k |",
         f"| Few-shot frozen probes (scores) | {(used.family.str.startswith('fewshot_probe')).sum()} | - | results/fewshot/probe_*.csv (per-bean few-shot predictions were not saved) |",
         "", f"Seeds per fine-grained model: {fine_seeds}.", "",
         f"Superseded fp16 binary files (not used): {(I.status.str.startswith('superseded')).sum()}, of which "
         f"{int((I[I.status.str.startswith('superseded')].n_nonfinite > 0).sum())} contain non-finite logits.", ""]
    L += ["Skipped files (non-finite logits): " + ("none." if not skipped else "")]
    L += [f"- {p}: {n} rows" for p, n in skipped]
    share = sum(got.values()) / sum(exp.values())
    L += ["", f"Found {sum(got.values())} of {sum(exp.values())} expected files ({100 * share:.0f}%)."]
    (OUT / "inventory.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if share < 0.5:
        sys.exit("fewer than half of the expected prediction files found; stopping")
    return skipped


def fine_pairs():
    classes = {}
    for ds in FINE_SETS:
        s = pd.read_csv(ROOT / "splits" / f"{ds}.csv")
        classes[ds] = {FINE.index(c) for c in s.fine.unique() if c in FINE}
    return [(a, b) for a in FINE_SETS for b in FINE_SETS if a != b and len(classes[a] & classes[b]) >= 2]


# ------------------------------------------------------------------------------------------ step 2: binary metrics
def load_binary():
    runs, skipped = {}, []
    for (bb, seed, src), (p, _) in binary_files().items():
        d, bad = finite(p)
        if bad:
            skipped.append(p)
            continue
        d["score"] = d.logit_1 - d.logit_0
        runs[(bb, seed, src)] = d
    return runs


def counts(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    tp = np.sum(w * ((p == 1) & (y == 1)))
    fn = np.sum(w * ((p == 0) & (y == 1)))
    tn = np.sum(w * ((p == 0) & (y == 0)))
    fp = np.sum(w * ((p == 1) & (y == 0)))
    return tp, fn, tn, fp


def metrics(y, s, w=None):
    p = (s > 0).astype(int)
    tp, fn, tn, fp = counts(y, p, w)
    rec1 = tp / (tp + fn) if tp + fn else np.nan
    rec0 = tn / (tn + fp) if tn + fp else np.nan
    prec1 = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fn else np.nan
    bal = np.nanmean([rec1, rec0])
    n = tp + fn + tn + fp
    if w is None:
        auc = auroc(y, s)
    else:  # bootstrap: expand by counts
        auc = auroc(np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int)))
    return {"bal_acc": bal, "defect_recall": rec1, "normal_recall": rec0, "defect_precision": prec1, "defect_f1": f1,
            "auroc": auc, "share_pred_defect": (tp + fp) / n, "share_true_defect": (tp + fn) / n}


def auroc(y, s):
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


KEYS = ["bal_acc", "defect_recall", "normal_recall", "defect_precision", "defect_f1", "auroc", "share_pred_defect",
        "share_true_defect"]


def cell_data(runs, bb, src, tgt):
    """Aligned (crop ids, y, scores[seed, bean]) for one model x pair over its seeds."""
    seeds = sorted(s for (b, s, r) in runs if b == bb and r == src)
    ds = [runs[(bb, s, src)] for s in seeds]
    g0 = ds[0][ds[0].dataset == tgt].reset_index(drop=True)
    ids = g0.crop_id.to_numpy()
    S = []
    for d in ds:
        g = d[d.dataset == tgt].set_index("crop_id").reindex(ids)
        S.append(g.score.to_numpy())
    return ids, g0.y.to_numpy(), np.stack(S), seeds


def step2(boot):
    rng = np.random.default_rng(0)
    runs = load_binary()
    ref = pd.read_csv(ROOT / "results/cross/binary_cells_ci.csv").set_index(["backbone", "source", "target"])
    rows = []
    for bb in ORDER:
        for src in BIN_SETS:
            for tgt in BIN_SETS:
                ids, y, S, seeds = cell_data(runs, bb, src, tgt)
                pt = {k: np.nanmean([metrics(y, S[j])[k] for j in range(len(seeds))]) for k in KEYS}
                members = ca.group_members(tgt, ids)
                bs = {k: [] for k in KEYS}
                for _ in range(boot):
                    pick = rng.integers(0, len(members), len(members))
                    w = np.bincount(np.concatenate([members[j] for j in pick]), minlength=len(y)).astype(float)
                    ms = [metrics(y, S[j], w) for j in range(len(seeds))]
                    for k in KEYS:
                        bs[k].append(np.nanmean([m[k] for m in ms]))
                row = {"model": bb, "source": src, "target": tgt, "role": "in_dataset_test" if src == tgt else "cross",
                       "n": len(y), "n_groups": len(members), "n_seeds": len(seeds)}
                for k in KEYS:
                    row[k] = pt[k]
                    row[k + "_lo"] = np.nanpercentile(bs[k], 2.5)
                    row[k + "_hi"] = np.nanpercentile(bs[k], 97.5)
                r0 = ref.loc[(bb, src, tgt)]
                row["bal_acc_paper"] = r0.bal_acc
                if abs(row["bal_acc"] - r0.bal_acc) > 0.001:
                    sys.exit(f"balanced accuracy mismatch {bb} {src}->{tgt}: {row['bal_acc']:.4f} vs {r0.bal_acc:.4f}")
                rows.append(row)
        print("binary metrics done:", bb, flush=True)
    M = pd.DataFrame(rows)
    M.round(4).to_csv(OUT / "binary_metrics.csv", index=False)
    summ = []
    for bb in ORDER:
        X = M[M.model == bb]
        i, c = X[X.role == "in_dataset_test"], X[X.role == "cross"]
        summ.append({"model": bb, **{f"in_{k}": i[k].mean() for k in KEYS[:6]}, **{f"cross_{k}": c[k].mean() for k in KEYS[:6]},
                     "cross_share_pred_defect": c.share_pred_defect.mean(), "cross_share_true_defect": c.share_true_defect.mean()})
    S = pd.DataFrame(summ)
    S.round(4).to_csv(OUT / "binary_metrics_summary.csv", index=False)
    f = lambda v: f"{100 * v:.1f}"  # noqa: E731
    L = ["# Binary task: precision, recall and AUROC", "",
         "Means over the 4 in-dataset cells and the 12 cross-dataset cells, each a 3-seed mean (balanced",
         "accuracy is the headline metric of the paper; it matches results/cross/binary_cells_ci.csv in every cell,",
         "checked to 0.1 point). Per-cell values with 95% group-bootstrap CIs: binary_metrics.csv.", "",
         "| Model | Bal. acc. in / unseen | Defect recall in / unseen | Normal recall in / unseen | Defect precision in / unseen | Defect F1 in / unseen | AUROC in / unseen |",
         "|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {NAME[r.model]} | {f(r.in_bal_acc)} / {f(r.cross_bal_acc)} | {f(r.in_defect_recall)} / {f(r.cross_defect_recall)} | "
                 f"{f(r.in_normal_recall)} / {f(r.cross_normal_recall)} | {f(r.in_defect_precision)} / {f(r.cross_defect_precision)} | "
                 f"{f(r.in_defect_f1)} / {f(r.cross_defect_f1)} | {r.in_auroc:.3f} / {r.cross_auroc:.3f} |")
    (OUT / "binary_metrics.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return M


# ------------------------------------------------------------------------------------------ step 3: thresholds
def fs_draw(ds, seed, k):
    """First k beans per class of the few-shot draw (src/train/fewshot_part.py draw(), binary task)."""
    sp = pd.read_csv(ROOT / "splits" / f"{ds}.csv")
    y, split = sp.binary.to_numpy(), sp.split.to_numpy()
    h = int(hashlib.md5(f"{ds}|binary|{seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    pick = []
    for c in (0, 1):
        pool = np.where(np.isin(split, ["train", "val"]) & (y == c))[0]
        pick += list(rng.permutation(pool)[:k])
    return sp.crop_id.to_numpy()[pick]


def step3(M):
    up = pd.read_csv(ROOT / "data/kaggle_upload/gope.csv", usecols=["crop_id"]).crop_id
    for ds in BIN_SETS:  # the few-shot kernels read the uploaded split files; their row order must equal splits/
        a = pd.read_csv(ROOT / "data/kaggle_upload" / f"{ds}.csv", usecols=["crop_id", "split", "binary"])
        b = pd.read_csv(ROOT / "splits" / f"{ds}.csv", usecols=["crop_id", "split", "binary"])
        assert a.equals(b), f"row order differs for {ds}"
    del up
    F = M[(M.role == "cross") & (M.auroc >= 0.80) & (M.bal_acc <= 0.65)]
    F.round(4).to_csv(OUT / "threshold_flags.csv", index=False)
    runs = load_binary()
    fs = []
    for mp in glob.glob(str(ROOT / "results/runs/cs-fs-bin-*/metrics/fs__*.json")):
        if "/._" in mp:
            continue
        r = json.load(open(mp))
        fs.append({"model": r["backbone"], "source": r["source"], "target": r["target"], "seed": r["seed"], "k": r["k"],
                   "fewshot_bal_acc": r["bal_acc"]})
    FS = pd.DataFrame(fs)
    PR = pd.read_csv(ROOT / "results/fewshot/probe_binary.csv")
    PR = PR[PR.k >= 0].rename(columns={"backbone": "model", "bal_acc": "fewshot_bal_acc"})[
        ["model", "source", "target", "seed", "k", "fewshot_bal_acc"]]
    FS = pd.concat([FS, PR])
    rows = []
    for (bb, seed, src), d in runs.items():
        ins = d[d.dataset == src]
        in_bal = ca.bal_acc(ins.y.to_numpy(), (ins.score > 0).astype(int).to_numpy())
        for tgt in BIN_SETS:
            if tgt == src:
                continue
            g = d[d.dataset == tgt].set_index("crop_id")
            te = g[g.split == "test"]
            yt, st = te.y.to_numpy(), te.score.to_numpy()
            k0 = ca.bal_acc(yt, (st > 0).astype(int))
            oracle = ca.bal_acc(yt, (st > ca.best_threshold(yt, st)).astype(int))
            row = {"model": bb, "seed": seed, "source": src, "target": tgt, "n_test": len(te), "in_bal_acc": in_bal,
                   "k0_bal_acc": k0, "oracle_bal_acc": oracle}
            for k in KS:
                lab = g.loc[fs_draw(tgt, seed, k)]
                t = ca.best_threshold(lab.y.to_numpy(), lab.score.to_numpy())
                row[f"repick_k{k}"] = ca.bal_acc(yt, (st > t).astype(int))
            rows.append(row)
    R = pd.DataFrame(rows)
    for k in KS:
        f = FS[FS.k == k][["model", "source", "target", "seed", "fewshot_bal_acc"]].rename(
            columns={"fewshot_bal_acc": f"fewshot_k{k}"})
        R = R.merge(f, on=["model", "source", "target", "seed"], how="left")
    gap = R.in_bal_acc - R.k0_bal_acc
    for k in KS:
        R[f"repick_k{k}_recovered"] = np.where(gap > 0.01, (R[f"repick_k{k}"] - R.k0_bal_acc) / gap, np.nan)
        R[f"fewshot_k{k}_recovered"] = np.where(gap > 0.01, (R[f"fewshot_k{k}"] - R.k0_bal_acc) / gap, np.nan)
    R.round(4).to_csv(OUT / "threshold_repick.csv", index=False)
    S = R.groupby("model")[[c for c in R.columns if c not in ("model", "seed", "source", "target", "n_test")]].agg(
        lambda v: v.median() if "recovered" in v.name else v.mean())
    S = S.reindex([b for b in ORDER if b in S.index])
    S.round(4).to_csv(OUT / "threshold_repick_summary.csv")
    allrec = {k: R[f"repick_k{k}_recovered"].median() for k in KS}
    ftrec = {k: R[R.model.isin(["resnet50", "swin_t", "dinov2_b14"])][f"fewshot_k{k}_recovered"].median() for k in KS}
    f = lambda v: "--" if v != v else f"{100 * v:.1f}"  # noqa: E731
    L = ["# Threshold check", "",
         f"Cells flagged (unseen dataset, AUROC >= 0.80 and balanced accuracy <= 0.65, 3-seed means): {len(F)} of "
         f"{(M.role == 'cross').sum()}.", ""]
    if len(F):
        L += ["| Model | Source -> target | AUROC | Bal. acc. | Predicted defect share | True defect share |", "|---|---|---|---|---|---|"]
        for r in F.itertuples():
            L.append(f"| {NAME[r.model]} | {DS[r.source]} -> {DS[r.target]} | {r.auroc:.3f} | {f(r.bal_acc)} | "
                     f"{f(r.share_pred_defect)} | {f(r.share_true_defect)} |")
    L += ["", "Threshold re-picked on the same k labelled target beans per class that the few-shot runs used (no",
          "training), scored on the target test split. Means over 12 pairs x 3 seeds; recovered = median share of",
          "the in-dataset minus unseen gap won back (cells with a gap above 1 point).", "",
          "| Model | Unseen (k = 0) | Re-pick k = 10 | k = 25 | k = 50 | Best threshold on test | Few-shot k = 10 | k = 25 | k = 50 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for bb, r in S.iterrows():
        L.append(f"| {NAME[bb]} | {f(r.k0_bal_acc)} | {f(r.repick_k10)} | {f(r.repick_k25)} | {f(r.repick_k50)} | "
                 f"{f(r.oracle_bal_acc)} | {f(r.fewshot_k10)} | {f(r.fewshot_k25)} | {f(r.fewshot_k50)} |")
    L += ["", "Median share of the gap recovered, all models: re-picked threshold "
          + ", ".join(f"k = {k}: {f(allrec[k])}%" for k in KS)
          + "; fine-tuned few-shot (ResNet-50, Swin-T, DINOv2-B): "
          + ", ".join(f"k = {k}: {f(ftrec[k])}%" for k in KS) + ".", ""]
    gain = {k: (R[f"repick_k{k}"] - R.k0_bal_acc).mean() for k in KS}
    L += ["**What it means.** " + threshold_paragraph(F, allrec, ftrec, gain, S)]
    (OUT / "threshold_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return R, S, F


def threshold_paragraph(F, allrec, ftrec, gain, S):
    return (f"{len(F)} unseen-dataset cells rank beans well (AUROC at least 0.80) but score at most 65% balanced "
            f"accuracy at the default cut-off, so for them the 0.5 threshold is part of the problem. Moving the "
            f"threshold with the few labelled beans that fine-tuning would use changes balanced accuracy by "
            f"{100 * gain[10]:+.1f}, {100 * gain[25]:+.1f} and {100 * gain[50]:+.1f} points on average at k = 10, 25 and "
            f"50, and recovers a median of {100 * allrec[25]:.0f}% of the gap at k = 25, against {100 * ftrec[25]:.0f}% "
            f"for fine-tuning on the same beans. Re-picking the threshold is cheap but recovers much less than "
            f"fine-tuning, in line with the paper (Section 4.2), which used random draws of 25 beans per class.")


# ------------------------------------------------------------------------------------------ step 4: fine-grained
def load_fine():
    runs = {}
    for (bb, seed, src), (p, cls) in fine_files().items():
        d, bad = finite(p)
        if bad:
            continue
        runs[(bb, seed, src)] = (cls, d)
    return runs


def fine_cell(cls, d, src, tgt):
    g = d[d.dataset == tgt]
    y = g.y.to_numpy()
    shared = [c for c in cls if (y == c).any()]
    if len(shared) < 2:
        return None
    L = g[[c for c in g.columns if c.startswith("logit_")]].to_numpy()
    keep = np.isin(y, shared)
    cols = [cls.index(c) for c in shared]
    pred = np.array(shared)[L[keep][:, cols].argmax(1)]
    return g.crop_id.to_numpy()[keep], y[keep], pred, shared


def perclass(y, p, shared):
    out = []
    for c in shared:
        tp = ((p == c) & (y == c)).sum()
        fn = ((p != c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        out.append({"class": FINE[c], "support": int((y == c).sum()),
                    "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan,
                    "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else np.nan})
    return out


def step4():
    runs = load_fine()
    cells = {}
    for (bb, seed, src), (cls, d) in runs.items():
        for tgt in FINE_SETS:
            c = fine_cell(cls, d, src, tgt)
            if c is not None:
                cells.setdefault((bb, src, tgt), []).append((seed, *c))
    # model choice: mean over unseen cells of the seed-mean shared-class macro F1
    score = {}
    for (bb, src, tgt), items in cells.items():
        if src == tgt:
            continue
        f1 = np.mean([np.nanmean([r["f1"] for r in perclass(y, p, sh)]) for _, _, y, p, sh in items])
        score.setdefault(bb, []).append(f1)
    mf1 = {bb: float(np.mean(v)) for bb, v in score.items()}
    best_ft = max([b for b in mf1 if b in FINETUNED], key=mf1.get)
    best_fz = max([b for b in mf1 if b not in FINETUNED], key=mf1.get)
    pd.Series(mf1).rename("mean_unseen_macro_f1").reindex([b for b in ORDER if b in mf1]).round(4).to_csv(
        OUT / "fine_model_choice.csv")
    print("best fine-tuned", best_ft, "best frozen", best_fz, {k: round(v, 4) for k, v in mf1.items()})
    pairs = {}
    for bb in (best_ft, best_fz):
        rows = []
        for (b, src, tgt), items in sorted(cells.items()):
            if b != bb:
                continue
            shared = items[0][4]
            per_seed = [pd.DataFrame(perclass(y, p, sh)) for _, _, y, p, sh in items]
            P = pd.concat(per_seed).groupby("class", sort=False)[["precision", "recall", "f1"]].mean()
            sup = per_seed[0].set_index("class").support
            ba = np.mean([np.nanmean(pc.recall) for pc in per_seed])
            k = len(shared)
            for c in P.index:
                rows.append({"model": bb, "source": src, "target": tgt, "role": "in_dataset_test" if src == tgt else "cross",
                             "k_shared": k, "class": c, "support": int(sup[c]), "precision": P.loc[c, "precision"],
                             "recall": P.loc[c, "recall"], "f1": P.loc[c, "f1"], "cell_bal_acc": ba,
                             "cell_bal_acc_cc": (ba - 1 / k) / (1 - 1 / k), "n_seeds": len(items)})
            # confusion: counts pooled over seeds, rows normalised
            C = np.zeros((k, k))
            for _, _, y, p, sh in items:
                for i, a in enumerate(sh):
                    for j, b2 in enumerate(sh):
                        C[i, j] += ((y == a) & (p == b2)).sum()
            Cn = C / C.sum(1, keepdims=True)
            names = [FINE[c] for c in shared]
            pd.DataFrame(Cn, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names]).round(4).to_csv(
                OUT / f"confusion_{bb}_{src}-to-{tgt}.csv")
            plot_confusion(Cn, names, OUT / f"confusion_{bb}_{src}-to-{tgt}.png",
                           f"{NAME[bb]}: {DS[src]} to {DS[tgt]}", int(C.sum() / len(items)))
            pairs[(bb, src, tgt)] = (Cn, names)
        pd.DataFrame(rows).round(4).to_csv(OUT / f"perclass_{bb}.csv", index=False)
    return best_ft, best_fz, pairs


def plot_confusion(Cn, names, path, title, n):
    k = len(names)
    fig, ax = plt.subplots(figsize=(1.1 * k + 1.6, 1.0 * k + 1.2), dpi=200)
    ax.imshow(100 * Cn, vmin=0, vmax=100, cmap=CMAP)
    for i in range(k):
        for j in range(k):
            v = 100 * Cn[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white" if v > 55 else "black")
    ax.set_xticks(range(k), [CLASS[c] for c in names], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(k), [CLASS[c] for c in names], fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{title} (n = {n:,}; rows sum to 100%)", fontsize=8, loc="left")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])


def choose_pairs(best_ft):
    P = pd.read_csv(OUT / f"perclass_{best_ft}.csv")
    cell = P.groupby(["source", "target", "role"]).agg(cc=("cell_bal_acc_cc", "first"), k=("k_shared", "first"),
                                                         n=("support", "sum")).reset_index()
    ins = cell[cell.role == "in_dataset_test"].set_index("source").cc
    X = cell[cell.role == "cross"].copy()
    X["drop"] = X.source.map(ins) - X.cc
    # close / distant: smallest / largest drop among pairs without Gope (Gope pairs carry the label-definition
    # shift and are chosen separately: the Gope pair with the most shared classes, then the most beans)
    nong = X[(X.source != "gope") & (X.target != "gope")]
    close = nong.loc[nong["drop"].idxmin()]
    far = nong.loc[nong["drop"].idxmax()]
    gp = X[((X.source == "gope") | (X.target == "gope"))].sort_values(["k", "n"], ascending=False).iloc[0]
    X.round(4).to_csv(OUT / "fine_pair_drops.csv", index=False)
    return close, far, gp, X


def step4_summary(best_ft, best_fz, close, far, gp):
    L = ["# Fine-grained task: which defect classes survive a change of dataset", "",
         f"Models: best fine-tuned = {NAME[best_ft]}, best frozen = {NAME[best_fz]} (highest mean shared-class macro F1",
         "on unseen datasets; fine_model_choice.csv). Classes scored on the classes shared by the source model and",
         "the target, argmax over the shared classes, as in the paper. Recall is the share of beans of a class that",
         "the model puts in that class.", ""]
    for bb in (best_ft, best_fz):
        P = pd.read_csv(OUT / f"perclass_{bb}.csv")
        ins = P[P.role == "in_dataset_test"].groupby("class").recall.mean()
        cr = P[P.role == "cross"].groupby("class").agg(recall=("recall", "mean"), cells=("recall", "size"),
                                                         beans=("support", "sum"))
        T = cr.join(ins.rename("in_recall"))
        T["drop"] = T.in_recall - T.recall
        T = T.sort_values("recall", ascending=False)
        L += [f"## {NAME[bb]}: classes from most to least robust (mean recall on unseen datasets)", "",
              "| Class | Recall in-dataset | Recall unseen | Drop (points) | Unseen cells | Beans scored |", "|---|---|---|---|---|---|"]
        for c, r in T.iterrows():
            L.append(f"| {CLASS[c]} | {100 * r.in_recall:.1f} | {100 * r.recall:.1f} | {100 * r['drop']:.1f} | {int(r.cells)} | {int(r.beans):,} |")
        L += ["", "Main confusions on unseen datasets (largest wrong share per true class and pair, 20% or more):", ""]
        conf = []
        for f in sorted(OUT.glob(f"confusion_{bb}_*-to-*.csv")):
            src, tgt = f.stem.split(f"confusion_{bb}_")[1].split("-to-")
            if src == tgt:
                continue
            C = pd.read_csv(f, index_col=0)
            for t in C.index:
                row = C.loc[t].drop(f"pred_{t[5:]}")
                if row.max() >= 0.20:
                    conf.append((row.max(), t[5:], row.idxmax()[5:], src, tgt))
        for v, a, b, src, tgt in sorted(conf, reverse=True)[:12]:
            L.append(f"- {DS[src]} to {DS[tgt]}: {CLASS[a].lower()} beans are called {CLASS[b].lower()} in {100 * v:.0f}% of cases.")
        L.append("")
    L += ["## Pairs chosen for the paper", ""]
    for tag, r in (("Close pair (smallest drop)", close), ("Distant pair (largest drop)", far),
                   ("Label-definition shift (Gope pair)", gp)):
        L.append(f"- {tag}: {DS[r.source]} to {DS[r.target]}, {int(r.k)} shared classes, chance-corrected balanced "
                 f"accuracy {r.cc:.2f} (drop {r['drop']:.2f} from the source's in-dataset score).")
    (OUT / "perclass_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------ step 5: calibration
def ece(y, s, bins=BINS):
    p1 = 1 / (1 + np.exp(-np.clip(s, -50, 50)))
    pred = (s > 0).astype(int)
    conf = np.where(pred == 1, p1, 1 - p1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)  # top-label confidence of a two-class softmax lies in [0.5, 1]
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    e, rel = 0.0, []
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
            rel.append((b, conf[m].mean(), corr[m].mean(), int(m.sum())))
    return e, rel


def step5(M):
    runs = load_binary()
    rows = []
    for (bb, seed, src), d in runs.items():
        for tgt in BIN_SETS:
            g = d[d.dataset == tgt]
            e, _ = ece(g.y.to_numpy(), g.score.to_numpy())
            rows.append({"model": bb, "seed": seed, "source": src, "target": tgt,
                         "role": "in_dataset_test" if src == tgt else "cross", "n": len(g), "ece": e})
    E = pd.DataFrame(rows)
    cell = E.groupby(["model", "source", "target", "role"]).ece.mean().reset_index()
    summ = cell.groupby(["model", "role"]).ece.mean().unstack("role").reindex(ORDER)
    summ.columns = ["ece_unseen", "ece_in_dataset"] if list(summ.columns) == ["cross", "in_dataset_test"] else summ.columns
    cell.round(4).to_csv(OUT / "calibration.csv", index=False)
    summ.round(4).to_csv(OUT / "calibration_summary.csv")
    print(summ.round(3).to_string())
    # reliability diagram: best model on unseen data (highest mean unseen balanced accuracy), in-dataset vs its
    # largest-drop pair
    X = M[M.role == "cross"].groupby("model").bal_acc.mean()
    best = X.idxmax()
    B = M[(M.model == best)]
    ins = B[B.role == "in_dataset_test"].set_index("source").bal_acc
    C = B[B.role == "cross"].copy()
    C["drop"] = C.source.map(ins) - C.bal_acc
    far = C.loc[C["drop"].idxmax()]
    fig, ax = plt.subplots(figsize=(3.6, 3.4), dpi=300)
    ax.plot([0.5, 1], [0.5, 1], color="#6b6a63", lw=0.8, ls=":")
    for tgt, lab, col, mk in ((far.source, f"In-dataset ({DS[far.source]} test split)", "#2a78d6", "o"),
                              (far.target, f"Unseen ({DS[far.source]} to {DS[far.target]})", "#eb6834", "s")):
        ys, ss = [], []
        for seed in (1, 2, 3):
            g = runs[(best, seed, far.source)]
            g = g[g.dataset == tgt]
            ys.append(g.y.to_numpy())
            ss.append(g.score.to_numpy())
        e, rel = ece(np.concatenate(ys), np.concatenate(ss))
        rr = np.array([(c, a) for _, c, a, n in rel if n >= 20])
        ax.plot(rr[:, 0], rr[:, 1], marker=mk, color=col, lw=1.4, ms=4, label=f"{lab}, ECE {100 * e:.1f}")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Confidence of the predicted class")
    ax.set_ylabel("Share correct")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / f"reliability_{best}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"reliability_{best}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summ, best, far


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--step", default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = a.step
    if st in ("all", "1"):
        step1()
    if st == "1":
        return
    if st in ("all", "2"):
        M = step2(a.boot)
    elif st in ("3", "5"):
        M = pd.read_csv(OUT / "binary_metrics.csv")
    if st in ("all", "3"):
        step3(M)
    if st in ("all", "4"):
        best_ft, best_fz, _ = step4()
        close, far, gp, _ = choose_pairs(best_ft)
        step4_summary(best_ft, best_fz, close, far, gp)
    if st in ("all", "5"):
        step5(M)


if __name__ == "__main__":
    main()
