"""RQ4: SNI 01-2907-2008 batch defect value with split-conformal intervals, in-domain and under dataset shift.

Usage: python src/conformal/batch_grading.py
Per bean: true SNI weight from its original labels (labelmap sni_truth; multi-defect beans take the largest
weight, with the black+broken = 1/2 and sour+broken = 1/5 rules), predicted weight = expected weight under the
fine model's softmax (fine_classes sni_weight; other_defect = mean true weight of other_defect beans in the
source training split). Sources with a normal class: Gope and j4ckdev (fine task), every backbone and seed.
Batches: N = 1800 beans (about 300 g of green coffee), defect share f ~ U(0, 0.3); normal and defect beans
drawn with replacement from the evaluation pool. Batch value V = sum of weights (SNI defect value per 300 g).
Bias-corrected split conformal (alpha = 0.1): V_hat + median calibration residual, half-width = conformal\nquantile of |residual - median| over 1000 calibration batches, 2000 evaluation batches.
Settings: in-domain (calibration and evaluation lots drawn independently from the source test split), cross (calibrated on the
source, evaluated on the target), recalibrated (calibrated on k = 10, 25, 50 labelled target beans per class,
nested draws seeded as in RQ2, evaluated on the target test split).
Grade sets: every SNI grade (1, 2, 3, 4, 5, 6; Arabica scale) whose value range meets the interval. Writes results/conformal/.
"""
import csv
import glob
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/conformal"
FINE = ["normal", "peaberry", "black", "cherry", "sour_brown", "broken", "other_defect"]
N, ALPHA, N_CAL, N_EVAL, F_MAX = 1800, 0.1, 1000, 2000, 0.3
# SNI 01-2907-2008 Table 6 (defect value per 300 g): 1 <= 11, 2: 12-25, 3: 26-44, 4: 45-80, 5: 81-150, 6: 151-225.
# Arabica scale: the note under Table 6 says Arabica grade 4 is not split; 4a (45-60) and 4b (61-80) apply to
# Robusta only. Gope and j4ckdev (the grading sources) are graded on the Arabica scale. Bins are widened by 0.5 so
# fractional lot values fall into exactly one grade.
GRADES_FULL = [("1", -1e9, 11.5), ("2", 11.5, 25.5), ("3", 25.5, 44.5), ("4", 44.5, 80.5), ("5", 80.5, 150.5),
               ("6", 150.5, 1e9)]
SOURCES = ["gope", "j4ckdev_colombia"]


def true_weights(ds, LM):
    idx = pd.read_csv(ROOT / f"data/crops/index_{ds}.csv")
    t = LM["sni_truth"][ds]
    if ds == "gope":
        single = t["single"]

        def w(lab):
            s = set(lab.split("|"))
            if {"black", "broken"} <= s:
                return 0.5
            if {"sour", "broken"} <= s and "black" not in s:
                return 0.2
            return max(single[x] for x in s)
        return dict(zip(idx.crop_id, idx.orig_label.map(w)))
    return dict(zip(idx.crop_id, idx.orig_label.map(lambda lab: float(t.get(lab, 0)))))


def grade_of(v):
    for g, lo, hi in GRADES_FULL:
        if lo <= v < hi:
            return g
    return "6"


def grade_set(lo, hi):
    return [g for g, a, b in GRADES_FULL if hi >= a and lo < b]


def draw_idx(ds, task_y, split, classes, seed):
    h = int(hashlib.md5(f"{ds}|fine|{seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    return {c: rng.permutation(np.where(np.isin(split, ["train", "val"]) & (task_y == c))[0]) for c in classes}


def batches(rng, wt, wp, normal, defect, n):
    """Return true and predicted batch values for n simulated batches."""
    V, Vh = np.empty(n), np.empty(n)
    for b in range(n):
        nd = int(round(rng.uniform(0, F_MAX) * N))
        i = np.concatenate([rng.choice(normal, N - nd), rng.choice(defect, nd)]) if nd else rng.choice(normal, N)
        V[b], Vh[b] = wt[i].sum(), wp[i].sum()
    return V, Vh


def evaluate(rng, cal, ev):
    Vc, Vhc = cal
    b = np.median(Vc - Vhc)                     # bias correction learned on the calibration lots
    q = np.quantile(np.abs(Vc - Vhc - b), min(1.0, (1 - ALPHA) * (1 + 1 / len(Vc))))
    V, Vh = ev
    Vh = Vh + b
    lo, hi = Vh - q, Vh + q
    cover = ((V >= lo) & (V <= hi)).mean()
    gs = [grade_set(a, b) for a, b in zip(lo, hi)]
    gtrue = [grade_of(v) for v in V]
    return {"q": q, "coverage": cover, "width": 2 * q, "mae": np.abs(V - Vh).mean(),
            "bias": (Vh - V).mean(), "grade_set_size": np.mean([len(s) for s in gs]),
            "grade_coverage": np.mean([g in s for g, s in zip(gtrue, gs)]),
            "grade_acc_point": np.mean([grade_of(a) == g for a, g in zip(Vh, gtrue)])}


def main():
    LM = yaml.safe_load(open(ROOT / "labelmap/label_map.yaml"))
    sw = {c: v["sni_weight"] for c, v in LM["fine_classes"].items()}
    W = {ds: true_weights(ds, LM) for ds in SOURCES}
    rows = []
    for mp in sorted(glob.glob(str(ROOT / "results/runs/*/metrics/fine__*.json"))):
        if "smoke" in mp or pathlib.Path(mp).name.startswith("._"):
            continue
        r = json.load(open(mp))
        if r.get("variant", "none") != "none" or r["source"] not in SOURCES:
            continue
        bb, seed, src = r["backbone"], r["seed"], r["source"]
        d = pd.read_csv(pathlib.Path(mp).parent.parent / "preds" / (pathlib.Path(mp).stem + ".csv.gz"))
        cls = r["classes"]
        L = d[[f"logit_{i}" for i in range(len(cls))]].to_numpy()
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        # other_defect weight = mean true weight of other_defect beans in the source training split
        sp_src = pd.read_csv(ROOT / f"splits/{src}.csv")
        od = sp_src[(sp_src.split == "train") & (sp_src.fine == "other_defect")].crop_id
        w_od = float(np.mean([W[src][c] for c in od])) if len(od) else 0.0
        wvec = np.array([w_od if c == "other_defect" else float(sw[c]) for c in cls])
        d["wp"] = P @ wvec
        rng = np.random.default_rng(1000 * seed + SOURCES.index(src))
        for tgt in SOURCES:
            g = d[d.dataset == tgt].reset_index(drop=True)
            g["wt"] = g.crop_id.map(W[tgt]).astype(float)
            g = g[g.wt.notna()].reset_index(drop=True)
            fine_y = g.y.to_numpy()
            wt, wp = g.wt.to_numpy(), g.wp.to_numpy()
            normal_mask = wt == 0
            if tgt == src:  # in-domain: calibration and evaluation lots are exchangeable draws from the source test split
                allb = np.arange(len(g))
                pools = {"cal": allb, "ev": allb}
            else:
                te = np.where(g.split == "test")[0]
                pools = {"ev": te}
            ev_n = pools["ev"][normal_mask[pools["ev"]]]
            ev_d = pools["ev"][~normal_mask[pools["ev"]]]
            if len(ev_n) < 5 or len(ev_d) < 5:
                continue
            ev = batches(rng, wt, wp, ev_n, ev_d, N_EVAL)
            settings = []
            if tgt == src:
                cal_p = pools["cal"]
                settings.append(("in_domain", 0, cal_p, wt, wp))
            else:
                # calibrate on the source (its own test split, as in-domain)
                s = d[d.dataset == src].reset_index(drop=True)
                s["wt"] = s.crop_id.map(W[src]).astype(float)
                s = s[s.wt.notna()].reset_index(drop=True)
                settings.append(("cross_source_calibrated", 0, np.arange(len(s)), s.wt.to_numpy(), s.wp.to_numpy()))
                order = draw_idx(tgt, fine_y, g.split.to_numpy(), sorted(set(fine_y[fine_y >= 0])), seed)
                for k in (10, 25, 50):
                    idx = np.concatenate([o[:k] for o in order.values()])
                    settings.append(("cross_recalibrated", k, idx, wt, wp))
            for name, k, cal_p, cwt, cwp in settings:
                cn, cd = cal_p[cwt[cal_p] == 0], cal_p[cwt[cal_p] > 0]
                if len(cn) < 2 or len(cd) < 2:
                    continue
                cal = batches(rng, cwt, cwp, cn, cd, N_CAL)
                rows.append({"backbone": bb, "seed": seed, "source": src, "target": tgt, "setting": name, "k": k,
                             **evaluate(rng, cal, ev)})
        print(bb, seed, src, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "batch_grading_runs.csv", index=False)
    S = R.groupby(["backbone", "setting", "k"])[["coverage", "width", "mae", "bias", "grade_set_size", "grade_coverage",
                                                 "grade_acc_point"]].mean().round(3)
    S.to_csv(OUT / "batch_grading_summary.csv")
    print(S.to_string())


if __name__ == "__main__":
    main()
