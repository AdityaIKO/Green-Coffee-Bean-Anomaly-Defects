"""RQ2 few-shot curves for frozen linear probes (CPU, cached embeddings).

Usage: python src/eval/fewshot_probe.py <task>
k = 0: probe trained on the source (C on source val), scored on the target test split.
k > 0: probe trained on k labelled target beans per class only (target train+val pool). The draws are the
same nested draws as the GPU few-shot kernels (src/train/fewshot_part.py: md5(ds|task|seed), one permutation
per class, first k). C chosen by 3-fold CV inside the k-shot sample from {0.1, 1, 10, 100}.
Fine task: shared classes only; argmax over shared classes. Writes results/fewshot/probe_<task>.csv and per-bean predictions probe_<task>_preds.csv.gz.
"""
import csv
import hashlib
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[2]
TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"],
         "fine": ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]}
FINE = ["normal", "peaberry", "black", "cherry", "sour_brown", "broken", "other_defect"]
KS = [0, 10, 25, 50, 100, 200]
CS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def splits(ds, task):
    rows = list(csv.DictReader(open(ROOT / "splits" / f"{ds}.csv")))
    y = np.array([int(r["binary"]) if task == "binary" else (FINE.index(r["fine"]) if r["fine"] in FINE else -1)
                  for r in rows])
    return [r["crop_id"] for r in rows], np.array([r["split"] for r in rows]), y


def draw(ds, task, sp, y, classes, seed):
    h = int(hashlib.md5(f"{ds}|{task}|{seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    return {c: rng.permutation(np.where(np.isin(sp, ["train", "val"]) & (y == c))[0]) for c in classes}


def bal_acc(y, p, classes):
    return float(np.mean([(p[y == c] == c).mean() for c in classes if (y == c).any()]))


def fit_cv(X, y):
    best, bc = -1, 1.0
    n_min = np.bincount(y).max() if len(y) else 0
    folds = min(3, min(np.bincount(y)[np.unique(y)]))
    if folds >= 2:
        for C in (0.1, 1.0, 10.0, 100.0):
            sc = []
            for tr, te in StratifiedKFold(folds, shuffle=True, random_state=0).split(X, y):
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X[tr], y[tr])
                sc.append(f1_score(y[te], m.predict(X[te]), average="macro"))
            if np.mean(sc) > best:
                best, bc = np.mean(sc), C
    return LogisticRegression(C=bc, class_weight="balanced", max_iter=3000).fit(X, y), bc


def main(task):
    rows, preds = [], []  # preds: per-bean predictions for the bootstrap CIs in fewshot_ci.py
    for bb in ("dinov2_s14", "dinov2_b14", "clip_b16"):
        z = np.load(ROOT / "results/runs/cs-embed/emb" / f"{bb}.npz")
        E = z["emb"].astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
        pos = {i: k for k, i in enumerate(z["ids"].tolist())}
        S = {ds: (*splits(ds, task),) for ds in TASKS[task]}
        X = {ds: E[[pos[i] for i in S[ds][0]]] for ds in TASKS[task]}
        # source probes (k = 0) and in-dataset references
        src_models = {}
        for src in TASKS[task]:
            _, sp, y = S[src]
            cls = sorted({int(c) for c in y[(sp == "train") & (y >= 0)]})
            tr, va, te = [(sp == s) & np.isin(y, cls) for s in ("train", "val", "test")]
            best = (-1, None)
            for C in CS:
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X[src][tr], y[tr])
                f = f1_score(y[va], m.predict(X[src][va]), average="macro")
                if f > best[0]:
                    best = (f, m)
            src_models[src] = (cls, best[1])
            ba = bal_acc(y[te], best[1].predict(X[src][te]), cls)
            dref = best[1].decision_function(X[src][te])
            if dref.ndim == 1:
                dref = np.stack([-dref, dref], 1)
            ids_te = np.asarray(S[src][0])[te]
            for i, yy, row in zip(ids_te, y[te], dref):  # reference: scores per class, so any class subset can be scored
                preds.append({"backbone": f"{bb}_linear", "source": src, "target": src, "k": -1, "seed": 0, "crop_id": i,
                              "y": int(yy), "pred": -1, **{f"score_{c}": round(float(v), 4) for c, v in zip(best[1].classes_, row)}})
            rows.append({"backbone": f"{bb}_linear", "task": task, "source": src, "target": src, "k": -1, "seed": 0,
                         "k_shared": len(cls), "n_labelled": int(tr.sum()), "bal_acc": ba})
        for src in TASKS[task]:
            cls_s, msrc = src_models[src]
            for tgt in TASKS[task]:
                if tgt == src:
                    continue
                _, sp, y = S[tgt]
                shared = [c for c in cls_s if (y == c).any()]
                if len(shared) < 2:
                    continue
                te = np.where((sp == "test") & np.isin(y, shared))[0]
                yte = y[te]
                for seed in (1, 2, 3):
                    order = draw(tgt, task, sp, y, shared, seed)
                    for k in KS:
                        if k == 0:
                            cols = [list(msrc.classes_).index(c) for c in shared]
                            dfun = msrc.decision_function(X[tgt][te])
                            if dfun.ndim == 1:
                                dfun = np.stack([-dfun, dfun], 1)
                            pred = np.array(shared)[dfun[:, cols].argmax(1)]
                            n_lab, C = 0, None
                        else:
                            tr = np.concatenate([order[c][:k] for c in shared])
                            m, C = fit_cv(X[tgt][tr], y[tr])
                            pred = m.predict(X[tgt][te])
                            n_lab = len(tr)
                        rows.append({"backbone": f"{bb}_linear", "task": task, "source": src, "target": tgt, "k": k,
                                     "seed": seed, "k_shared": len(shared), "n_labelled": n_lab, "C": C,
                                     "bal_acc": bal_acc(yte, pred, shared)})
                        ids_te = np.asarray(S[tgt][0])[te]
                        preds += [{"backbone": f"{bb}_linear", "source": src, "target": tgt, "k": k, "seed": seed,
                                   "crop_id": i, "y": int(yy), "pred": int(pp)} for i, yy, pp in zip(ids_te, yte, pred)]
            print(bb, src, "done", flush=True)
    out = ROOT / "results/fewshot"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out / f"probe_{task}.csv", index=False)
    pd.DataFrame(preds).to_csv(out / f"probe_{task}_preds.csv.gz", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
