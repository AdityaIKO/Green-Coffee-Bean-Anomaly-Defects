"""Frozen-backbone linear probes on cached embeddings (CPU).

Usage: python src/eval/linear_probe.py <emb_dir> <task> <seed> [backbone ...]
For each source: L2-normalised features, logistic regression with balanced class weights, C chosen
on source val macro F1 from a fixed grid. Writes metrics JSON in the same format as the training
kernels to results/runs/linear_probe/metrics/ and logits to .../preds/.
"""
import csv
import gzip
import json
import pathlib
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"],
         "fine": ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]}
FINE = ["normal", "peaberry", "black", "cherry", "sour_brown", "broken", "other_defect"]
CS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
OUT = ROOT / "results/runs/linear_probe"


def splits(ds, task):
    rows = list(csv.DictReader(open(ROOT / "splits" / f"{ds}.csv")))
    y = np.array([int(r["binary"]) if task == "binary" else (FINE.index(r["fine"]) if r["fine"] in FINE else -1)
                  for r in rows])
    return [r["crop_id"] for r in rows], np.array([r["split"] for r in rows]), y


def main(emb_dir, task, seed, backbones):
    seed = int(seed)
    for bb in backbones:
        z = np.load(pathlib.Path(emb_dir) / f"{bb}.npz")
        E = z["emb"].astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
        pos = {i: k for k, i in enumerate(z["ids"].tolist())}
        S = {}
        for ds in TASKS[task]:
            ids, sp, y = splits(ds, task)
            S[ds] = (ids, sp, y, E[[pos[i] for i in ids]])
        for src in TASKS[task]:
            ids, sp, y, X = S[src]
            classes = sorted({int(c) for c in y[(sp == "train") & (y >= 0)]})
            tr, va = (sp == "train") & np.isin(y, classes), (sp == "val") & np.isin(y, classes)
            best = (-1, None, None)
            for C in CS:
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)
                clf.fit(X[tr], y[tr])
                f = f1_score(y[va], clf.predict(X[va]), average="macro")
                if f > best[0]:
                    best = (f, C, clf)
            f_val, C, clf = best
            name = f"{task}__{src}__{bb}_linear__s{seed}"
            res = {"run": name, "backbone": f"{bb}_linear", "task": task, "source": src, "seed": seed,
                   "classes": [FINE[c] for c in classes] if task == "fine" else ["normal", "defect"],
                   "best_val_macro_f1": round(float(f_val), 4), "C": C, "eval": {}}
            (OUT / "preds").mkdir(parents=True, exist_ok=True)
            with gzip.open(OUT / "preds" / f"{name}.csv.gz", "wt", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["crop_id", "dataset", "split", "y"] + [f"logit_{c}" for c in range(len(classes))])
                for ds in TASKS[task]:
                    ids_d, sp_d, y_d, X_d = S[ds]
                    idx = np.where(sp_d == "test")[0] if ds == src else np.arange(len(ids_d))
                    lg = clf.decision_function(X_d[idx])
                    if lg.ndim == 1:
                        lg = np.stack([-lg / 2, lg / 2], 1)
                    for i, row in zip(idx, lg):
                        w.writerow([ids_d[i], ds, sp_d[i], int(y_d[i])] + [f"{v:.4f}" for v in row])
                    ok = np.isin(y_d[idx], classes)
                    if not ok.sum():
                        continue
                    yt, pt = y_d[idx][ok], np.array(classes)[lg[ok].argmax(1)]
                    e = {"role": "in_dataset_test" if ds == src else "cross_all", "n": int(ok.sum()),
                         "macro_f1": round(float(f1_score(yt, pt, average="macro", labels=sorted(set(yt)))), 4),
                         "bal_acc": round(float(balanced_accuracy_score(yt, pt)), 4),
                         "acc": round(float((yt == pt).mean()), 4)}
                    if ds != src:
                        te = sp_d[idx][ok] == "test"
                        e["test_split"] = {"n": int(te.sum()),
                                           "macro_f1": round(float(f1_score(yt[te], pt[te], average="macro",
                                                                            labels=sorted(set(yt[te])))), 4),
                                           "bal_acc": round(float(balanced_accuracy_score(yt[te], pt[te])), 4)}
                    res["eval"][ds] = e
            (OUT / "metrics").mkdir(parents=True, exist_ok=True)
            json.dump(res, open(OUT / "metrics" / f"{name}.json", "w"), indent=1)
            print(name, "C", C, {d: (v["macro_f1"], v["bal_acc"]) for d, v in res["eval"].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or ["dinov2_s14", "dinov2_b14", "clip_b16"])
