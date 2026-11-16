"""RQ2 summary: few-shot curves and the practical rule (labelled target beans per class needed to reach 95% of
the in-dataset balanced accuracy on that target).

Usage: python src/eval/fewshot_rule.py <task>
Inputs: results/fewshot/probe_<task>.csv (frozen probes) and results/runs/cs-fs-*/metrics (fine-tuned).
Reference per backbone and target: the same backbone trained on the full target training split (in-dataset
test score; probes: k = -1 rows; fine-tuned: results/cross/<task> cells). Fine task: chance-corrected scores
with k_shared classes are used for both curve and reference.
Writes results/fewshot/curve_<task>.csv (mean, sd over seeds and sources) and rule_<task>.csv.
"""
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/fewshot"


def main(task):
    P = pd.read_csv(OUT / f"probe_{task}.csv")
    ref = P[P.k == -1].set_index(["backbone", "target"]).bal_acc
    P = P[P.k >= 0].copy()
    rows = []
    for mp in glob.glob(str(ROOT / f"results/runs/cs-fs-{'bin' if task == 'binary' else 'fine'}-s*/metrics/*.json")):
        if pathlib.Path(mp).name.startswith("._"):
            continue
        r = json.load(open(mp))
        rows.append({"backbone": r["backbone"], "task": task, "source": r["source"], "target": r["target"], "k": r["k"],
                     "seed": r["seed"], "k_shared": len(r["shared_classes"]), "bal_acc": r["bal_acc"]})
    F = pd.DataFrame(rows)
    if len(F):
        cells = pd.read_csv(ROOT / f"results/cross/{'binary_cells' if task == 'binary' else 'fine_cells'}.csv")
        cells = cells[cells.backbone.isin(F.backbone.unique())]  # probes keep their own k = -1 reference
        ins = cells[cells.role == "in_dataset_test"].groupby(["backbone", "target"]).bal_acc.mean()
        ref = pd.concat([ref, ins])
    A = pd.concat([P, F], ignore_index=True)
    if task == "fine":
        A["score"] = (A.bal_acc - 1 / A.k_shared) / (1 - 1 / A.k_shared)
    else:
        A["score"] = A.bal_acc
    A["ref"] = [ref.get((b, t), np.nan) for b, t in zip(A.backbone, A.target)]
    if task == "fine":  # reference chance-corrected with the same k_shared as the cell
        A["ref"] = (A.ref - 1 / A.k_shared) / (1 - 1 / A.k_shared)
    A["rel"] = A.score / A.ref
    C = A.groupby(["backbone", "k"]).agg(score=("score", "mean"), score_sd=("score", "std"), rel=("rel", "mean"),
                                         n=("score", "size")).reset_index()
    C.round(4).to_csv(OUT / f"curve_{task}.csv", index=False)
    # rule: smallest k whose mean relative score (over seeds) reaches 0.95, per backbone x source x target
    R = []
    for (bb, src, tgt), g in A.groupby(["backbone", "source", "target"]):
        m = g.groupby("k").rel.mean()
        hit = [k for k in sorted(m.index) if m[k] >= 0.95]
        R.append({"backbone": bb, "source": src, "target": tgt, "k95": hit[0] if hit else np.nan,
                  "rel_at_k0": m.get(0, np.nan), "rel_at_k200": m.get(200, np.nan)})
    R = pd.DataFrame(R)
    R.round(3).to_csv(OUT / f"rule_{task}.csv", index=False)
    S = R.groupby("backbone").agg(median_k95=("k95", "median"), share_reached=("k95", lambda x: x.notna().mean()),
                                  rel_k0=("rel_at_k0", "mean"), rel_k200=("rel_at_k200", "mean")).round(3)
    S.to_csv(OUT / f"rule_{task}_summary.csv")
    print(C.pivot(index="backbone", columns="k", values="score").round(3).to_string())
    print(S.to_string())
    print(R.groupby("target").k95.median())


if __name__ == "__main__":
    main(sys.argv[1])
