"""Training-mode control: frozen ImageNet ResNet-50 with the same linear head as the foundation probes.

Usage: python src/eval/probe_control.py
Separates the backbone from the training mode. The main grid compares fine-tuned ResNet-50 with frozen DINOv2,
which changes both at once. This control adds frozen ResNet-50 (resnet50.a1_in1k, the weights the fine-tuned
ResNet-50 started from; embeddings from kaggle/runs/cs-embed-r50) with the identical probe recipe
(src/eval/linear_probe.py), binary task, three seeds.

Kept apart from results/runs/ so the 8-backbone grid and its 28-pair Holm family stay unchanged. Two planned
comparisons, Holm-corrected over these two only, on the 12 seed-averaged source-target cells:
  resnet50_linear vs resnet50           (same backbone, frozen vs fine-tuned)
  resnet50_linear vs dinov2_b14_linear  (same training mode, ImageNet vs DINOv2 features)
Writes results/control/: r50_probe_cells.csv, r50_probe_drop.csv, r50_probe_tests.csv.
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import cross_analysis as ca  # noqa: E402
import linear_probe as lp  # noqa: E402

OUT = ROOT / "results/control"
RUN = OUT / "r50_probe"
EMB = ROOT / "results/runs/cs-embed-r50/emb"
REF = ["resnet50", "dinov2_b14", "dinov2_b14_linear", "clip_b16_linear"]


def tests(X):
    """Wilcoxon signed-rank on paired cells with matched-pairs rank-biserial (as src/eval/stats_backbones.py)."""
    rows = []
    for a, b in itertools.combinations(X.columns, 2):
        d = (X[a] - X[b]).dropna()
        nz = d[d != 0]
        r = np.sign(nz) * pd.Series(np.abs(nz)).rank().to_numpy()
        rows.append({"a": a, "b": b, "n": len(d), "median_diff_points": round(100 * d.median(), 2),
                     "mean_diff_points": round(100 * d.mean(), 2),
                     "rank_biserial": round(r.sum() / pd.Series(np.abs(nz)).rank().sum(), 3),
                     "p": wilcoxon(d).pvalue})
    return pd.DataFrame(rows)


def main():
    lp.OUT = RUN
    for seed in (1, 2, 3):
        lp.main(str(EMB), "binary", str(seed), ["resnet50"])
    cells = []
    for p in sorted((RUN / "preds").glob("binary__*.csv.gz")):
        src, bb, seed = p.name[:-7].split("__")[1:]
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        for tgt, g in d.groupby("dataset"):
            y, s = g.y.to_numpy(), g.score.to_numpy()
            pr = (s > 0).astype(int)
            cells.append({"backbone": bb, "seed": int(seed[1:]), "source": src, "target": tgt,
                          "role": "in_dataset_test" if tgt == src else "cross", "n": len(g),
                          "auroc": ca.auroc(y, s), "bal_acc": ca.bal_acc(y, pr), "macro_f1": ca.macro_f1(y, pr)})
    C = pd.DataFrame(cells)
    OUT.mkdir(parents=True, exist_ok=True)
    C.round(4).to_csv(OUT / "r50_probe_cells.csv", index=False)

    rows = []
    for bb, B in C.groupby("backbone"):
        per = []
        for (sd, src), g in B.groupby(["seed", "source"]):
            i = g[g.role == "in_dataset_test"].iloc[0]
            c = g[g.role == "cross"]
            per.append({"in_bal": i.bal_acc, "cross_bal": c.bal_acc.mean(), "in_auc": i.auroc,
                        "cross_auc": c.auroc.mean()})
        P = pd.DataFrame(per)
        rows.append({"backbone": bb, "n_seeds": B.seed.nunique(), "in_bal_acc": P.in_bal.mean(),
                     "cross_bal_acc": P.cross_bal.mean(), "drop_bal_acc": (P.in_bal - P.cross_bal).mean(),
                     "in_auroc": P.in_auc.mean(), "cross_auroc": P.cross_auc.mean(),
                     "drop_auroc": (P.in_auc - P.cross_auc).mean()})
    ref = pd.read_csv(ROOT / "results/cross/binary_drop_all.csv")
    ref = ref[ref.backbone.isin(REF)][list(rows[0])]
    D = pd.concat([pd.DataFrame(rows), ref], ignore_index=True)
    D.round(4).to_csv(OUT / "r50_probe_drop.csv", index=False)

    main_cells = pd.read_csv(ROOT / "results/cross/binary_cells.csv")
    allc = pd.concat([main_cells[main_cells.backbone.isin(REF)], C])
    X = allc[allc.role == "cross"].groupby(["source", "target", "backbone"]).bal_acc.mean().unstack("backbone")
    T = pd.concat([tests(X[["resnet50_linear", "resnet50"]]), tests(X[["resnet50_linear", "dinov2_b14_linear"]])])
    T = T.sort_values("p").reset_index(drop=True)
    T["p_holm"] = np.maximum.accumulate(np.minimum(1.0, (len(T) - np.arange(len(T))) * T.p.to_numpy()))
    T.round(5).to_csv(OUT / "r50_probe_tests.csv", index=False)
    print(D.round(4).to_string(index=False))
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
