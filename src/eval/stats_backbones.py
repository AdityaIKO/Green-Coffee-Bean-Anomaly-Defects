"""Paired backbone comparisons on cross-dataset balanced accuracy (binary task).

Usage: python src/eval/stats_backbones.py
Primary: seeds averaged per cell, pairs matched on (source, target): 12 ordered dataset pairs. Sensitivity:
matched on (source, target, seed), 36 cells. Wilcoxon signed-rank test (two-sided, exact for n = 12), Holm
correction over all 28 backbone pairs. Effect size: median paired difference (points) and the matched-pairs
rank-biserial correlation. Writes results/cross/binary_backbone_tests_seedavg.csv (primary) and
binary_backbone_tests.csv (36 cells).
"""
import itertools
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
C = pd.read_csv(ROOT / "results/cross/binary_cells.csv")


def tests(X):
    rows = []
    for a, b in itertools.combinations(X.columns, 2):
        d = (X[a] - X[b]).dropna()
        st = wilcoxon(d)
        nz = d[d != 0]
        r = np.sign(nz) * pd.Series(np.abs(nz)).rank().to_numpy()
        rbc = r.sum() / pd.Series(np.abs(nz)).rank().sum()
        rows.append({"a": a, "b": b, "n": len(d), "median_diff_points": round(100 * d.median(), 2),
                     "mean_diff_points": round(100 * d.mean(), 2), "rank_biserial": round(rbc, 3), "p": st.pvalue})
    R = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(R)
    adj, run = [], 0.0
    for i, p in enumerate(R.p):
        run = max(run, min(1.0, (m - i) * p))
        adj.append(run)
    R["p_holm"] = adj
    return R


cross = C[C.role == "cross"]
# primary (2026-11-16 self-review): seeds averaged first, so the 12 source-target cells are the units
X12 = cross.groupby(["source", "target", "backbone"]).bal_acc.mean().unstack("backbone")
R12 = tests(X12)
R12.round(5).to_csv(ROOT / "results/cross/binary_backbone_tests_seedavg.csv", index=False)
# sensitivity: 36 cells matched on source, target and seed (seeds treated as independent)
X36 = cross.pivot_table(index=["source", "target", "seed"], columns="backbone", values="bal_acc")
R36 = tests(X36)
R36.round(5).to_csv(ROOT / "results/cross/binary_backbone_tests.csv", index=False)
print(R12.round(4).to_string(index=False))
