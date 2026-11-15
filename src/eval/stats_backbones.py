"""Paired backbone comparisons on cross-dataset balanced accuracy (binary task).

Usage: python src/eval/stats_backbones.py
Pairs are matched on (source, target, seed): 12 ordered dataset pairs x 3 seeds = 36 cells. Wilcoxon
signed-rank test (two-sided), Holm correction over all backbone pairs. Effect size: median paired difference
(points) and the matched-pairs rank-biserial correlation. Writes results/cross/binary_backbone_tests.csv.
"""
import itertools
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
C = pd.read_csv(ROOT / "results/cross/binary_cells.csv")
X = C[C.role == "cross"].pivot_table(index=["source", "target", "seed"], columns="backbone", values="bal_acc")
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
R.round(5).to_csv(ROOT / "results/cross/binary_backbone_tests.csv", index=False)
print(R.round(4).to_string(index=False))
