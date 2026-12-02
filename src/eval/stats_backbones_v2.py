"""Backbone tests on the v2 grid (9 pairs: USK, Gope, j4ckdev as sources; USK, Gope, j4ckdev, WS as targets).

Usage: .venv/bin/python src/eval/stats_backbones_v2.py
Same method as src/eval/stats_backbones.py: Wilcoxon signed-rank (two-sided, exact), Holm over all 28 backbone pairs.
Primary: seeds averaged, 9 source-target cells. Sensitivity: 27 cells matched on seed. Unseen balanced accuracy uses
all target beans; WS uses the v2 scene test split (main) or all 18,223 crops (sensitivity).
Groups: mean of the 3 frozen probes against the mean of the 5 fine-tuned models, per cell (one test, no correction).
Input results/final/poster_v2/cells_v2.csv. Writes results/final/poster_v2/backbone_tests*.csv and backbone_tests.md.
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from stats_backbones import tests  # noqa: E402

OUT = ROOT / "results/final/poster_v2"
FT = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14"]
PR = ["dinov2_s14_linear", "dinov2_b14_linear", "clip_b16_linear"]
NICE = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "swin_t": "Swin-T", "dinov2_s14": "DINOv2-S",
        "dinov2_b14": "DINOv2-B", "dinov2_s14_linear": "DINOv2-S probe", "dinov2_b14_linear": "DINOv2-B probe", "clip_b16_linear": "CLIP probe"}


def cells(ws):
    C = pd.read_csv(OUT / "cells_v2.csv")
    C = C[C.source != C.target]
    keep = np.where(C.target == "ws_green_beans", C.scored_on == ("test split" if ws == "main" else "all beans"), C.scored_on == "all beans")
    return C[keep]


def group(X):
    d = X[PR].mean(axis=1) - X[FT].mean(axis=1)
    return {"n": len(d), "median_diff_points": round(100 * d.median(), 2), "mean_diff_points": round(100 * d.mean(), 2),
            "probes_better_in": int((d > 0).sum()), "p": wilcoxon(d).pvalue}


def main():
    out, G = {}, []
    for ws in ("main", "all"):
        C = cells(ws)
        X9 = C.groupby(["source", "target", "backbone"]).bal_acc.mean().unstack("backbone")
        X27 = C.pivot_table(index=["source", "target", "seed"], columns="backbone", values="bal_acc")
        assert X9.shape == (9, 8) and X27.shape == (27, 8), (X9.shape, X27.shape)
        for n, X in (("9", X9), ("27", X27)):
            R = tests(X)
            R.round(5).to_csv(OUT / f"backbone_tests_{n}_ws_{ws}.csv", index=False)
            out[(n, ws)] = R
            G.append({"cells": n, "ws": ws, **group(X)})
        if ws == "main":
            rank = X9.mean().sort_values(ascending=False)
    G = pd.DataFrame(G)
    G.round(5).to_csv(OUT / "backbone_tests_groups.csv", index=False)
    P = out[("9", "main")].set_index(["a", "b"])
    S = out[("27", "main")].set_index(["a", "b"])
    A = out[("9", "all")].set_index(["a", "b"])
    L = ["# Backbone tests on the v2 grid", "",
         "Unseen balanced accuracy, 9 pairs (sources USK, Gope, j4ckdev; WS a target only). Wilcoxon signed-rank, two-sided, exact;",
         "Holm over 28 backbone pairs. Primary: seeds averaged, 9 cells. Sensitivity: 27 cells matched on seed (seeds treated as",
         "independent), and WS scored on all 18,223 crops. Code: `src/eval/stats_backbones_v2.py`.", "",
         "**With 9 cells the smallest possible two-sided p is 2/512 = 0.0039, so the smallest Holm p over 28 pairs is 0.11.**",
         "No pairwise claim can reach Holm p < 0.05 in the primary test, whatever the data.", "",
         "## Mean unseen balanced accuracy (WS main)", "", "| Rank | Model | Unseen (%) |", "|---|---|---|"]
    L += [f"| {i} | {NICE[b]} | {100 * v:.1f} |" for i, (b, v) in enumerate(rank.items(), 1)]
    L += ["", "## Frozen probes against fine-tuned models (groups)", "",
          "Per cell: mean of the 3 probes minus mean of the 5 fine-tuned models. One planned test, no correction.", "",
          "| Cells | WS scored on | Median diff. (points) | Mean diff. | Probes better in | p |", "|---|---|---|---|---|---|"]
    L += [f"| {r.cells} | {'test scenes' if r.ws == 'main' else 'all crops'} | {r.median_diff_points:+.1f} | {r.mean_diff_points:+.1f} | {r.probes_better_in} of {r.n} | {r.p:.4f} |" for r in G.itertuples()]
    L += ["", "## Pairs with Holm p < 0.05 in any test", "", "| Pair | Median diff., 9 cells | p (9) | Holm (9) | Holm (27) | Holm (9, WS all) |", "|---|---|---|---|---|---|"]
    sig = sorted(set(S.index[S.p_holm < 0.05]) | set(P.index[P.p_holm < 0.05]) | set(A.index[A.p_holm < 0.05]), key=lambda k: S.loc[k, "p_holm"])
    for k in sig:
        L.append(f"| {NICE[k[0]]} vs {NICE[k[1]]} | {P.loc[k, 'median_diff_points']:+.1f} | {P.loc[k, 'p']:.4f} | {P.loc[k, 'p_holm']:.3f} | {S.loc[k, 'p_holm']:.4f} | {A.loc[k, 'p_holm']:.3f} |")
    if not sig:
        L.append("| none | | | | | |")
    (OUT / "backbone_tests.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(out[("27", "main")].round(4).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
