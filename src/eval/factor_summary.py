"""Factor-test summary over all seeds (configs/factor_tests.yaml).

Usage: python src/eval/factor_summary.py
Writes results/factor/:
  background_by_seed.csv   backbone x source x variant x seed: in-dataset and mean cross balanced accuracy
  background_summary.csv   mean and SD over seeds (variants none, masked, bgonly, border)
  degrade_test_summary.csv in-dataset and cross balanced accuracy at clean / 56 / 39 / 27 px, mean over seeds
  degrade_train_summary.csv source -> WS balanced accuracy with and without degradation at training, mean over seeds
Baselines (variant none) come from results/cross/binary_cells.csv, so CNN rows use the fp32 predictions.
"""
import glob
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/factor"
BBS = ["resnet50", "dinov2_b14"]


def metrics(pattern):
    for p in sorted(glob.glob(str(ROOT / "results/runs" / pattern / "metrics/*.json"))):
        if "smoke" in p or pathlib.Path(p).name.startswith("._"):
            continue
        yield json.load(open(p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = pd.read_csv(ROOT / "results/cross/binary_cells.csv")
    C = C[C.backbone.isin(BBS)]
    rows = []
    for (bb, src, sd), g in C.groupby(["backbone", "source", "seed"]):
        rows.append({"backbone": bb, "source": src, "seed": sd, "variant": "none",
                     "in": g[g.role == "in_dataset_test"].bal_acc.iloc[0], "cross": g[g.role == "cross"].bal_acc.mean()})
    seen = set()
    for r in metrics("cs-fac-*"):
        v = r.get("variant", "none")
        if v not in ("masked", "bgonly", "border"):
            continue
        key = (r["backbone"], r["source"], r["seed"], v)
        if key in seen:
            continue
        seen.add(key)
        cross = [e["bal_acc"] for d, e in r["eval"].items() if d != r["source"]]
        rows.append({"backbone": r["backbone"], "source": r["source"], "seed": r["seed"], "variant": v,
                     "in": r["eval"][r["source"]]["bal_acc"], "cross": sum(cross) / len(cross)})
    B = pd.DataFrame(rows)
    B.round(4).to_csv(OUT / "background_by_seed.csv", index=False)
    S = B.groupby(["backbone", "source", "variant"]).agg(n_seeds=("seed", "nunique"), in_mean=("in", "mean"),
                                                         in_sd=("in", "std"), cross_mean=("cross", "mean"),
                                                         cross_sd=("cross", "std")).reset_index()
    S.round(4).to_csv(OUT / "background_summary.csv", index=False)

    rows = []
    for r in metrics("cs-fac-degrade-test*"):
        for k, e in r["eval"].items():
            ds, lv = k.split("@")
            rows.append({"backbone": r["backbone"], "source": r["source"], "seed": r["seed"], "target": ds,
                         "role": e["role"], "level": str(lv), "bal_acc": e["bal_acc"]})
    if rows:
        D = pd.DataFrame(rows)
        T = D.groupby(["backbone", "role", "level"]).agg(n_seeds=("seed", "nunique"), bal_acc=("bal_acc", "mean")).reset_index()
        T.round(4).to_csv(OUT / "degrade_test_summary.csv", index=False)

    rows = []
    for r in metrics("cs-fac-degrade-train*"):
        rows.append({"backbone": r["backbone"], "source": r["source"], "seed": r["seed"], "variant": "degrade_train",
                     "in": r["eval"][r["source"]]["bal_acc"], "to_ws": r["eval"]["ws_green_beans"]["bal_acc"]})
    for (bb, src, sd), g in C[C.source != "ws_green_beans"].groupby(["backbone", "source", "seed"]):
        rows.append({"backbone": bb, "source": src, "seed": sd, "variant": "none",
                     "in": g[g.role == "in_dataset_test"].bal_acc.iloc[0],
                     "to_ws": g[g.target == "ws_green_beans"].bal_acc.iloc[0]})
    G = pd.DataFrame(rows).groupby(["backbone", "source", "variant"]).agg(
        n_seeds=("seed", "nunique"), in_mean=("in", "mean"), to_ws_mean=("to_ws", "mean"), to_ws_sd=("to_ws", "std")).reset_index()
    G.round(4).to_csv(OUT / "degrade_train_summary.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
