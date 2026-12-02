"""Check the outputs of one consistency kernel (results/v2/runs/<slug>/). Exit 1 with the reason if a check fails.

Usage: .venv/bin/python src/eval/cons_check.py <slug> <n_runs>
Checks: split-check lines with the expected counts, a finite JSD on every epoch line (and > 0 for B, C, D), the
test_split sizes 1143/292/1661/84, ALL DONE, finite logits, split labels against the v2 split files, the perturbation
file (1,143 USK test beans, 10 columns, finite), and that the poster pipeline reads the predictions.
"""
import glob
import json
import math
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
LINES = ["split check usk_coffee: 8000 rows, train/val/test 5714/1143/1143", "split check j4ckdev_colombia: 582 rows, train/val/test 415/83/84",
         "split check gope: 2038 rows", "split check ws_green_beans: 18223 rows"]
SIZES = {"usk_coffee": 1143, "gope": 292, "ws_green_beans": 1661, "j4ckdev_colombia": 84}
SPL = {"usk_coffee": "usk_coffee", "gope": "gope_v2", "ws_green_beans": "ws_green_beans_v2", "j4ckdev_colombia": "j4ckdev_colombia"}


def check(slug, n_runs):
    d = ROOT / "results/v2/runs" / slug
    logs = [p for p in glob.glob(str(d / "*.log")) if "/._" not in p]
    assert logs, "no log"
    raw = open(logs[0], errors="replace").read()
    try:
        log = "".join(e.get("data", "") for e in json.loads(raw))
    except ValueError:
        log = raw
    for x in LINES:
        assert x in log, f"missing log line: {x}"
    assert "ALL DONE" in log, "no ALL DONE"
    cond = re.search(r"consistency_([ABCD])__", log).group(1)
    js = [float(v) for v in re.findall(r" jsd (\S+) val F1", log)]
    assert js and all(math.isfinite(v) for v in js), f"JSD not finite: {js[:5]}"
    if cond != "A":
        assert all(v > 0 for v in js), "JSD is 0 for a multi-view condition"
    sizes = [json.loads(s.replace("'", '"')) for s in re.findall(r"test_split sizes (\{.*?\})", log)]
    assert len(sizes) == n_runs and all(s == SIZES for s in sizes), f"test_split sizes {sizes}"
    P = sorted(p for p in glob.glob(str(d / "preds/consistency_*.csv.gz")) if "/._" not in p and "_perturb" not in p)
    Q = sorted(p for p in glob.glob(str(d / "preds/*_perturb.csv.gz")) if "/._" not in p)
    M = sorted(p for p in glob.glob(str(d / "metrics/*.json")) if "/._" not in p)
    assert len(P) == len(M) == n_runs, (len(P), len(M))
    S = {ds: pd.read_csv(ROOT / f"splits/{f}.csv").set_index("crop_id") for ds, f in SPL.items()}
    sys.path.insert(0, str(ROOT / "src/eval"))
    import poster_v2 as pv
    for p in P:
        x = pd.read_csv(p)
        assert np.isfinite(x[["logit_0", "logit_1"]].to_numpy(float)).all(), f"non-finite logits {p}"
        for ds, g in x.groupby("dataset"):
            s = S[ds].loc[g.crop_id]
            assert (s.split.to_numpy() == g.split.to_numpy()).all() and (s.binary.to_numpy() == g.y.to_numpy()).all(), f"labels differ {ds}"
        x["score"] = x.logit_1 - x.logit_0
        pv.check_rescore("usk_coffee", x)  # the poster loader's own check: source test split plus every bean elsewhere
    if True:  # every kernel runs with PERTURB
        assert len(Q) == n_runs, f"{len(Q)} perturbation files"
        for q in Q:
            z = pd.read_csv(q)
            assert len(z) == 1143 and z.shape[1] == 12 and np.isfinite(z.iloc[:, 2:].to_numpy(float)).all(), f"bad perturbation file {q}"
    for m in M:
        r = json.load(open(m))
        assert all(math.isfinite(e["bal_acc"]) for e in r["eval"].values()), "NaN score"
    return f"{n_runs} runs, condition {cond}, JSD {min(js):.4g} to {max(js):.4g}"


if __name__ == "__main__":
    try:
        print("OK", check(sys.argv[1], int(sys.argv[2])))
    except Exception as e:  # noqa: BLE001
        print("FAIL", type(e).__name__, str(e)[:400])
        sys.exit(1)
