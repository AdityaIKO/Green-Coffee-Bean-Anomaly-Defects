"""Check the downloaded outputs of one v2 kernel (results/v2/runs/<slug>/).

Usage: .venv/bin/python src/eval/v2_check.py <slug>
Exit 0: all checks pass. Exit 1: a check failed (the reason is printed). Checks: run ended, v2 split lines in the log,
number of result files, finite numbers, split labels against the v2 split files, the existing loaders read the files,
and every clean in-dataset balanced accuracy is at least 0.5 (main grid and few-shot runs; factor tests are exempt).
"""
import glob
import json
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
V2 = {"gope": "gope_v2", "ws_green_beans": "ws_green_beans_v2"}
ALL = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia", "gcb_sca", "himawan_sni"]


def split_file(ds):
    return ROOT / "splits" / f"{V2.get(ds, ds)}.csv"


def files(d, pat):
    return [p for p in sorted(glob.glob(str(d / pat))) if "/._" not in p]


def expect(slug):
    """(metrics files, prediction files); None = not fixed."""
    for pre, n in (("cs2-smoke", (1, 1)), ("cs2-bin-", (5, 5)), ("cs2-fine-", (5, 5)), ("cs2-fs-bin", (74, 74)), ("cs2-fs-fine", (None, None)),
                   ("cs2-fac-degrade-test", (15, None)), ("cs2-fac-", (6, 6)), ("cs2-sf-adabn", (None, 54)),
                   ("cs2-sf-lodo", (4, 4)), ("cs2-sf-aug", (3, 3)), ("cs2-sf-patchcore", (None, 1))):
        if slug.startswith(pre):
            return n
    raise SystemExit(f"unknown slug {slug}")


def numbers(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from numbers(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from numbers(v, f"{path}[{i}]")
    elif isinstance(o, float):
        yield path, o


def check(slug, d=None):
    d = d or ROOT / "results/v2/runs" / slug
    S = {x: pd.read_csv(split_file(x)).set_index("crop_id") for x in ALL}
    logs = files(d, "*.log")
    assert logs, "no log"
    log = "".join(open(p, errors="replace").read() for p in logs)
    assert "ALL DONE" in log, "log does not end with ALL DONE"
    assert "v2 split for gope 2038 rows" in log, "gope v2 line missing"
    M, P = files(d, "metrics/*.json"), files(d, "preds/*.csv.gz")
    nm, np_ = expect(slug)
    assert nm is None or len(M) == nm, f"{len(M)} metrics files, expected {nm}"
    assert np_ is None or len(P) == np_, f"{len(P)} prediction files, expected {np_}"
    assert M or P, "no result files"
    if slug.startswith("cs2-fs-fine"):
        assert len(P) >= 60 and len(M) == len(P), f"{len(M)} metrics, {len(P)} preds"
    low = []
    for p in M:
        r = json.load(open(p))
        for path, v in numbers(r):
            if "score" in path or "bal_acc" in path or "f1" in path or "auroc" in path:
                assert np.isfinite(v), f"NaN in {pathlib.Path(p).name} {path}"
        for k, e in r.get("eval", {}).items():
            ds, _, level = k.partition("@")
            if ds == r["source"] and level in ("", "clean", "224") and e["bal_acc"] < 0.5:
                low.append((pathlib.Path(p).name, k, e["bal_acc"]))
    for p in P:
        x = pd.read_csv(p)
        lg = x[[c for c in x if "logit" in c or c == "score"]]
        assert np.isfinite(lg.to_numpy(float)).all(), f"non-finite score in {pathlib.Path(p).name}"
        if {"dataset", "split"} <= set(x.columns):
            parts = x.groupby("dataset")
        elif "target" in x.columns and "crop_id" in x.columns:
            parts = x.groupby("target")
        elif pathlib.Path(p).name.startswith(("fs__", "adabn__")):
            parts = [(pathlib.Path(p).name.split("__")[3], x)]
        else:
            raise AssertionError(f"unknown layout {pathlib.Path(p).name}")
        for ds, g in parts:
            s = S[ds]
            assert set(g.crop_id) <= set(s.index), f"{pathlib.Path(p).name}: beans outside the v2 split of {ds}"
            if "split" in g:
                assert (s.loc[g.crop_id].split.to_numpy() == g.split.to_numpy()).all(), f"{pathlib.Path(p).name}: split labels differ for {ds}"
            elif pathlib.Path(p).name.startswith("fs__"):
                assert (s.loc[g.crop_id].split == "test").all(), f"{pathlib.Path(p).name}: few-shot beans not in test"
        if slug.startswith(("cs2-fs-bin",)):
            pass
    if slug.startswith("cs2-fs-bin"):
        assert len(files(d, "train_normals/*.csv.gz")) == 6, "A2 train-normal scores missing"
    loaders(slug, d)
    if slug.startswith("cs2-fac-"):  # factor tests may be near chance by design (author, 2026-12-01)
        low = []
    assert not low, f"in-dataset balanced accuracy below 0.5: {low}"
    return f"{len(M)} metrics, {len(P)} prediction files"


def loaders(slug, d):
    """Read the files with the loaders of the paper, through a temporary results/runs folder."""
    import cross_analysis as ca
    import fine_analysis as fa
    import fewshot_ci as fc
    import factor_summary as fs
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        (t / "results/runs").mkdir(parents=True)
        (t / "splits").mkdir()
        for ds in ALL:
            (t / f"splits/{ds}.csv").symlink_to(split_file(ds))
        name = "cs-" + slug[4:]
        (t / "results/runs" / name).symlink_to(d)
        if slug.startswith("cs2-fs-"):  # the few-shot loader also needs the in-dataset runs
            fine = "fine" in slug
            for s in (1, 2, 3):
                g = ROOT / f"results/v2/runs/cs2-{'fine' if fine else 'bin'}-s{s}"
                if g.exists():
                    (t / f"results/runs/cs-{'fine' if fine else 'bin'}-v2-s{s}").symlink_to(g)
            for o in (ROOT / "results/runs").glob("cs-fine-*" if fine else "cs-bin-*"):
                q = t / "results/runs" / o.name
                for sub in ("metrics", "preds"):
                    (q / sub).mkdir(parents=True)
                    for f in (o / sub).glob("*"):
                        if "__gope__" not in f.name and "__ws_green_beans__" not in f.name and not f.name.startswith("._"):
                            (q / sub / f.name).symlink_to(f)
        for m in (ca, fa, fc, fs):
            m.ROOT = t
        if slug.startswith("cs2-bin-"):
            got = ca.load_preds()
            assert len(got) == 5 and {k[2] for k in got} == {"gope"}, f"cross_analysis loader: {sorted(got)}"
        elif slug.startswith("cs2-fine-"):
            got = fa.load()
            assert len(got) == 5 and {k[2] for k in got} == {"gope"}, f"fine_analysis loader: {sorted(got)}"
        elif slug.startswith("cs2-fs-"):
            got = fc.cells_finetuned("fine" if "fine" in slug else "binary")
            assert len(got) >= 12 and all(f for f, _, _ in got.values()), f"few-shot loader: {len(got)} cells"
        elif slug.startswith("cs2-fac-"):
            got = list(fs.metrics(name))
            assert len(got) in (6, 15), f"factor loader: {len(got)} runs"
        # cs2-sf-*: shift_fixes reads these by name; the column checks above cover what it uses


if __name__ == "__main__":
    try:
        print("OK", check(sys.argv[1], pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None))
    except Exception as e:  # any failure stops the pusher
        print("FAIL", type(e).__name__, str(e)[:500])
        sys.exit(1)
