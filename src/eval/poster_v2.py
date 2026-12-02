"""Poster tables on the v2 test sets (results/final/poster_v2/). CPU only; safe to rerun; missing kernels show as "pending".

Usage: .venv/bin/python src/eval/poster_v2.py
1. Grid: models trained on USK or j4ckdev are rescored from the saved per-bean scores (old runs, chosen by the paper's
   loader) on the v2 test sets; Gope models are the new runs in results/v2/runs/; frozen probes on Gope are refitted.
   Saved in results/v2/rescored/. WS is never a source. WS main = v2 scene test split, WS sensitivity = all 18,223 crops.
2. drop_9pairs.csv/.md   in-dataset against unseen, per backbone (9 pairs).
3. k95_v2.csv/.md        labelled beans per class to reach 95% of the in-dataset score (paper code, v2 splits).
4. ladder.csv/.md        nothing / good beans only / 25 + 25 labelled: all targets, without WS, per target.
5. fig_options_by_target.pdf/.png, poster_numbers.md, REPORT.md.
6. gope_ci.csv/.md (every Gope-target number with its 95% CI and n), drop_ci.csv, FALLBACK.md.
Old numbers are read from results/ and never changed.
"""
import contextlib
import datetime as dt
import glob
import io
import json
import pathlib
import re
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import cross_analysis as ca  # noqa: E402
import error_analysis as ea  # noqa: E402
import shift_fixes as sf  # noqa: E402

OUT, RUNS, RES = ROOT / "results/final/poster_v2", ROOT / "results/v2/runs", ROOT / "results/v2/rescored"
WT = ROOT / ".cache/integrate_wt"
TEAMDIRS = [WT / "results/teamruns", WT / "B2_FINAL_SUBMISSION/results/teamruns"]  # B2 was committed under B2_FINAL_SUBMISSION/
WS = "ws_green_beans"
SRC = ["usk_coffee", "gope", "j4ckdev_colombia"]
TGT = ["usk_coffee", "gope", "j4ckdev_colombia", WS]
NAME = {"usk_coffee": "USK", "gope": "Gope", "j4ckdev_colombia": "j4ckdev (same photo)", WS: "WS"}
V2 = {"gope": "gope_v2", WS: "ws_green_beans_v2"}
S = {d: pd.read_csv(ROOT / f"splits/{V2.get(d, d)}.csv") for d in TGT}
FT = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14"]
PROBE = ["dinov2_s14_linear", "dinov2_b14_linear", "clip_b16_linear"]
NICE = sf.NICE


def team(pat):
    """Files of a pattern in the local runs and in the merged teammate branches; the first hit per file name."""
    got = {}
    for base in [RUNS] + TEAMDIRS:
        for p in sorted(glob.glob(str(base / "**" / pat), recursive=True)):
            if "/._" not in p:
                got.setdefault(pathlib.Path(p).name, p)
    return sorted(got.values())


# ------------------------------------------------------------------ 1. grid
def relabel(d):
    """Keep the beans of the v2 splits, with their v2 split label."""
    out = []
    for ds, g in d.groupby("dataset", sort=False):
        s = S[ds].set_index("crop_id")
        g = g[g.crop_id.isin(s.index)].copy()
        assert (s.loc[g.crop_id].binary.to_numpy() == g.y.to_numpy()).all(), ds
        g["split"] = s.loc[g.crop_id].split.to_numpy()
        out.append(g)
    return pd.concat(out, ignore_index=True)


def check_rescore(src, d):
    """The saved scores must cover the source test split and every bean of the other datasets."""
    for ds, g in d.groupby("dataset"):
        want = set(S[ds].crop_id[S[ds].split == "test"]) if ds == src else set(S[ds].crop_id)
        assert set(g.crop_id) == want, (src, ds, len(g), len(want))


def grid():
    runs, old = {}, ea.load_binary()
    (RES / "preds").mkdir(parents=True, exist_ok=True)
    for (bb, seed, src), d in old.items():
        if src not in ("usk_coffee", "j4ckdev_colombia"):
            continue
        d = relabel(d)
        check_rescore(src, d)
        runs[(bb, seed, src)] = d
        f = RES / "preds" / f"binary__{src}__{bb}__s{seed}.csv.gz"
        if not f.exists():
            d.drop(columns=[c for c in ("score",) if c in d]).to_csv(f, index=False, compression={"method": "gzip", "mtime": 0})
    for bb in PROBE:  # Gope probes are refitted on the v2 train split; the recipe is the paper's
        E = sf.embeddings(bb[:-7])
        s = S["gope"]
        tr, va = s[s.split == "train"], s[s.split == "val"]
        clf = sf.fit_probe(E, tr.crop_id.to_numpy(), tr.binary.to_numpy(), va.crop_id.to_numpy(), va.binary.to_numpy())
        rows = []
        for ds in TGT:
            x = S[ds][S[ds].split == "test"] if ds == "gope" else S[ds]
            z = clf.decision_function(E.loc[x.crop_id].to_numpy())
            rows.append(pd.DataFrame({"crop_id": x.crop_id.to_numpy(), "dataset": ds, "split": x.split.to_numpy(), "y": x.binary.to_numpy(), "logit_0": -z / 2, "logit_1": z / 2}))
        d = pd.concat(rows, ignore_index=True)
        d["score"] = d.logit_1 - d.logit_0
        for seed in (1, 2, 3):  # deterministic, repeated so that every model has three seed rows (paper convention)
            runs[(bb, seed, "gope")] = d
        # the same code must reproduce a saved paper probe
        ref = old[(bb, 1, "usk_coffee")]
        u = S["usk_coffee"]
        t, v = u[u.split == "train"], u[u.split == "val"]
        c2 = sf.fit_probe(E, t.crop_id.to_numpy(), t.binary.to_numpy(), v.crop_id.to_numpy(), v.binary.to_numpy())
        w = ref[ref.dataset == "j4ckdev_colombia"]
        assert np.abs(c2.decision_function(E.loc[w.crop_id].to_numpy()) - w.score.to_numpy()).max() < 0.01, bb
    for p in sorted(glob.glob(str(RUNS / "cs2-bin-s*/preds/binary__gope__*.csv.gz"))):
        m = re.match(r"binary__gope__(.+?)__s(\d)\.csv\.gz$", pathlib.Path(p).name)
        if "/._" in p or not m:
            continue
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        check_rescore("gope", d)
        runs[(m.group(1), int(m.group(2)), "gope")] = d
    return runs, old


# ------------------------------------------------------------------ 2. drop table
def ba(g):
    return ca.bal_acc(g.y.to_numpy(), (g.score > 0).to_numpy().astype(int))


def cell_rows(runs, srcs, tgts, rule):
    """One row per model x seed x source: in-dataset score and the mean over the unseen targets."""
    rows = []
    for (bb, seed, src), d in runs.items():
        if src not in srcs:
            continue
        ins = ba(d[d.dataset == src])
        cr = []
        for t in tgts:
            if t == src:
                continue
            g = d[d.dataset == t]
            if rule == "test" or (rule == "main" and t == WS):
                g = g[g.split == "test"]
            cr.append(ba(g))
        rows.append({"backbone": bb, "seed": seed, "source": src, "in": ins, "cross": np.mean(cr)})
    return pd.DataFrame(rows)


def drop(runs, old):
    specs = [("old, 12 pairs (paper)", old, sf.BIN, sf.BIN, "all"), ("old, 9 pairs (no WS source)", old, SRC, TGT, "all"),
             ("v2, 9 pairs, WS main", runs, SRC, TGT, "main"), ("v2, 9 pairs, WS all crops", runs, SRC, TGT, "all"),
             ("v2, 9 pairs, target test splits only", runs, SRC, TGT, "test"), ("v2, 6 pairs, without WS", runs, SRC, SRC, "main")]
    T = []
    for lab, R, srcs, tgts, rule in specs:
        C = cell_rows(R, srcs, tgts, rule)
        for bb in ca.ORDER:
            g = C[C.backbone == bb]
            n = min(g.groupby("source").seed.nunique().reindex(srcs).fillna(0))
            full = n == 3
            b = g.groupby("seed").filter(lambda x: len(x) == len(srcs))
            row = {"table": lab, "backbone": bb, "seeds_complete": int(b.seed.nunique()) if len(b) else 0}
            if len(b):
                row.update(in_dataset=b["in"].mean(), unseen=b.cross.mean(), drop=(b["in"] - b.cross).mean(),
                           drop_seed_sd=(b["in"] - b.cross).groupby(b.seed).mean().std(ddof=0))
            row["status"] = "final" if full else "pending"
            T.append(row)
    T = pd.DataFrame(T)
    T.round(4).to_csv(OUT / "drop_9pairs.csv", index=False)
    # the old table must match the paper file
    P = pd.read_csv(ROOT / "results/cross/binary_drop_all.csv").set_index("backbone")
    o = T[T.table.str.startswith("old, 12")].set_index("backbone")
    assert (o["drop"] - P.drop_bal_acc).abs().max() < 2e-4, (o["drop"] - P.drop_bal_acc)
    L = ["# RQ1: in-dataset against unseen, balanced accuracy (%)", "",
         "Train on USK, Gope or j4ckdev; test on the other two and on WS (9 pairs). Mean over sources and 3 seeds.",
         "In-dataset = source test split. Unseen = all beans of the target; for WS the v2 scene test split (main).",
         "Gope is v2 everywhere. Frozen probes are deterministic. `pending` = not all 3 seeds are in; the value shown uses the seeds that are.", ""]
    for lab in T.table.unique():
        L += [f"## {lab}", "", "| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |", "|---|---|---|---|---|---|"]
        for r in T[T.table == lab].itertuples():
            v = [f"{100 * x:.1f}" if pd.notna(x) else "pending" for x in (r.in_dataset, r.unseen, r.drop, r.drop_seed_sd)]
            L.append(f"| {NICE[r.backbone]} | {' | '.join(v)} | {r.status if r.status == 'final' else f'pending ({r.seeds_complete} of 3 seeds)'} |")
        L.append("")
    (OUT / "drop_9pairs.md").write_text("\n".join(L))
    # per pair
    rows = []
    for (bb, seed, src), d in runs.items():
        for t in TGT:
            g = d[d.dataset == t]
            parts = [("in-dataset test", g)] if t == src else [("test split", g[g.split == "test"]), ("all beans", g)]
            for lab, x in parts:
                m = sf.metrics(x.y.to_numpy(), x.score.to_numpy())
                rows.append({"backbone": bb, "seed": seed, "source": src, "target": t, "scored_on": lab, "n": len(x), **m})
    pd.DataFrame(rows).round(4).to_csv(OUT / "cells_v2.csv", index=False)
    return T


# ------------------------------------------------------------------ shadow folder: the paper's code on the v2 files
def shadow(t):
    (t / "results/runs/cs-embed").mkdir(parents=True)
    (t / "splits").mkdir()
    for ds in TGT:
        (t / f"splits/{ds}.csv").symlink_to(ROOT / f"splits/{V2.get(ds, ds)}.csv")
    (t / "results/runs/cs-embed/emb").symlink_to(ROOT / "results/runs/cs-embed/emb")
    for p in glob.glob(str(ROOT / "results/runs/cs-fs-bin-s*/*/fs__binary__*")):
        f = pathlib.Path(p)
        a = f.name.split("__")
        if f.name.startswith("._") or {a[2], a[3]} != {"usk_coffee", "j4ckdev_colombia"}:
            continue  # only USK to j4ckdev and j4ckdev to USK are unchanged by the new splits
        q = t / "results/runs" / f.parts[-3] / f.parts[-2]
        q.mkdir(parents=True, exist_ok=True)
        (q / f.name).symlink_to(f)
    for p in glob.glob(str(RUNS / "cs2-fs-bin-s*/*/fs__binary__*")):
        f = pathlib.Path(p)
        if f.name.startswith("._") or "__gope__" not in f.name:
            continue  # the A2 rerun of the USK and j4ckdev pairs is used only in the ladder's A2 row
        q = t / "results/runs" / ("cs-fs-bin-" + f.parts[-3][-2:] + "-v2") / f.parts[-2]
        q.mkdir(parents=True, exist_ok=True)
        (q / f.name).symlink_to(f)


def k95(runs):
    import fewshot_ci as fc
    import fewshot_probe as fp
    import fewshot_rule as fr
    seeds = sorted({f[-2:] for f in glob.glob(str(RUNS / "cs2-fs-bin-s[123]")) if glob.glob(f + "/metrics/fs__*.json")})
    grid_ok = all((bb, s, "gope") in runs for bb in ("resnet50", "swin_t", "dinov2_b14") for s in (1, 2, 3))
    final = len(seeds) == 3 and grid_ok
    dst = OUT / "fewshot"
    dst.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        t = pathlib.Path(tmp)
        shadow(t)
        o = t / "results/fewshot"
        o.mkdir()
        fp.ROOT, fp.TASKS = t, {"binary": SRC}
        cache = [RES / "fewshot_probe.csv", RES / "fewshot_probe_preds.csv.gz"]
        if all(c.exists() for c in cache):
            (o / "probe_binary.csv").write_bytes(cache[0].read_bytes())
            (o / "probe_binary_preds.csv.gz").write_bytes(cache[1].read_bytes())
        else:
            fp.main("binary")
            cache[0].write_bytes((o / "probe_binary.csv").read_bytes())
            cache[1].write_bytes((o / "probe_binary_preds.csv.gz").read_bytes())
        # few-shot cells need in-dataset references: the rescored grid
        rd = t / "results/runs/v2-grid/preds"
        rd.mkdir(parents=True)
        cells = []
        for (bb, seed, src), d in runs.items():
            if bb in PROBE:
                continue
            d[["crop_id", "dataset", "split", "y", "logit_0", "logit_1"]].to_csv(rd / f"binary__{src}__{bb}__s{seed}.csv.gz", index=False)
            cells.append({"backbone": bb, "seed": seed, "source": src, "target": src, "role": "in_dataset_test", "bal_acc": ba(d[d.dataset == src])})
        (t / "results/cross").mkdir()
        pd.DataFrame(cells).to_csv(t / "results/cross/binary_cells.csv", index=False)
        for m in (fc, fr, ca):
            m.ROOT = t
        fc.OUT, fr.OUT = o, o
        fc.GROUPS.clear()
        partial = len(seeds) == 0
        if partial:  # fine-tuned rows would hold only the two unchanged pairs: leave them out
            for x in glob.glob(str(t / "results/runs/cs-fs-*/*/*")):
                pathlib.Path(x).unlink()
        fr.main("binary")
        rng_, KK = np.random.default_rng(0), {}  # same draws as fewshot_ci.main; medians per target and model family
        cc = {**fc.cells_probe("binary"), **fc.cells_finetuned("binary")}
        for key in sorted(cc):
            if cc[key][1]:
                KK[key] = fc.run_cell(*cc[key], "binary", rng_, 1000, key[2])[1]
        fam_rows = []
        for tg in SRC:
            for fam in ("fine-tuned", "frozen", "all"):
                ks = [k for k in KK if k[2] == tg and (fam == "all" or k[0].endswith("_linear") == (fam == "frozen"))]
                if not ks:
                    continue
                M = np.stack([KK[k] for k in ks])
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(np.where(np.isfinite(M), M, np.nan), 0)
                fam_rows.append({"target": tg, "models": fam, "n_cells": len(ks), "k95": med[0], "lo": fc.pct(med[1:], 2.5), "hi": fc.pct(med[1:], 97.5)})
        pd.DataFrame(fam_rows).to_csv(dst / "k95_family_ci.csv", index=False)
        for f in o.glob("*"):
            if "preds" not in f.name:
                (dst / f.name).write_bytes(f.read_bytes())
    for m in (fc, fr, ca):
        m.ROOT = ROOT
    C = pd.read_csv(dst / "k95_ci_binary.csv")
    C["family"] = np.where(C.backbone.str.endswith("_linear"), "frozen", "fine-tuned")
    OLD = pd.read_csv(ROOT / "results/fewshot/k95_ci_binary.csv")
    OLD["family"] = np.where(OLD.backbone.str.endswith("_linear"), "frozen", "fine-tuned")
    F = pd.read_csv(dst / "k95_family_ci.csv").set_index(["target", "models"])

    def ci(tg, fam, ok):
        if not ok or (tg, fam) not in F.index:
            return {"k95_lo": np.nan, "k95_hi": np.nan}
        return {"k95_lo": F.loc[(tg, fam), "lo"], "k95_hi": F.loc[(tg, fam), "hi"]}

    rows = []
    for fam in ("fine-tuned", "frozen", "all"):
        for tg in ("gope", "usk_coffee", "j4ckdev_colombia"):
            def med(D, srcs):
                g = D[(D.target == tg) & D.source.isin(srcs)]
                if fam != "all":
                    g = g[g.family == fam]
                return g.k95.median() if g.k95.notna().any() else np.nan, int(g.k95.notna().sum()), len(g)
            m, r, n = med(C, SRC)
            mo, ro, no = med(OLD, SRC)
            mw, rw, nw = med(OLD, sf.BIN)
            want = 6 if fam != "all" else 12  # 2 sources x 3 models, or x 6
            assert n <= want, (tg, fam, n)
            ok = n == want and (fam == "frozen" or final)
            rows.append({"target": tg, "models": fam, "k95_v2": m if ok else np.nan, **ci(tg, fam, ok), "reached_v2": r if ok else np.nan, "cells_v2": n if ok else np.nan,
                         "k95_old_same_sources": mo, "reached_old": ro, "cells_old": no, "k95_old_paper_3_sources": mw, "status": "final" if ok else f"pending ({len(seeds)} of 3 few-shot kernels)"})
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "k95_v2.csv", index=False)
    L = ["# RQ2: labelled beans per class to reach 95% of the in-dataset score (k95)", "",
         "Balanced accuracy, target test split, median over source x model cells (cells that never reach 95% by k = 200 are left out and counted).",
         "Fine-tuned = ResNet-50, Swin-T, DINOv2-B (3 seeds). Frozen = 3 linear probes. Sources: USK, Gope, j4ckdev; the old columns use the same sources.",
         "WS is not a few-shot target in v2. **j4ckdev is a same-photo test: every class comes from one photo, shared by train and test.**", "",
         "| Target | Models | k95 v2 [95% CI] | Cells reached | k95 old, same sources | Reached | k95 old, with WS as source | Status |", "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "pending" if pd.isna(v) else f"{v:g}"  # noqa: E731
    for r in K.itertuples():
        L.append(f"| {NAME[r.target]} | {r.models} | {f(r.k95_v2)}{"" if pd.isna(r.k95_v2) else f" [{r.k95_lo:g}, {r.k95_hi:g}]"} | {"pending" if pd.isna(r.cells_v2) else f"{r.reached_v2:g} of {r.cells_v2:g}"} | {r.k95_old_same_sources:g} | {r.reached_old} of {r.cells_old} | {r.k95_old_paper_3_sources:g} | {r.status} |")
    L += ["", f"Intervals per cell: `fewshot/k95_ci_binary.csv`. Gope v2 test has 37 good beans and 255 defects, so one good bean is 2.7 points of normal recall."]
    (OUT / "k95_v2.md").write_text("\n".join(L) + "\n")
    return K


# ------------------------------------------------------------------ 4. options ladder
NB = 10
GB = []  # per-bean scores of every test-split row: (method, model, source, seed, ids, y, [(scores, threshold)], target)


def pool_normals(t):
    s = S[t]
    return s.crop_id[(s.split == "train") & (s.binary == 0)].to_numpy()


def draws(t, n=100):
    return [sf.draw_normals(t, n, d) for d in range(NB)]


def ladder(runs):
    sf.SPLITS = S
    R = []
    GB.clear()

    def put(option, method, model, src, t, seed, te, thr=None, scored="test"):
        y, sc = te.y.to_numpy(), te.score.to_numpy()
        ms = [sf.metrics(y, sc, th) for th in (thr if thr is not None else [0.0])]
        if scored == "test":
            GB.append((method, model, src, seed, te.crop_id.to_numpy(), y, [(sc, th) for th in (thr if thr is not None else [0.0])], t))
        R.append({"option": option, "method": method, "model": model, "source": src, "target": t, "seed": seed, "scored_on": scored, "n": len(te),
                  **{k: float(np.mean([m[k] for m in ms])) for k in ("bal_acc", "normal_recall", "defect_recall", "auroc")}})

    def cut(option, method, model, src, t, seed, g):
        """Cut-off that rejects 10% of 100 good train beans, averaged over 10 draws."""
        s = g.set_index("crop_id").score
        D = draws(t)
        th = [np.quantile(s.loc[i].to_numpy(), 0.9) for i in D]
        put(option, method, model, src, t, seed, g[g.split == "test"], th)
        if t == WS:  # sensitivity: every crop except the 100 beans of the draw
            ms = []
            for i, h in zip(D, th):
                x = g[~g.crop_id.isin(i)]
                ms.append(sf.metrics(x.y.to_numpy(), x.score.to_numpy(), h))
            R.append({"option": option, "method": method, "model": model, "source": src, "target": t, "seed": seed, "scored_on": "all", "n": len(g) - 100,
                      **{k: float(np.mean([m[k] for m in ms])) for k in ("bal_acc", "normal_recall", "defect_recall", "auroc")}})

    for (bb, seed, src), d in runs.items():
        for t in TGT:
            if t == src:
                continue
            g = d[d.dataset == t]
            put("nothing", "no fix", bb, src, t, seed, g[g.split == "test"])
            if t == WS:
                put("nothing", "no fix", bb, src, t, seed, g, scored="all")
            cut("good beans only", "cut-off on 100 good beans", bb, src, t, seed, g)
    for p in team("binary__lodo-*__dinov2_b14__s*.csv.gz"):
        t, seed = re.match(r"binary__lodo-(.+?)__dinov2_b14__s(\d)", pathlib.Path(p).name).groups()
        d = pd.read_csv(p)
        d = d[d.dataset == t].copy()
        d["score"] = d.logit_1 - d.logit_0
        put("nothing", "pooled", "dinov2_b14", "pooled", t, int(seed), d[d.split == "test"])
        if t == WS:
            put("nothing", "pooled", "dinov2_b14", "pooled", t, int(seed), d, scored="all")
        cut("good beans only", "pooled + cut-off on 100 good beans", "dinov2_b14", "pooled", t, int(seed), d)
    pc = team("patchcore_scores.csv*")
    if pc:
        P = pd.read_csv(pc[0])
        for (feat, t), gt in P.groupby(["features", "target"]):
            n = int(gt.n_bank.max())  # author, 2026-12-02: largest bank, cut-off = 95th percentile of the 50 held-out good beans
            for draw, h in gt[gt.n_bank == n].groupby("draw"):
                th = np.quantile(h[h.role == "held_normal"].score, 0.95)
                te = h[h.role == "test"].assign(split="test")
                GB.append(("PatchCore", f"patchcore_{feat}", "none", int(draw), te.crop_id.to_numpy(), te.y.to_numpy(), [(te.score.to_numpy(), th)], t))
                R.append({"option": "good beans only", "method": "PatchCore", "model": f"patchcore_{feat}", "source": "none", "target": t, "seed": int(draw), "scored_on": "test", "n": len(te),
                          **{k: v for k, v in sf.metrics(te.y.to_numpy(), te.score.to_numpy(), th).items() if k in ("bal_acc", "normal_recall", "defect_recall", "auroc")}})
    # labelled beans
    fs = {}
    for p in glob.glob(str(ROOT / "results/runs/cs-fs-bin-s*/preds/fs__binary__*__k25__s*.csv.gz")) + glob.glob(str(RUNS / "cs2-fs-bin-s*/preds/fs__binary__*__k25__s*.csv.gz")):
        f = pathlib.Path(p)
        m = re.match(r"fs__binary__(.+?)__(.+?)__(.+?)__k25__s(\d)\.csv\.gz", f.name)
        if not m:
            continue
        src, t, bb, seed = m.groups()
        new = p.startswith(str(RUNS))
        if src == WS or t == WS or ("gope" in (src, t)) != new:
            continue  # pairs with Gope come from the new kernels, the two other pairs from the old ones
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        put("25 + 25 labelled", "few-shot k = 25", bb, src, t, int(seed), d)
        fs[f.name] = p
    for p in glob.glob(str(RUNS / "cs2-fs-bin-s*/train_normals/fs__binary__*__k25__s*.csv.gz")):  # A2
        f = pathlib.Path(p)
        m = re.match(r"fs__binary__(.+?)__(.+?)__(.+?)__k25__s(\d)\.csv\.gz", f.name)
        if not m:
            continue
        src, t, bb, seed = m.groups()
        d = pd.read_csv(f.parent.parent / "preds" / f.name)
        d["score"] = d.logit_1 - d.logit_0
        tn = pd.read_csv(p)
        free = tn[tn.in_fewshot_draw == 0]
        sc = (free.logit_1 - free.logit_0).to_numpy()
        th = [np.quantile(np.random.default_rng(i).permutation(sc)[:100], 0.9) for i in range(NB)]
        put("25 + 25 labelled", "few-shot k = 25 + cut-off on 100 good beans (A2)", bb, src, t, int(seed), d, th)
    R = pd.DataFrame(R)
    R.round(4).to_csv(OUT / "ladder_rows.csv", index=False)
    return R


LADDER = [("nothing", "No fix, all 8 models", "no fix", None, 72), ("nothing", "No fix, DINOv2-B fine-tuned", "no fix", "dinov2_b14", 9),
          ("nothing", "Pooled training, DINOv2-B", "pooled", "dinov2_b14", 3),
          ("good beans only", "Cut-off on 100 good beans, all 8 models", "cut-off on 100 good beans", None, 72),
          ("good beans only", "Cut-off on 100 good beans, DINOv2-B fine-tuned", "cut-off on 100 good beans", "dinov2_b14", 9),
          ("good beans only", "Pooled DINOv2-B + cut-off on 100 good beans", "pooled + cut-off on 100 good beans", "dinov2_b14", 3),
          ("good beans only", "PatchCore DINOv2-B, largest bank, cut-off on 50 good beans", "PatchCore", "patchcore_dinov2_b14", 1),
          ("25 + 25 labelled", "Few-shot, 3 fine-tuned models", "few-shot k = 25", None, 18),
          ("25 + 25 labelled", "Few-shot, DINOv2-B", "few-shot k = 25", "dinov2_b14", 6),
          ("25 + 25 labelled", "Few-shot DINOv2-B + cut-off on 100 more good beans (A2)", "few-shot k = 25 + cut-off on 100 good beans (A2)", "dinov2_b14", 6)]
OLDM = {"no fix": "No fix (k = 0)", "pooled": "Pooled training, 3 datasets (leave target out)", "cut-off on 100 good beans": "No fix + normal threshold 10% (n=100)",
        "pooled + cut-off on 100 good beans": "Pooled training + normal threshold 10% (n=100)", "PatchCore": "PatchCore dinov2_b14 (threshold 5% on 50 held-out normals, n=200)",
        "few-shot k = 25": "Few-shot fine-tuning (k = 25)"}
MET = ("normal_recall", "defect_recall", "bal_acc")


def ladder_table(R):
    O = pd.read_csv(ROOT / "results/shift_fixes/summary.csv")
    rows = []
    for opt, lab, meth, mod, _ in LADDER:
        for scope, tg in [("all targets", TGT), ("without WS", SRC)] + [(NAME[t], [t]) for t in TGT] + [("WS, all 18,223 crops", [WS])]:
            scored = "all" if "18,223" in scope else "test"
            if meth.startswith(("few-shot",)) and WS in tg:
                rows.append({"option": opt, "row": lab, "scope": scope, "status": "not run (WS is an unseen target only)"})
                continue
            if meth == "PatchCore" and scored == "all":
                rows.append({"option": opt, "row": lab, "scope": scope, "status": "not run (PatchCore scores the WS test split only)"})
                continue
            x = R[(R.method == meth) & R.target.isin(tg) & (R.scored_on == scored)]
            if mod:
                x = x[x.model == mod]
            ok = True
            for t in tg:
                srcs = 1 if meth.startswith(("pooled", "PatchCore")) else (3 if t == WS else 2)
                models = 1 if mod else {"no fix": 8, "cut-off on 100 good beans": 8, "few-shot k = 25": 3}[meth]
                want = srcs * models * (10 if meth == "PatchCore" else 3)
                ok &= len(x[x.target == t]) >= (want if meth != "PatchCore" else 1)
            r = {"option": opt, "row": lab, "scope": scope, "status": "final" if ok else ("pending" if not len(x) else "pending (partial)")}
            if ok:  # pairs weigh equally: mean per (source, target), as in the old summary
                for c in MET + ("auroc",):
                    r[c] = x[c].mean()
            # old value on the same scope and the same sources (no WS source)
            if meth in OLDM and scored == "test":
                o = O[(O.method == OLDM[meth]) & O.target.isin(tg)]
                if mod and meth != "PatchCore":
                    o = o[o.model == mod]
                if meth == "few-shot k = 25":
                    o = o[o.target != WS]
                r.update({f"old_{c}": o[o.source != WS][c].mean() for c in MET})
            rows.append(r)
    T = pd.DataFrame(rows)
    T.round(4).to_csv(OUT / "ladder.csv", index=False)
    f = lambda v: "" if pd.isna(v) else f"{100 * v:.1f}"  # noqa: E731
    L = ["# Options ladder: nothing / good beans only / 25 + 25 labelled", "",
         "Binary task, target test split (WS: v2 scene test split), mean over models, sources and seeds. Sources: USK, Gope, j4ckdev.",
         "Good kept = normal recall. Cut-off = rejects 10% of 100 good target train beans (10 draws). Old = same rule, old splits, without WS as a source",
         "(old pooled models did train on WS). **j4ckdev is a same-photo test.** Gope v2 test has only 37 good beans.", ""]
    for scope in T.scope.unique():
        L += [f"## {scope}", "", "| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |", "|---|---|---|---|---|---|---|---|---|"]
        for r in T[T.scope == scope].itertuples():
            v = [f(r.normal_recall), f(r.defect_recall), f(r.bal_acc)] if r.status == "final" else ["pending" if r.status.startswith("pending") else "-"] * 3
            L.append(f"| {r.option} | {r.row} | {' | '.join(v)} | {f(r.old_normal_recall)} | {f(r.old_defect_recall)} | {f(r.old_bal_acc)} | {r.status} |")
        L.append("")
    (OUT / "ladder.md").write_text("\n".join(L))
    return T


# ------------------------------------------------------------------ 6. intervals and the fallback page
BOOT = 2000


def weights(ds, split, seed=0):
    """Group bootstrap weights (draws x beans) over one split of one dataset; the groups are those of the v2 split file."""
    x = S[ds][S[ds].split == split].reset_index(drop=True)
    gid = pd.factorize(x.group)[0]
    n = gid.max() + 1
    cnt = np.random.default_rng([seed, sorted(S).index(ds), ("train", "val", "test").index(split)]).multinomial(n, np.full(n, 1 / n), size=BOOT)
    return x.crop_id.to_numpy(), np.vstack([np.ones(len(x)), cnt[:, gid]])  # row 0 = all beans


def boot_rec(ids, y, pred, W):
    """(normal recall, defect recall) per draw. W: {split: (ids, weights)} over the splits that are scored."""
    num, den = np.zeros((2, BOOT + 1)), np.zeros((2, BOOT + 1))
    pos = pd.Series(np.arange(len(ids)), index=ids)
    for wid, w in W:
        ix = pos.reindex(wid).to_numpy()
        ok = ~np.isnan(ix)
        j = ix[ok].astype(int)
        for c in (0, 1):
            m = (y[j] == c).astype(float)
            num[c] += w[:, ok] @ (m * (pred[j] == c))
            den[c] += w[:, ok] @ m
    return num / np.maximum(den, 1)


def ci(a):
    return a[0], np.percentile(a[1:], 2.5), np.percentile(a[1:], 97.5)


def intervals(runs, L):
    W = {(d, sp): weights(d, sp) for d in TGT for sp in ("train", "val", "test")}
    rows, drops, cellrec = [], [], {}
    for (bb, seed, src), d in runs.items():
        for t in TGT:
            g = d[d.dataset == t]
            spl = ["test"] if t == src or t == WS else ["train", "val", "test"]
            w = [W[(t, x)] for x in spl]
            cellrec[(bb, seed, src, t)] = boot_rec(g.crop_id.to_numpy(), g.y.to_numpy(), (g.score > 0).to_numpy().astype(int), w)
    seeds_of = lambda bb: sorted({k[1] for k in runs if k[0] == bb and k[2] == "gope"})  # noqa: E731
    for bb in ca.ORDER:
        for lab, use in (("seed 1", [1]), ("3 seeds", [1, 2, 3])):
            if not set(use) <= set(seeds_of(bb)):
                continue
            ins, un = [], []
            for src in SRC:
                for s in use:
                    ins.append(cellrec[(bb, s, src, src)].mean(0))
                    un.append(np.mean([cellrec[(bb, s, src, t)].mean(0) for t in TGT if t != src], 0))
            i, u = np.mean(ins, 0), np.mean(un, 0)
            r = {"backbone": bb, "seeds": lab}
            for n, a in (("in_dataset", i), ("unseen", u), ("drop", i - u)):
                r[n], r[n + "_lo"], r[n + "_hi"] = ci(a)
            drops.append(r)
            # Gope numbers of this model
            def add(name, A, n0, n1):
                for k, a in (("balanced accuracy", A.mean(0)), ("normal recall", A[0]), ("defect recall", A[1])):
                    v, lo, hi = ci(a)
                    rows.append({"number": name, "model": NICE[bb], "seeds": lab, "metric": k, "value": v, "lo": lo, "hi": hi, "n_good": n0, "n_defect": n1})
            add("in-dataset, Gope v2 test", np.mean([cellrec[(bb, s, "gope", "gope")] for s in use], 0), 37, 255)
            for src in ("usk_coffee", "j4ckdev_colombia"):
                add(f"{NAME[src]} to Gope, all 2,038 beans", np.mean([cellrec[(bb, s, src, "gope")] for s in use], 0), 250, 1788)
    D = pd.DataFrame(drops)
    D.round(4).to_csv(OUT / "drop_ci.csv", index=False)
    # options ladder, every scope scored on test splits; each target is resampled on its own, pairs weigh equally
    cache, lad = {}, []
    for opt, lab, meth, mod, _ in LADDER:
        for scope, tg in [("all targets", TGT), ("without WS", SRC)] + [(NAME[t], [t]) for t in TGT]:
            r0 = L[(L.row == lab) & (L.scope == scope)].iloc[0]
            ent = [e for e in GB if e[0] == meth and (mod is None or e[1] == mod) and e[7] in tg]
            r = {"option": opt, "row": lab, "scope": scope, "status": r0.status}
            if r0.status == "final" and ent:
                per = []
                for e in ent:
                    key = (id(e),)
                    if key not in cache:
                        cache[key] = np.mean([boot_rec(e[4], e[5], (sc > th).astype(int), [W[(e[7], "test")]]) for sc, th in e[6]], 0)
                    per.append(cache[key])
                A = np.mean(per, 0)
                for k, a in (("normal_recall", A[0]), ("defect_recall", A[1]), ("bal_acc", A.mean(0))):
                    r[k], r[k + "_lo"], r[k + "_hi"] = ci(a)
                    assert abs(r[k] - r0[k]) < 1e-3, (lab, scope, k, r[k], r0[k])
            lad.append(r)
    LA = pd.DataFrame(lad)
    LA.round(4).to_csv(OUT / "ladder_ci.csv", index=False)
    LG = LA[LA.scope == "Gope"].drop(columns="scope").reset_index(drop=True)
    G = pd.DataFrame(rows)
    G.round(4).to_csv(OUT / "gope_ci.csv", index=False)
    LG.round(4).to_csv(OUT / "gope_ladder_ci.csv", index=False)
    return D, G, LG


def f3(v, lo, hi):
    return "pending" if pd.isna(v) else f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def ladder_gope_lines(LG):
    L = ["| Option | Method | Good kept (n = 37) | Defects found (n = 255) | Balanced acc. | Status |", "|---|---|---|---|---|---|"]
    for r in LG.itertuples():
        v = [f3(getattr(r, k), getattr(r, k + "_lo"), getattr(r, k + "_hi")) if r.status == "final" else "pending" for k in ("normal_recall", "defect_recall", "bal_acc")]
        L.append(f"| {r.option} | {r.row} | {' | '.join(v)} | {r.status} |")
    return L


def pending_list(T, K, LT):
    st = json.load(open(ROOT / "_private/overnight/state.json"))["k"] if (ROOT / "_private/overnight/state.json").exists() else {}
    out = [f"`{k}` ({v.get('status')})" for k, v in st.items() if v.get("check") != "passed"]
    P = ["**Kernels, account A:** " + (", ".join(out) or "none"),
         f"**Kernels, teammates:** pooled (`cs2-sf-lodo-s1..3`) {'in' if len(team('binary__lodo-*__dinov2_b14__s*.csv.gz')) >= 12 else 'pending'}; `cs2-sf-patchcore` {'in' if team('patchcore_scores.csv.gz') else 'pending'}; "
         + ", ".join(f"`{k}` {'in' if team(q) else 'pending'}" for k, q in (("cs2-sf-aug", "binary__gope__*__strongaug.csv.gz"), ("cs2-fac-masked", "binary__gope__*__masked.csv.gz"), ("cs2-fac-bgonly", "binary__gope__*__bgonly.csv.gz")))]
    d = T[(T.table == "v2, 9 pairs, WS main") & (T.status != "final")]
    P.append("**Drop table:** " + (", ".join(NICE[b] for b in d.backbone) + " pending" if len(d) else "nothing pending"))
    k = K[K.k95_v2.isna()]
    P.append("**k95:** " + ("; ".join(f"{NAME[r.target]}, {r.models} models" for r in k.itertuples()) or "nothing pending"))
    x = LT[LT.status.str.startswith("pending")]
    P.append("**Options ladder:** " + ("; ".join(f"{row} ({', '.join(g.scope)})" for row, g in x.groupby("row", sort=False)) or "nothing pending"))
    P.append("**Not planned:** 25 + 25 labelled on WS (unseen target only); PatchCore on all 18,223 WS crops")
    return P


def fallback(T, K, LT, D, G, LG):
    fz, ft = D[D.backbone.isin(PROBE) & (D.seeds == "3 seeds")], D[D.backbone.isin(FT)]
    three = ft[ft.seeds == "3 seeds"]
    row = lambda r, tag: f"| {NICE[r.backbone]} | {tag} | {f3(r.in_dataset, r.in_dataset_lo, r.in_dataset_hi)} | {f3(r.unseen, r.unseen_lo, r.unseen_hi)} | {f3(r.drop, r.drop_lo, r.drop_hi)} |"  # noqa: E731
    head = ["| Model | Runs | In-dataset | Unseen | Drop (points) |", "|---|---|---|---|---|"]
    B = ["# Poster fallback, v2", "", f"Built {dt.datetime.now():%Y-%m-%d %H:%M} WIB by `src/eval/poster_v2.py`. Use this if the runs are not finished.", "",
         "Balanced accuracy in %, [95% CI from 2,000 group bootstraps of the test beans]. 9 pairs: train on USK, Gope or j4ckdev; test on the other two and on WS",
         "(v2 scene test split, 1,661 crops in only 12 scenes, so WS intervals are wide). j4ckdev is a same-photo test.", "",
         "## 1. Main drop result: frozen probes (final)", "", *head, *[row(r, "deterministic, final") for r in fz.itertuples()], "",
         f"**Headline:** frozen models lose {100 * fz['drop'].min():.0f} to {100 * fz['drop'].max():.0f} points on a dataset they have not seen.", "",
         "## 2. Fine-tuned models, 1 seed, preliminary", "", *head, *[row(r, "**1 seed, preliminary**") for r in ft[ft.seeds == "seed 1"].itertuples()], ""]
    if len(three) == 5:
        B += ["## 3. Fine-tuned models, 3 seeds, final", "", "Wave 1 is complete, so these replace section 2 wherever possible.", "", *head, *[row(r, "3 seeds, final") for r in three.itertuples()], "",
              f"Over all 8 models the drop is {100 * D[D.seeds == '3 seeds']['drop'].min():.1f} to {100 * D[D.seeds == '3 seeds']['drop'].max():.1f} points.", ""]
    else:
        B += ["## 3. Fine-tuned models, 3 seeds", "", "Pending.", ""]
    B += ["The intervals cover the sampling of test beans, not training seeds. The seed spread is in `drop_9pairs.md`.", "",
          "## 4. Gope numbers with 95% CI and n", "", "Gope v2 test has **37 good beans and 255 defects** (292 beans, 290 groups). One good bean is 2.7 points of normal recall.",
          "Training: 179 good and 1,278 defect beans.", "", "### In-dataset on Gope v2 test", "", "| Model | Runs | Balanced accuracy | Normal recall (n = 37) | Defect recall (n = 255) |", "|---|---|---|---|---|"]

    def gtab(name):
        out = []
        for (m, s), g in G[G.number == name].groupby(["model", "seeds"], sort=False):
            if s == "seed 1" and "probe" in m:
                continue
            v = {r.metric: f3(r.value, r.lo, r.hi) for r in g.itertuples()}
            tag = "deterministic" if "probe" in m else "1 seed, preliminary" if s == "seed 1" else "3 seeds, final"
            out.append(f"| {m} | {tag} | {v['balanced accuracy']} | {v['normal recall']} | {v['defect recall']} |")
        return out
    B += gtab("in-dataset, Gope v2 test")
    for src in ("usk_coffee", "j4ckdev_colombia"):
        n = f"{NAME[src]} to Gope, all 2,038 beans"
        B += ["", f"### {n}", "", "| Model | Runs | Balanced accuracy | Normal recall (n = 250) | Defect recall (n = 1,788) |", "|---|---|---|---|---|", *gtab(n)]
    B += ["", "### Options ladder on Gope v2 test", "", *ladder_gope_lines(LG), "", "### k95 on Gope v2 (labelled beans per class)", "", "| Models | k95 [95% CI] | Test beans | Status |", "|---|---|---|---|"]
    for r in K[K.target == "gope"].itertuples():
        B.append(f"| {r.models} | {'pending' if pd.isna(r.k95_v2) else f'{r.k95_v2:g} [{r.k95_lo:g}, {r.k95_hi:g}]'} | 37 good, 255 defect | {r.status} |")
    B += ["", "## 5. Still pending", "", *[f"- {p}" for p in pending_list(T, K, LT)]]
    (OUT / "FALLBACK.md").write_text("\n".join(B) + "\n")


# ------------------------------------------------------------------ 7. B2 factor runs against the wave-1 Gope baseline
FACT = [("masked", "Bean-only images", "binary__gope__{bb}__s{s}__masked.csv.gz"), ("bgonly", "Background-only images", "binary__gope__{bb}__s{s}__bgonly.csv.gz"),
        ("strongaug", "Strong augmentation", "binary__gope__{bb}__s{s}__strongaug.csv.gz")]


def factors(runs):
    """Same model, same seeds, Gope source: variant minus the wave-1 baseline, paired over the same bootstrap draws."""
    W = {(d, sp): weights(d, sp, seed=7) for d in TGT for sp in ("train", "val", "test")}

    def rec(d):
        out = {}
        for t in TGT:
            g = d[d.dataset == t]
            spl = ["test"] if t in ("gope", WS) else ["train", "val", "test"]
            out[t] = boot_rec(g.crop_id.to_numpy(), g.y.to_numpy(), (g.score > 0).to_numpy().astype(int), [W[(t, x)] for x in spl])
        ins = out["gope"].mean(0)
        un = np.mean([out[t].mean(0) for t in TGT if t != "gope"], 0)
        nr = np.mean([out[t][0] for t in TGT if t != "gope"], 0)
        dr = np.mean([out[t][1] for t in TGT if t != "gope"], 0)
        return np.stack([ins, un, nr, dr])

    rows = []
    for var, lab, pat in FACT:
        for bb in ("dinov2_b14", "resnet50"):
            files = {s: team(pat.format(bb=bb, s=s)) for s in (1, 2, 3)}
            if not all(files.values()) or not all((bb, s, "gope") in runs for s in (1, 2, 3)):
                if var != "strongaug" or bb == "dinov2_b14":
                    rows.append({"variant": lab, "model": NICE[bb], "status": "pending"})
                continue
            V, Bs = [], []
            for s in (1, 2, 3):
                d = pd.read_csv(files[s][0])
                d["score"] = d.logit_1 - d.logit_0
                V.append(rec(d))
                Bs.append(rec(runs[(bb, s, "gope")]))
            V, Bs = np.mean(V, 0), np.mean(Bs, 0)
            r = {"variant": lab, "model": NICE[bb], "status": "final", "seeds": 3}
            for i, k in enumerate(("in_dataset", "unseen", "unseen_good_kept", "unseen_defects_found")):
                r[k], r[k + "_lo"], r[k + "_hi"] = ci(V[i])
                r["base_" + k] = Bs[i][0]
                r["diff_" + k], r["diff_" + k + "_lo"], r["diff_" + k + "_hi"] = ci(V[i] - Bs[i])
            rows.append(r)
    F_ = pd.DataFrame(rows)
    F_.round(6).to_csv(OUT / "factor_b2.csv", index=False)
    L = ["# B2 factor runs against the wave-1 Gope baseline", "",
         "Gope v2 source, same backbone and seeds (1-3). In-dataset: Gope v2 test (37 good, 255 defects). Unseen: mean over USK and j4ckdev (all beans)",
         "and WS (v2 test scenes). Differences are paired: both sides use the same 2,000 group-bootstrap draws. Balanced accuracy in %.", "",
         "| Variant | Model | In-dataset (baseline) | Difference [95% CI] | Unseen (baseline) | Difference [95% CI] | Unseen good kept, change | Unseen defects found, change |",
         "|---|---|---|---|---|---|---|---|"]
    for r in F_.itertuples():
        if r.status != "final":
            L.append(f"| {r.variant} | {r.model} | pending | | | | | |")
            continue
        d = lambda k: f"{100 * getattr(r, 'diff_' + k):+.1f} [{100 * getattr(r, 'diff_' + k + '_lo'):+.1f}, {100 * getattr(r, 'diff_' + k + '_hi'):+.1f}]"  # noqa: E731
        L.append(f"| {r.variant} | {r.model} | {100 * r.in_dataset:.1f} ({100 * r.base_in_dataset:.1f}) | {d('in_dataset')} | {100 * r.unseen:.1f} ({100 * r.base_unseen:.1f}) | {d('unseen')} | {d('unseen_good_kept')} | {d('unseen_defects_found')} |")
    L += ["", "The intervals cover test-bean sampling only, not training seeds. Strong augmentation was run for DINOv2-B only."]
    (OUT / "factor_b2.md").write_text("\n".join(L) + "\n")
    return F_


# ------------------------------------------------------------------ text
def hours():
    """Run time from the kernel logs (last time stamp); the Kaggle quota counts a little more."""
    rows = []
    for acc, base in [("A (author)", RUNS)] + [("B (teammates)", d) for d in TEAMDIRS]:
        for p in sorted(glob.glob(str(base / "**/*.log"), recursive=True)):
            if "/._" in p:
                continue
            tm = re.findall(r'"time":\s*([\d.]+)', open(p, errors="replace").read())
            if tm:
                rows.append((acc, pathlib.Path(p).stem, float(tm[-1]) / 3600))
    return pd.DataFrame(rows, columns=["account", "kernel", "hours"])


def pc(v, d=1):
    return "pending" if pd.isna(v) else f"{100 * v:.{d}f}"


def rng(T, lab):
    x = T[T.table == lab]
    fin = x[x.status == "final"]
    if len(fin) < 8:
        f = f"; the {len(fin)} finished models: {100 * fin['drop'].min():.1f} to {100 * fin['drop'].max():.1f}" if len(fin) else ""
        return f"pending ({8 - len(fin)} of 8 models not complete{f})"
    return f"{100 * x['drop'].min():.1f} to {100 * x['drop'].max():.1f}"


def texts(T, K, L, LG):
    gci = {r.row: r for r in LG.itertuples() if r.status == 'final'}
    g = lambda row, scope, c: (lambda r: r[c] if r.status == "final" else np.nan)(L[(L.row == row) & (L.scope == scope)].iloc[0])  # noqa: E731
    old = lambda row, scope, c: L[(L.row == row) & (L.scope == scope)].iloc[0].get("old_" + c)  # noqa: E731
    k = lambda fam, t, c="k95_v2": K[(K.models == fam) & (K.target == t)].iloc[0][c]  # noqa: E731
    kk = lambda v: "pending" if pd.isna(v) else f"{v:g}"  # noqa: E731
    N = [("Drop over 8 models, 9 pairs, WS main (points)", rng(T, "v2, 9 pairs, WS main"), rng(T, "old, 12 pairs (paper)"), "drop_9pairs.csv"),
         ("Drop, 9 pairs, WS all crops (sensitivity)", rng(T, "v2, 9 pairs, WS all crops"), rng(T, "old, 9 pairs (no WS source)"), "drop_9pairs.csv"),
         ("Drop, 6 pairs without WS", rng(T, "v2, 6 pairs, without WS"), "", "drop_9pairs.csv")]
    for c, n in (("in_dataset", "In-dataset balanced accuracy over 8 models"), ("unseen", "Unseen balanced accuracy over 8 models")):
        a, b = T[T.table == "v2, 9 pairs, WS main"], T[T.table == "old, 12 pairs (paper)"]
        N.append((n, f"{100 * a[c].min():.1f} to {100 * a[c].max():.1f}" if (a.status == "final").all() else "pending", f"{100 * b[c].min():.1f} to {100 * b[c].max():.1f}", "drop_9pairs.csv"))
    for t in ("gope", "usk_coffee", "j4ckdev_colombia"):
        for fam in ("fine-tuned", "frozen", "all"):
            N.append((f"k95 {NAME[t]}, {fam} models (beans per class)", kk(k(fam, t)) + ("" if pd.isna(k(fam, t)) else f" [{k(fam, t, 'k95_lo'):g}, {k(fam, t, 'k95_hi'):g}]"), f"{kk(k(fam, t, 'k95_old_same_sources'))} (same sources), {kk(k(fam, t, 'k95_old_paper_3_sources'))} (with WS source)", "k95_v2.csv"))
    for scope in ["without WS", "all targets"] + [NAME[t] for t in TGT] + ["WS, all 18,223 crops"]:
        for _, row, _, _, _ in LADDER:
            r = L[(L.row == row) & (L.scope == scope)].iloc[0]
            if r.status.startswith("not run"):
                continue
            v = f"{pc(r.normal_recall)} / {pc(r.defect_recall)} / {pc(r.bal_acc)}" if r.status == "final" else "pending"
            if scope == "Gope" and row in gci:
                q = gci[row]
                v = " / ".join(f3(getattr(q, k), getattr(q, k + "_lo"), getattr(q, k + "_hi")) for k in MET) + " (n = 37 good, 255 defects)"
            o = f"{pc(r.old_normal_recall)} / {pc(r.old_defect_recall)} / {pc(r.old_bal_acc)}" if pd.notna(r.old_bal_acc) else ""
            N.append((f"{scope}: {row} (good kept / defects found / balanced acc.)", v, o, "ladder.csv"))
    P = ["# Poster numbers, v2", "", f"Built {dt.datetime.now():%Y-%m-%d %H:%M} by `src/eval/poster_v2.py`. Source files are in `results/final/poster_v2/`; old values come from",
         "`results/cross/binary_drop_all.csv`, `results/fewshot/k95_ci_binary.csv` and `results/shift_fixes/summary.csv`.", "`pending` = waits on a kernel. Old ladder values use the old splits without WS as a source.", "",
         "| Number | v2 | Old | Source file |", "|---|---|---|---|"] + [f"| {a} | {b} | {c} | `{d}` |" for a, b, c, d in N]
    (OUT / "poster_numbers.md").write_text("\n".join(P) + "\n")

    st = json.load(open(ROOT / "_private/overnight/state.json")) if (ROOT / "_private/overnight/state.json").exists() else {"k": {}}
    H = hours()
    count = {}
    for s in st["k"].values():
        lab = "done" if s.get("check") == "passed" else "failed check" if s.get("check") else "failed (error)" if s.get("status") == "error" else "queued or running" if s.get("status") in ("queued", "running") else "not pushed yet"
        count[lab] = count.get(lab, 0) + 1
    Hs = H.groupby("account").hours.agg(["sum", "count"])
    (OUT / "FINDINGS.md").write_text((ROOT / "_private/overnight/findings.md").read_text() if (ROOT / "_private/overnight/findings.md").exists() else "Not written yet.\n")
    fz = T[(T.table == "v2, 9 pairs, WS main") & T.backbone.str.endswith("_linear")]
    fo = T[(T.table == "old, 9 pairs (no WS source)") & T.backbone.str.endswith("_linear")]
    ftn = T[(T.table == "v2, 9 pairs, WS main") & ~T.backbone.str.endswith("_linear")]
    fto = T[(T.table == "old, 9 pairs (no WS source)") & ~T.backbone.str.endswith("_linear")]
    r2 = lambda X: f"{100 * X['drop'].min():.1f} to {100 * X['drop'].max():.1f}"  # noqa: E731
    lad = lambda row: " / ".join(pc(g(row, "without WS", c)) for c in MET[:2])  # noqa: E731
    lado = lambda row: " / ".join(pc(old(row, "without WS", c)) for c in MET[:2])  # noqa: E731
    B = ["# Morning report, v2 rerun (one page)", "",
         f"Built {dt.datetime.now():%Y-%m-%d %H:%M} WIB. Account A: " + ", ".join(f"{v} kernels {a}" for a, v in count.items())
         + "; run time from the logs " + ("; ".join(f"{a} {r['sum']:.1f} h" for a, r in Hs.iterrows()) or "0 h")
         + ". Teammate runs: B1 pooled and B2 merged locally after audit. Details: `FINDINGS.md`, `FALLBACK.md`, `backbone_tests.md`, `poster_numbers.md`.", "",
         "## Old against new", "", "| Number | Old (same 9 pairs) | v2 |", "|---|---|---|",
         f"| Drop, 8 models (points) | {r2(T[T.table == 'old, 9 pairs (no WS source)'])} (paper, 12 pairs: {r2(T[T.table == 'old, 12 pairs (paper)'])}) | {rng(T, 'v2, 9 pairs, WS main')} |",
         f"| Drop, frozen probes / fine-tuned | {r2(fo)} / {r2(fto)} | {r2(fz)} / {r2(ftn)} |"]
    for t in ("gope", "usk_coffee"):
        B.append(f"| k95 {NAME[t]}, fine-tuned / frozen (beans per class) | {kk(k('fine-tuned', t, 'k95_old_same_sources'))} / {kk(k('frozen', t, 'k95_old_same_sources'))} | "
                 f"{kk(k('fine-tuned', t))} [{kk(k('fine-tuned', t, 'k95_lo'))}, {kk(k('fine-tuned', t, 'k95_hi'))}] / {kk(k('frozen', t))} [{kk(k('frozen', t, 'k95_lo'))}, {kk(k('frozen', t, 'k95_hi'))}] |")
    for row, lab in (("No fix, all 8 models", "Nothing"), ("Cut-off on 100 good beans, all 8 models", "Cut-off on 100 good beans"),
                     ("Pooled DINOv2-B + cut-off on 100 good beans", "Pooled + cut-off"), ("PatchCore DINOv2-B, largest bank, cut-off on 50 good beans", "PatchCore"),
                     ("Few-shot, 3 fine-tuned models", "25 + 25 labelled")):
        B.append(f"| {lab}, without WS (good kept / defects found, %) | {lado(row)} | {lad(row) if pd.notna(g(row, 'without WS', 'bal_acc')) else 'pending (teammate run)'} |")
    B += ["", "Old pooled models trained on WS; the new ones do not. Gope v2 test: 37 good and 255 defect beans.", ""]
    f = ROOT / "_private/overnight/changed.md"
    B += [f.read_text().strip() if f.exists() else "## Conclusions that changed\n\nNot written yet.", "", "## Poster headlines", "",
          f"1. **Models trained on one dataset lose {rng(T, 'v2, 9 pairs, WS main')} points of balanced accuracy on beans from another.** (9 pairs, 8 models; frozen probes {r2(fz)}.)",
          f"2. **To reach 95% of in-dataset accuracy, fine-tuned models need {kk(k('fine-tuned', 'gope'))} labelled beans per class on Gope and {kk(k('fine-tuned', 'usk_coffee'))} on USK.**",
          f"3. **Labelling 25 + 25 beans keeps {pc(g('Few-shot, 3 fine-tuned models', 'without WS', 'normal_recall'), 0)}% of good beans and finds {pc(g('Few-shot, 3 fine-tuned models', 'without WS', 'defect_recall'), 0)}% of defects; "
          f"with good beans only, the best option (pooled training plus a cut-off on 100 good beans) keeps {pc(g('Pooled DINOv2-B + cut-off on 100 good beans', 'without WS', 'normal_recall'), 0)}% but finds {pc(g('Pooled DINOv2-B + cut-off on 100 good beans', 'without WS', 'defect_recall'), 0)}%.** "
          "(USK, Gope, j4ckdev; j4ckdev is a same-photo test.)", ""]
    fb = OUT / "factor_b2.csv"
    cp = ROOT / "results/final/consistency/consistency_panel.csv"
    B += ["## Supplements", ""]
    if fb.exists():
        Fb = pd.read_csv(fb)
        Fb = Fb[Fb.status == "final"]
        B.append("- **B2 factor runs, unseen balanced accuracy against the wave-1 baseline (Gope source):** " + "; ".join(
            f"{r.variant.lower()} {r.model} {100 * r.diff_unseen:+.1f} [{100 * r.diff_unseen_lo:+.1f}, {100 * r.diff_unseen_hi:+.1f}]" for r in Fb.itertuples()) + ". `factor_b2.md`.")
    if cp.exists():
        Cp = pd.read_csv(cp)
        done = Cp[Cp.status.str.startswith("final")]
        B.append("- **Consistency supplement (ResNet-50, USK source):** " + ("; ".join(f"{r.condition} unseen {100 * r.unseen:.1f} [{100 * r.unseen_lo:.1f}, {100 * r.unseen_hi:.1f}]" for r in done.itertuples()) if len(done) else "runs in progress")
                 + ". `../consistency/consistency_panel.md`.")
    B += ["- **Team audit:** both branches passed; merged into `integrate/team-runs` only. `TEAM_AUDIT.md`.", "", "No paper text was changed."]
    (OUT / "REPORT.md").write_text("\n".join(B) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    runs, old = grid()
    T = drop(runs, old)
    print("drop done", flush=True)
    K = k95(runs)
    print("k95 done", flush=True)
    R = ladder(runs)
    L = ladder_table(R)
    print("ladder done", flush=True)
    D, G, LG = intervals(runs, L)
    import poster_figs
    poster_figs.main()
    with open(OUT / "ladder.md", "a") as fh:
        fh.write("## Gope with 95% intervals (group bootstrap, test split)\n\n" + "\n".join(ladder_gope_lines(LG)) + "\n")
    fallback(T, K, L, D, G, LG)
    factors(runs)
    print("factors done", flush=True)
    texts(T, K, L, LG)
    print("written", OUT)


if __name__ == "__main__":
    main()
