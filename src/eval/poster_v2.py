"""Poster tables on the v2 test sets (results/final/poster_v2/). CPU only; safe to rerun; missing kernels show as "pending".

Usage: .venv/bin/python src/eval/poster_v2.py
1. Grid: models trained on USK or j4ckdev are rescored from the saved per-bean scores (old runs, chosen by the paper's
   loader) on the v2 test sets; Gope models are the new runs in results/v2/runs/; frozen probes on Gope are refitted.
   Saved in results/v2/rescored/. WS is never a source. WS main = v2 scene test split, WS sensitivity = all 18,223 crops.
2. drop_9pairs.csv/.md   in-dataset against unseen, per backbone (9 pairs).
3. k95_v2.csv/.md        labelled beans per class to reach 95% of the in-dataset score (paper code, v2 splits).
4. ladder.csv/.md        nothing / good beans only / 25 + 25 labelled: all targets, without WS, per target.
5. fig_options_by_target.pdf/.png, poster_numbers.md, REPORT.md.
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

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import cross_analysis as ca  # noqa: E402
import error_analysis as ea  # noqa: E402
import shift_fixes as sf  # noqa: E402

OUT, RUNS, RES = ROOT / "results/final/poster_v2", ROOT / "results/v2/runs", ROOT / "results/v2/rescored"
WT = ROOT / ".cache/integrate_wt/results/teamruns"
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
    for base in (RUNS, WT):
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
        for f in o.glob("*"):
            if "preds" not in f.name:
                (dst / f.name).write_bytes(f.read_bytes())
    for m in (fc, fr, ca):
        m.ROOT = ROOT
    C = pd.read_csv(dst / "k95_ci_binary.csv")
    C["family"] = np.where(C.backbone.str.endswith("_linear"), "frozen", "fine-tuned")
    OLD = pd.read_csv(ROOT / "results/fewshot/k95_ci_binary.csv")
    OLD["family"] = np.where(OLD.backbone.str.endswith("_linear"), "frozen", "fine-tuned")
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
            rows.append({"target": tg, "models": fam, "k95_v2": m if ok else np.nan, "reached_v2": r if ok else np.nan, "cells_v2": n if ok else np.nan,
                         "k95_old_same_sources": mo, "reached_old": ro, "cells_old": no, "k95_old_paper_3_sources": mw, "status": "final" if ok else f"pending ({len(seeds)} of 3 few-shot kernels)"})
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "k95_v2.csv", index=False)
    L = ["# RQ2: labelled beans per class to reach 95% of the in-dataset score (k95)", "",
         "Balanced accuracy, target test split, median over source x model cells (cells that never reach 95% by k = 200 are left out and counted).",
         "Fine-tuned = ResNet-50, Swin-T, DINOv2-B (3 seeds). Frozen = 3 linear probes. Sources: USK, Gope, j4ckdev; the old columns use the same sources.",
         "WS is not a few-shot target in v2. **j4ckdev is a same-photo test: every class comes from one photo, shared by train and test.**", "",
         "| Target | Models | k95 v2 | Cells reached | k95 old, same sources | Reached | k95 old, with WS as source | Status |", "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "pending" if pd.isna(v) else f"{v:g}"  # noqa: E731
    for r in K.itertuples():
        L.append(f"| {NAME[r.target]} | {r.models} | {f(r.k95_v2)} | {"pending" if pd.isna(r.cells_v2) else f"{r.reached_v2:g} of {r.cells_v2:g}"} | {r.k95_old_same_sources:g} | {r.reached_old} of {r.cells_old} | {r.k95_old_paper_3_sources:g} | {r.status} |")
    L += ["", f"Intervals per cell: `fewshot/k95_ci_binary.csv`. Gope v2 test has 37 good beans and 255 defects, so one good bean is 2.7 points of normal recall."]
    (OUT / "k95_v2.md").write_text("\n".join(L) + "\n")
    return K


# ------------------------------------------------------------------ 4. options ladder
NB = 10


def pool_normals(t):
    s = S[t]
    return s.crop_id[(s.split == "train") & (s.binary == 0)].to_numpy()


def draws(t, n=100):
    return [sf.draw_normals(t, n, d) for d in range(NB)]


def ladder(runs):
    sf.SPLITS = S
    R = []

    def put(option, method, model, src, t, seed, te, thr=None, scored="test"):
        y, sc = te.y.to_numpy(), te.score.to_numpy()
        ms = [sf.metrics(y, sc, th) for th in (thr if thr is not None else [0.0])]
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
    pc = team("patchcore_scores.csv.gz")
    if pc:
        P = pd.read_csv(pc[0])
        for (feat, t), gt in P.groupby(["features", "target"]):
            n = min(100, int(gt.n_bank.max()))
            for draw, h in gt[gt.n_bank == n].groupby("draw"):
                th = np.quantile(h[h.role == "held_normal"].score, 0.9)
                te = h[h.role == "test"].assign(split="test")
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
          ("good beans only", "PatchCore DINOv2-B, 100 + 50 good beans", "PatchCore", "patchcore_dinov2_b14", 1),
          ("25 + 25 labelled", "Few-shot, 3 fine-tuned models", "few-shot k = 25", None, 18),
          ("25 + 25 labelled", "Few-shot, DINOv2-B", "few-shot k = 25", "dinov2_b14", 6),
          ("25 + 25 labelled", "Few-shot DINOv2-B + cut-off on 100 more good beans (A2)", "few-shot k = 25 + cut-off on 100 good beans (A2)", "dinov2_b14", 6)]
OLDM = {"no fix": "No fix (k = 0)", "pooled": "Pooled training, 3 datasets (leave target out)", "cut-off on 100 good beans": "No fix + normal threshold 10% (n=100)",
        "pooled + cut-off on 100 good beans": "Pooled training + normal threshold 10% (n=100)", "PatchCore": "PatchCore dinov2_b14 (threshold 10% on 50 held-out normals, n=100)",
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


# ------------------------------------------------------------------ figure
FIGROWS = [("Nothing", "No fix, DINOv2-B fine-tuned"), ("Good beans only", "Pooled DINOv2-B + cut-off on 100 good beans"), ("25 + 25 labelled", "Few-shot, DINOv2-B")]


def figure(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black"})
    C = {"normal_recall": ("#2a78d6", "o", "Good beans kept"), "defect_recall": ("#eb6834", "s", "Defects found")}
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 4.9), sharey=True)
    for ax, t in zip(axs, TGT):
        ax.axhline(90, color="#8a897f", lw=1, ls="--", zorder=1)
        for k, (xl, row) in enumerate(FIGROWS):
            r = T[(T.row == row) & (T.scope == NAME[t])].iloc[0]
            if r.status != "final":
                ax.text(k, 50, "not run" if r.status.startswith("not") else "pending", rotation=90, ha="center", va="center", fontsize=13, color="#6b6a63")
                continue
            v = [100 * r.normal_recall, 100 * r.defect_recall]
            ax.plot([k, k], v, color="#c9c8c1", lw=3, zorder=2)
            for c, y, other in (("normal_recall", v[0], v[1]), ("defect_recall", v[1], v[0])):
                ax.scatter(k, y, s=110, marker=C[c][1], color=C[c][0], edgecolor="white", linewidth=1.3, zorder=3)
                up = y >= other
                ax.text(k, y + (3.4 if up else -3.4), f"{y:.0f}", ha="center", va="bottom" if up else "top", fontsize=13)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 113)
        ax.set_xticks(range(3), ["Nothing", "Good\nbeans only", "25 + 25\nlabelled"], fontsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(axis="y", color="#e6e5e0", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(NAME[t] + (" (test scenes)" if t == WS else ""), fontsize=14, loc="left")
    axs[0].set_ylabel("Share of target test beans (%)", fontsize=13)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor="white", markersize=11, label=l) for c, m, l in C.values()]
    h.append(Line2D([], [], color="#8a897f", lw=1, ls="--", label="10% of good beans rejected"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"fig_options_by_target.{e}", dpi=300, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ text
def hours():
    """Run time from the kernel logs (last time stamp); the Kaggle quota counts a little more."""
    rows = []
    for acc, base in (("A (author)", RUNS), ("B (teammates)", WT)):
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


def texts(T, K, L):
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
            N.append((f"k95 {NAME[t]}, {fam} models (beans per class)", kk(k(fam, t)), f"{kk(k(fam, t, 'k95_old_same_sources'))} (same sources), {kk(k(fam, t, 'k95_old_paper_3_sources'))} (with WS source)", "k95_v2.csv"))
    for scope in ["without WS", "all targets"] + [NAME[t] for t in TGT] + ["WS, all 18,223 crops"]:
        for _, row, _, _, _ in LADDER:
            r = L[(L.row == row) & (L.scope == scope)].iloc[0]
            if r.status.startswith("not run"):
                continue
            v = f"{pc(r.normal_recall)} / {pc(r.defect_recall)} / {pc(r.bal_acc)}" if r.status == "final" else "pending"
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
    B = ["# Morning report, v2 rerun", "", f"Built {dt.datetime.now():%Y-%m-%d %H:%M} WIB. Numbers: `poster_numbers.md`. Kernel list: `../resplit/OVERNIGHT.md`.", "",
         "## Kernels", "", "- Account A, 16 kernels: " + ", ".join(f"{v} {a}" for a, v in count.items()) + (f". Pushing stopped: {st['stop']}" if st.get("stop") else "."),
         "- Run time from the logs: " + ("; ".join(f"{a} {r['sum']:.2f} h in {int(r['count'])} kernels" for a, r in Hs.iterrows()) or "none yet") + ".",
         f"- Teammates: pooled files {len(team('binary__lodo-*__dinov2_b14__s*.csv.gz'))} of 12, PatchCore {'in' if team('patchcore_scores.csv.gz') else 'pending'}. Their GPU hours are known only after their logs arrive.", "",
         "## Old against new", "", "| Number | Old | v2 |", "|---|---|---|",
         f"| Drop range, 8 models | {rng(T, 'old, 12 pairs (paper)')} (12 pairs); {rng(T, 'old, 9 pairs (no WS source)')} (9 pairs) | {rng(T, 'v2, 9 pairs, WS main')} |"]
    for t in ("gope", "usk_coffee"):
        B.append(f"| k95 {NAME[t]}, fine-tuned / frozen | {kk(k('fine-tuned', t, 'k95_old_same_sources'))} / {kk(k('frozen', t, 'k95_old_same_sources'))} | {kk(k('fine-tuned', t))} / {kk(k('frozen', t))} |")
    for row in ("No fix, all 8 models", "Pooled DINOv2-B + cut-off on 100 good beans", "PatchCore DINOv2-B, 100 + 50 good beans", "Few-shot, 3 fine-tuned models", "Few-shot DINOv2-B + cut-off on 100 more good beans (A2)"):
        o = [old(row, "without WS", c) for c in MET]
        B.append(f"| {row}, without WS (good kept / defects found / bal. acc.) | {' / '.join(pc(x) for x in o) if pd.notna(o[0]) else '-'} | {' / '.join(pc(g(row, 'without WS', c)) for c in MET)} |")
    f = ROOT / "_private/overnight/findings.md"
    B += ["", f.read_text().strip() if f.exists() else "## Findings\n\nNot written yet.", "", "## Poster headlines", "",
          f"1. **Models trained on one dataset lose {rng(T, 'v2, 9 pairs, WS main')} points of balanced accuracy on beans from another.** (9 pairs, 8 models, WS scored on leak-free scenes.)",
          f"2. **To get back to 95% of in-dataset accuracy, fine-tuned models need {kk(k('fine-tuned', 'gope'))} labelled beans per class on Gope and {kk(k('fine-tuned', 'usk_coffee'))} on USK-Coffee.** (Frozen probes: {kk(k('frozen', 'gope'))} and {kk(k('frozen', 'usk_coffee'))}.)",
          f"3. **Good beans alone keep {pc(g('Pooled DINOv2-B + cut-off on 100 good beans', 'without WS', 'normal_recall'), 0)}% of good beans and find {pc(g('Pooled DINOv2-B + cut-off on 100 good beans', 'without WS', 'defect_recall'), 0)}% of defects; 25 + 25 labelled beans keep {pc(g('Few-shot, 3 fine-tuned models', 'without WS', 'normal_recall'), 0)}% and find {pc(g('Few-shot, 3 fine-tuned models', 'without WS', 'defect_recall'), 0)}%.** (USK, Gope, j4ckdev; j4ckdev is a same-photo test.)", "",
          "`pending` means that the number waits on a kernel. No paper text was changed."]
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
    figure(L)
    texts(T, K, L)
    print("written", OUT)


if __name__ == "__main__":
    main()
