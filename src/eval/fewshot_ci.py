"""RQ2: bootstrap 95% confidence intervals for the "labelled beans needed" (k95) numbers.

Usage: python src/eval/fewshot_ci.py <task> [--boot 1000]
For every few-shot cell (backbone, source -> target), the few-shot models (all k and seeds) and the in-dataset
reference (same backbone trained on the target, same target test beans; fine task: same shared classes, argmax
over the shared-class scores) are scored on one bootstrap resample of the target test photos (groups from the
split files; beans of one photo move together) at a time (paired:
the same draw for every k, seed and the reference). Per draw: score = balanced accuracy (fine: chance-corrected
with the shared classes), mean over seeds; rel = score / reference; k95 = smallest k with rel >= 0.95, or not
reached. The point estimate uses all beans and reproduces rule_<task>.csv.
Summaries per backbone and per target: median k95 over cells (cells that never reach 0.95 are left out of the
median, as in rule_<task>_summary.csv) and the share of cells that reach it, each with a percentile CI over the
same draws.
Inputs: results/fewshot/probe_<task>_preds.csv.gz (fewshot_probe.py), results/runs/cs-fs-*/preds (fine-tuned
few-shot), in-dataset predictions of the training runs (cross_analysis.load_preds, fine_analysis.load).
Writes results/fewshot/k95_ci_<task>.csv, k95_ci_<task>_summary.csv and results/fewshot/rq2_table.md.
"""
import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/fewshot"
sys.path.insert(0, str(ROOT / "src/eval"))
from fine_analysis import FINE  # noqa: E402

KS = [0, 10, 25, 50, 100, 200]
NOT_REACHED = np.inf
SMALL = 100  # test beans; cells below this are listed one by one in rq2_table.md
MIN_TEST = 30  # author rule 2026-11-16: RQ2 medians in the paper use cells with at least 30 test beans
NAMES = {"resnet50": "ResNet-50 fine-tuned", "swin_t": "Swin-T fine-tuned", "dinov2_b14": "DINOv2-B fine-tuned",
         "dinov2_s14_linear": "DINOv2-S frozen + linear", "dinov2_b14_linear": "DINOv2-B frozen + linear",
         "clip_b16_linear": "CLIP B/16 frozen + linear"}


def test_ids(ds):
    s = pd.read_csv(ROOT / "splits" / f"{ds}.csv", usecols=["crop_id", "split"])
    return set(s.crop_id[s.split == "test"])


def ba_matrix(W, y, pred):
    """Balanced accuracy for every bootstrap weight row of W (B x n)."""
    rec = []
    for c in np.unique(y):
        m = (y == c).astype(float)
        den = W @ m
        rec.append(np.where(den > 0, (W @ (m * (pred == y))) / np.maximum(den, 1), np.nan))
    return np.nanmean(np.stack(rec), 0)


def cells_probe(task):
    f = OUT / f"probe_{task}_preds.csv.gz"
    if not f.exists():
        print(f"missing {f.name}: run fewshot_probe.py {task} first; probes left out")
        return {}
    D = pd.read_csv(f)
    out = {}
    refs = D[D.k == -1]
    for (bb, src, tgt), g in D[D.k >= 0].groupby(["backbone", "source", "target"]):
        shared = sorted(g.y.unique().tolist()) if task == "fine" else [0, 1]
        fs = {(k, s): (h.crop_id.to_numpy(), h.y.to_numpy(), h.pred.to_numpy()) for (k, s), h in g.groupby(["k", "seed"])}
        r = refs[(refs.backbone == bb) & (refs.target == tgt) & refs.y.isin(shared)]
        sc = r[[f"score_{c}" for c in shared]].to_numpy()
        ref = [(r.crop_id.to_numpy(), r.y.to_numpy(), np.array(shared)[sc.argmax(1)])]
        out[(bb, src, tgt)] = (fs, ref, len(shared))
    return out


def cells_finetuned(task):
    files = [p for p in glob.glob(str(ROOT / f"results/runs/cs-fs-{'bin' if task == 'binary' else 'fine'}-s*/preds/fs__*.csv.gz"))
             if not pathlib.Path(p).name.startswith("._")]
    if not files:
        return {}
    if task == "binary":
        from cross_analysis import load_preds
        train = {k: d for k, d in load_preds().items()}
    else:
        from fine_analysis import load
        train = load()
    groups = {}
    for p in files:
        r = json.load(open(pathlib.Path(p).parent.parent / "metrics" / (pathlib.Path(p).name[:-7] + ".json")))
        groups.setdefault((r["backbone"], r["source"], r["target"]), []).append((p, r))
    out = {}
    for (bb, src, tgt), items in groups.items():
        fs = {}
        for p, r in items:
            d = pd.read_csv(p)
            lg = d[[c for c in d.columns if c.startswith("logit_")]].to_numpy()
            if task == "binary":
                pred = lg.argmax(1)
            else:  # same rule as fewshot_part.scores: argmax over the shared-class columns (source class order)
                src_cls = next(c for (b, sd, s_), (c, _) in train.items() if b == bb and s_ == src and sd == r["seed"])
                idx = [src_cls.index(FINE.index(c)) for c in r["shared_classes"]]
                pred = np.array(idx)[lg[:, idx].argmax(1)]
            fs[(r["k"], r["seed"])] = (d.crop_id.to_numpy(), d.y.to_numpy(), pred)
        shared_names = items[0][1]["shared_classes"]
        te = test_ids(tgt)
        ref = []
        for (b, sd, s_), v in train.items():  # keys: (backbone, seed, source)
            if b != bb or s_ != tgt:
                continue
            if task == "binary":
                g = v[(v.dataset == tgt) & v.crop_id.isin(te)]
                ref.append((g.crop_id.to_numpy(), g.y.to_numpy(), (g.score > 0).astype(int).to_numpy()))
            else:
                cls, d = v
                S = [FINE.index(c) for c in shared_names]
                if not set(S) <= set(cls):
                    continue
                g = d[(d.dataset == tgt) & d.crop_id.isin(te) & d.y.isin(S)]
                L = g[[c for c in d.columns if c.startswith("logit_")]].to_numpy()[:, [cls.index(c) for c in S]]
                ref.append((g.crop_id.to_numpy(), g.y.to_numpy(), np.array(S)[L.argmax(1)]))
        out[(bb, src, tgt)] = (fs, ref, len(shared_names))
    return out


GROUPS = {}


def run_cell(fs, ref, n_cls, task, W_rng, boot, tgt):
    ids0 = np.array(sorted(set(fs[next(iter(fs))][0])))
    n = len(ids0)
    # resampling unit = group (source photo + duplicate clusters, splits/<tgt>.csv); beans of one photo are
    # correlated. Each draw picks groups with replacement; a bean's weight = how often its group was drawn.
    if tgt not in GROUPS:
        sp = pd.read_csv(ROOT / "splits" / f"{tgt}.csv", usecols=["crop_id", "group"])
        GROUPS[tgt] = dict(zip(sp.crop_id, sp.group))
    gid = pd.factorize(pd.Series([GROUPS[tgt].get(c, c) for c in ids0]))[0]
    G = gid.max() + 1
    counts = W_rng.multinomial(G, np.full(G, 1 / G), size=boot)  # boot x G
    W = np.vstack([np.ones(n), counts[:, gid]])  # row 0 = all beans
    cc = (lambda v: (v - 1 / n_cls) / (1 - 1 / n_cls)) if task == "fine" else (lambda v: v)

    def aligned(ids, y, p):
        s = pd.Series(np.arange(len(ids)), index=ids).reindex(ids0)
        if s.isna().any():
            raise ValueError(f"{int(s.isna().sum())} test beans missing")
        o = s.to_numpy().astype(int)
        return y[o], p[o]

    refv = cc(np.mean([ba_matrix(W, *aligned(*r)) for r in ref], 0))
    rel = {}
    for k in KS:
        seeds = [s for (kk, s) in fs if kk == k]
        if seeds:
            rel[k] = cc(np.mean([ba_matrix(W, *aligned(*fs[(k, s)])) for s in seeds], 0)) / refv
    ks = sorted(rel)
    R = np.stack([rel[k] for k in ks])  # len(ks) x (B+1)
    hit = R >= 0.95
    k95 = np.where(hit.any(0), np.array(ks)[hit.argmax(0)], NOT_REACHED)
    return n, k95


def pct(x, q):
    """Percentile that returns an observed value (k is discrete; 'not reached' is inf). NaN draws are dropped."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return np.quantile(x, q / 100, method="inverted_cdf") if len(x) else np.nan


def fmt(v):
    return "not reached" if not np.isfinite(v) else (f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}")


def main(task, boot):
    rng = np.random.default_rng(0)
    cells = {**cells_probe(task), **cells_finetuned(task)}
    rows, K = [], {}
    for key in sorted(cells):
        fs, ref, n_cls = cells[key]
        if not ref:
            print("no reference for", key)
            continue
        n, k95 = run_cell(fs, ref, n_cls, task, rng, boot, key[2])
        K[key] = k95
        b = k95[1:]
        rows.append({"backbone": key[0], "source": key[1], "target": key[2], "n_test": n, "k95": k95[0],
                     "k95_lo": pct(b, 2.5), "k95_hi": pct(b, 97.5),
                     "share_draws_reached": np.isfinite(b).mean()})
    C = pd.DataFrame(rows)
    C.replace(np.inf, np.nan).to_csv(OUT / f"k95_ci_{task}.csv", index=False)

    C["family"] = np.where(C.backbone.str.endswith("_linear"), "frozen + linear (pooled)", "fine-tuned (pooled)")

    def summarise(by, D):
        out = []
        for name, g in D.groupby(by):
            M = np.stack([K[(r.backbone, r.source, r.target)] for r in g.itertuples()])  # cells x (B+1)
            Mf = np.where(np.isfinite(M), M, np.nan)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(Mf, 0)
            share = np.isfinite(M).mean(0)
            out.append({by: name, "n_cells": len(g), "median_k95": med[0],
                        "median_lo": pct(med[1:], 2.5), "median_hi": pct(med[1:], 97.5),
                        "share_reached": share[0], "share_lo": pct(share[1:], 2.5),
                        "share_hi": pct(share[1:], 97.5), "min_n_test": g.n_test.min(),
                        # cells that never reach 95% counted as needing more than 200 (median_k95_all_cells)
                        "median_k95_all_cells": float(np.median(M[:, 0])),
                        **{f"share_reached_by_{k}": float((M[:, 0] <= k).mean()) for k in (10, 25, 50)}})
        return pd.DataFrame(out)

    parts = []
    for label, D in (("all", C), (f"min{MIN_TEST}", C[C.n_test >= MIN_TEST])):
        for lev in ("backbone", "family", "target"):
            parts.append(summarise(lev, D).rename(columns={lev: "group"}).assign(level=lev, cells=label))
    S = pd.concat(parts, ignore_index=True)
    S.round(3).to_csv(OUT / f"k95_ci_{task}_summary.csv", index=False)
    print(S.round(2).to_string(index=False))
    write_table()


def write_table():
    L = ["# RQ2: labelled target beans per class to reach 95% of in-dataset accuracy",
         "", "Median over source -> target cells; 95% bootstrap CI over test beans (paired, 1,000 draws, photo groups resampled) in brackets.",
         "Cells that never reach 95% by k = 200 are left out of the median and counted in 'reached'.",
         "Binary: balanced accuracy. Defect types: chance-corrected balanced accuracy on the shared classes, with",
         "the in-dataset reference scored on the same classes. Generated by src/eval/fewshot_ci.py.",
         f"The paper uses cells with at least {MIN_TEST} test beans ('>= {MIN_TEST}' columns); 'all cells' is shown",
         "for comparison. A k of 0 means the model needs no target labels. With very few test beans a bootstrap",
         "cannot show the uncertainty (every resample looks alike), so a narrow CI there means 'too few beans to",
         "tell', not 'precise'.", ""]
    m = f"min{MIN_TEST}"
    for task, title in (("binary", "Binary (normal vs defect)"), ("fine", "Defect types")):
        f = OUT / f"k95_ci_{task}_summary.csv"
        if not f.exists():
            continue
        S = pd.read_csv(f)
        curve = pd.read_csv(OUT / f"curve_{task}.csv")

        def cell(r):
            return "-" if r is None else f"{fmt(r.median_k95)} [{fmt(r.median_lo)}, {fmt(r.median_hi)}]"

        def reached(r):
            return "-" if r is None else f"{100 * r.share_reached:.0f}% of {r.n_cells}"

        def get(level, group, cells):
            g = S[(S.level == level) & (S.group == group) & (S.cells == cells)]
            return next(g.itertuples()) if len(g) else None

        L += [f"## {title}", "",
              f"| Model | Beans per class, >= {MIN_TEST} [95% CI] | Reached, >= {MIN_TEST} | Beans per class, all cells [95% CI] | Reached, all | Score k=0 / 50 / 200 |",
              "| --- | --- | --- | --- | --- | --- |"]
        names = [b for b in NAMES if b in set(S[S.level == "backbone"].group)]
        for g in names + ["fine-tuned (pooled)", "frozen + linear (pooled)"]:
            lev = "backbone" if g in NAMES else "family"
            a, b = get(lev, g, m), get(lev, g, "all")
            if lev == "backbone":
                cu = curve[curve.backbone == g].set_index("k").score
                sc = f"{100 * cu.get(0, np.nan):.1f} / {100 * cu.get(50, np.nan):.1f} / {100 * cu.get(200, np.nan):.1f}"
            else:
                sc = ""
            L.append(f"| {NAMES.get(g, g)} | {cell(a)} | {reached(a)} | {cell(b)} | {reached(b)} | {sc} |")
        L += ["", f"| Target | Beans per class, >= {MIN_TEST} [95% CI] | Reached, >= {MIN_TEST} | Beans per class, all cells [95% CI] | Reached, all | Smallest test set |",
              "| --- | --- | --- | --- | --- | --- |"]
        for t in sorted(S[S.level == "target"].group.unique()):
            a, b = get("target", t, m), get("target", t, "all")
            L.append(f"| {t} | {cell(a)} | {reached(a)} | {cell(b)} | {reached(b)} | {b.min_n_test} |")
        C = pd.read_csv(OUT / f"k95_ci_{task}.csv")
        small = C[C.n_test < SMALL].sort_values(["target", "n_test", "backbone"])
        if len(small):
            L += ["", f"Cells with fewer than {SMALL} test beans (per-cell k95 and its CI; below {MIN_TEST} = left out of the paper medians):", "",
                  "| Model | Source -> target | Test beans | Beans per class [95% CI] |", "| --- | --- | --- | --- |"]
            for r in small.itertuples():
                L.append(f"| {NAMES.get(r.backbone, r.backbone)} | {r.source} -> {r.target} | {r.n_test} | "
                         f"{fmt(r.k95 if r.k95 == r.k95 else np.inf)} [{fmt(r.k95_lo if r.k95_lo == r.k95_lo else np.inf)}, "
                         f"{fmt(r.k95_hi if r.k95_hi == r.k95_hi else np.inf)}] |")
        L.append("")
    (OUT / "rq2_table.md").write_text("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    main(a.task, a.boot)
