"""Fixes for false alarms on new datasets, binary task, 12 unseen pairs (results/shift_fixes/PLAN.md).

Usage: python src/eval/shift_fixes.py summary        all steps, then summary.csv/.md, summary_ci.csv, summary_methods.csv
       python src/eval/shift_fixes.py e1 e2 ...      chosen steps only (rows_<steps>.csv)
Every method is scored on the target TEST split only. Target data a method may use comes from the target TRAIN
split only; the column `target_data` of summary.csv states what each method saw. Scores: logit(defect) minus
logit(normal) (higher = defect); default threshold 0.

Metrics per method x model x pair x seed: balanced accuracy, normal recall (1 - false-reject rate), defect recall,
AUROC, and defect recall at 5% and 10% false reject on the target test split (threshold = 95th / 90th percentile
of the test-split normal scores; an operating-point summary, not a usable threshold). Methods that draw beans
(E1, E4) are averaged over their draws. Group-bootstrap 95% CIs (1,000 draws, split groups as in the paper)
for balanced accuracy, normal and defect recall of the seed-mean, per method x model x pair: summary_ci.csv.
"""
import glob
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import cross_analysis as ca  # noqa: E402
import error_analysis as ea  # noqa: E402

OUT = ROOT / "results/shift_fixes"
BIN = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
PAIRS = [(s, t) for s in BIN for t in BIN if s != t]
NS, FRS, DRAWS = (25, 50, 100, 200), (0.05, 0.10), 10
CS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
SPLITS = {d: pd.read_csv(ROOT / "splits" / f"{d}.csv") for d in BIN}
ROWS = []
SC = {}  # (method, model, source, target, seed) -> per-bean test scores and thresholds, for the bootstrap


# ------------------------------------------------------------------ metrics
def metrics(y, s, t=0.0):
    p = s > t
    n0, n1 = (y == 0), (y == 1)
    nr = float((~p[n0]).mean()) if n0.any() else np.nan
    dr = float(p[n1].mean()) if n1.any() else np.nan
    out = {"bal_acc": np.nanmean([nr, dr]), "normal_recall": nr, "defect_recall": dr, "auroc": ea.auroc(y, s)}
    for fr in FRS:
        q = np.quantile(s[n0], 1 - fr) if n0.any() else np.nan
        out[f"dr_at_fr{int(fr * 100)}"] = float((s[n1] > q).mean()) if n1.any() else np.nan
    return out


def keep(method, model, src, tgt, seed, ids, y, pairs):
    """Store per-bean scores (pairs = [(scores, threshold), ...], averaged over) for the group bootstrap."""
    SC[(method, model, src, tgt, seed)] = {"ids": np.asarray(ids), "y": np.asarray(y), "pairs": pairs}


def add(method, needs, seen, model, src, tgt, seed, y, s, t=0.0, ids=None, **extra):
    m = metrics(y, s, t)
    ROWS.append({"method": method, "needs": needs, "target_data": seen, "model": model, "source": src, "target": tgt,
                 "seed": seed, "n_test": len(y), **m, **extra})
    if ids is not None:
        keep(method, model, src, tgt, seed, ids, y, [(np.asarray(s), t)])
    return m


def draw_normals(tgt, n, d):
    sp = SPLITS[tgt]
    pool = np.where((sp.split == "train") & (sp.binary == 0))[0]
    h = int(hashlib.md5(f"{tgt}|normals|{n}|{d}".encode()).hexdigest()[:8], 16)
    return sp.crop_id.to_numpy()[np.random.default_rng(h).permutation(pool)[:min(n, len(pool))]]


def e1_rows(method_base, needs_base, model, src, tgt, seed, score_by_id, test_y, test_s, extra_seen="", test_ids=None):
    """Normal-only threshold: reject fr of n drawn normal train beans; averaged over DRAWS draws."""
    test_s = np.asarray(test_s)
    for n in NS:
        for fr in FRS:
            acc, ts = [], []
            for d in range(DRAWS):
                ids = draw_normals(tgt, n, d)
                t = np.quantile(score_by_id.loc[ids].to_numpy(), 1 - fr)
                ts.append(t)
                acc.append(metrics(test_y, test_s, t))
            m = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
            n_used = min(n, int(((SPLITS[tgt].split == "train") & (SPLITS[tgt].binary == 0)).sum()))
            if test_ids is not None:
                keep(f"{method_base} + normal threshold {int(fr * 100)}% (n={n})", model, src, tgt, seed, test_ids,
                     test_y, [(test_s, t) for t in ts])
            ROWS.append({"method": f"{method_base} + normal threshold {int(fr * 100)}% (n={n})",
                         "needs": "normal target beans", "target_data": f"{n_used} normal train-split beans (labels: normal only)"
                         + extra_seen, "model": model, "source": src, "target": tgt, "seed": seed,
                         "n_test": len(test_y), **m, "n_normals": n_used, "fr_target": fr})


# ------------------------------------------------------------------ E1
def e1():
    runs = ea.load_binary()
    for (bb, seed, src), d in sorted(runs.items()):
        ins = d[d.dataset == src]
        add("In-dataset reference (source test split)", "reference", "none (source test split)", bb, src, src, seed,
            ins.y.to_numpy(), ins.score.to_numpy(), ids=ins.crop_id.to_numpy())
        for tgt in BIN:
            if tgt == src:
                continue
            g = d[d.dataset == tgt].set_index("crop_id")
            te = g[g.split == "test"]
            add("No fix (k = 0)", "nothing", "none", bb, src, tgt, seed, te.y.to_numpy(), te.score.to_numpy(),
                ids=te.index.to_numpy())
            e1_rows("No fix", "normal target beans", bb, src, tgt, seed, g.score, te.y.to_numpy(), te.score.to_numpy(),
                    test_ids=te.index.to_numpy())
    # few-shot fine-tuned models at the default threshold (test-split scores only were saved)
    for p in sorted(glob.glob(str(ROOT / "results/runs/cs-fs-bin-*/preds/fs__binary__*.csv.gz"))):
        if "/._" in p:
            continue
        m = re.match(r"fs__binary__(.+?)__(.+?)__(.+?)__k(\d+)__s(\d)\.csv\.gz", pathlib.Path(p).name)
        src, tgt, bb, k, seed = m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
        if k not in (10, 25, 50, 100, 200):
            continue
        d = pd.read_csv(p)
        add(f"Few-shot fine-tuning (k = {k})", "labelled target beans",
            f"{k} normal + {k} defect labelled train/val-split beans", bb, src, tgt, seed,
            d.y.to_numpy(), (d.logit_1 - d.logit_0).to_numpy(), ids=d.crop_id.to_numpy())


# ------------------------------------------------------------------ E2 (and the frozen half of E5)
def embeddings(bb):
    z = np.load(ROOT / f"results/runs/cs-embed/emb/{bb}.npz")
    E = z["emb"].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    return pd.DataFrame(E, index=z["ids"])


def fit_probe(E, train_ids, ytr, val_ids, yva):
    """Exactly the recipe of src/eval/linear_probe.py: balanced logistic regression, C on val macro F1."""
    best = (-1, None)
    for C in CS:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=1)
        clf.fit(E.loc[train_ids].to_numpy(), ytr)
        f = f1_score(yva, clf.predict(E.loc[val_ids].to_numpy()), average="macro")
        if f > best[0]:
            best = (f, clf)
    return best[1]


def ids_of(ds, split, label=None):
    sp = SPLITS[ds]
    m = sp.split == split if isinstance(split, str) else sp.split.isin(split)
    if label is not None:
        m &= sp.binary == label
    return sp.crop_id[m].to_numpy(), sp.binary[m].to_numpy()


def e2():
    saved = ea.load_binary()
    for bb in ("dinov2_s14", "dinov2_b14", "clip_b16"):
        E = embeddings(bb)
        for src in BIN:
            tr, ytr = ids_of(src, "train")
            va, yva = ids_of(src, "val")
            clf = fit_probe(E, tr, ytr, va, yva)
            mu_s, sd_s = E.loc[tr].mean().to_numpy(), E.loc[tr].std().to_numpy() + 1e-6
            name = f"{bb}_linear"
            for tgt in BIN:
                if tgt == src:
                    continue
                ttr, _ = ids_of(tgt, "train")
                tte, yte = ids_of(tgt, "test")
                mu_t, sd_t = E.loc[ttr].mean().to_numpy(), E.loc[ttr].std().to_numpy() + 1e-6
                allids = SPLITS[tgt].crop_id.to_numpy()
                X = E.loc[allids].to_numpy()
                base = pd.Series(clf.decision_function(X), index=allids)
                # check: the refit probe reproduces the saved predictions of the paper
                sv = saved[(name, 1, src)]
                sv = sv[sv.dataset == tgt].set_index("crop_id").score.reindex(allids).to_numpy()
                assert np.max(np.abs(sv - base.to_numpy())) < 0.01, (bb, src, tgt, np.max(np.abs(sv - base.to_numpy())))
                for tag, Xt in (("centred", X - mu_t + mu_s), ("standardised", (X - mu_t) / sd_t * sd_s + mu_s)):
                    s = pd.Series(clf.decision_function(Xt), index=allids)
                    seen = "all unlabelled train-split images (mean" + (" and std" if tag == "standardised" else "") + ")"
                    for seed in (1, 2, 3):  # the probe is deterministic; repeated so every model has 3 seed rows
                        add(f"Feature {tag} (frozen probes)", "unlabelled target beans", seen, name, src, tgt, seed,
                            yte, s.loc[tte].to_numpy(), ids=tte)
                        e1_rows(f"Feature {tag}", "normal target beans", name, src, tgt, seed, s,
                                yte, s.loc[tte].to_numpy(), extra_seen="; " + seen, test_ids=tte)


# ------------------------------------------------------------------ E3 AdaBN
def e3():
    files = sorted(glob.glob(str(ROOT / "results/runs/cs-sf-adabn/preds/adabn__*.csv.gz")))
    files = [f for f in files if "/._" not in f]
    if not files:
        return "no AdaBN predictions found"
    for p in files:
        src, tgt, bb, seed = re.match(r"adabn__binary__(.+?)__(.+?)__(.+?)__s(\d)", pathlib.Path(p).name).groups()
        d = pd.read_csv(p).set_index("crop_id")
        d["score"] = d.logit_1 - d.logit_0
        te = d[d.split == "test"]
        # same kernel, same checkpoint, batch-norm statistics left as trained: the paired no-fix scores
        add("No fix (k = 0), rerun in the AdaBN kernel", "reference", "none", bb, src, tgt, int(seed),
            te.y.to_numpy(), (te.base_logit_1 - te.base_logit_0).to_numpy(), ids=te.index.to_numpy())
        add("AdaBN (CNNs)", "unlabelled target beans", "all unlabelled train-split images (batch-norm statistics)",
            bb, src, tgt, int(seed), te.y.to_numpy(), te.score.to_numpy(), ids=te.index.to_numpy())
        e1_rows("AdaBN", "normal target beans", bb, src, tgt, int(seed), d.score, te.y.to_numpy(), te.score.to_numpy(),
                extra_seen="; all unlabelled train-split images", test_ids=te.index.to_numpy())
    return f"{len(files)} AdaBN files"


# ------------------------------------------------------------------ E4 PatchCore
def e4():
    p = ROOT / "results/runs/cs-sf-patchcore/preds/patchcore_scores.csv.gz"
    if not p.exists():
        return "no PatchCore scores found"
    P = pd.read_csv(p)
    for (feat, tgt), gt in P.groupby(["features", "target"]):
        cap = int(gt.n_bank.max())  # banks are capped at the normals left after the 50 held out (Gope 129, j4ckdev 89)
        for n in NS:
            g = gt[gt.n_bank == min(n, cap)]
            for fr in FRS:
                acc, pairs = [], []
                for draw, h in g.groupby("draw"):
                    held = h[h.role == "held_normal"].score.to_numpy()
                    te = h[h.role == "test"].sort_values("crop_id")
                    t = np.quantile(held, 1 - fr)
                    acc.append(metrics(te.y.to_numpy(), te.score.to_numpy(), t))
                    pairs.append((te.score.to_numpy(), t))
                m = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
                meth = f"PatchCore {feat} (threshold {int(fr * 100)}% on 50 held-out normals, n={n})"
                keep(meth, f"patchcore_{feat}", "none", tgt, 0, te.crop_id.to_numpy(), te.y.to_numpy(), pairs)
                ROWS.append({"method": meth,
                             "needs": "normal target beans",
                             "target_data": f"{min(n, cap)} + 50 normal train-split beans (labels: normal only; no source data)",
                             "model": f"patchcore_{feat}", "source": "none", "target": tgt, "seed": 0,
                             "n_test": len(te), **m, "n_normals": min(n, cap) + 50, "fr_target": fr})
    return f"{len(P)} PatchCore score rows"


# ------------------------------------------------------------------ E5 pooled leave-one-dataset-out
def e5():
    msg = []
    # frozen DINOv2-B + linear head, pooled on the train/val splits of the 3 other datasets (CPU)
    E = embeddings("dinov2_b14")
    for tgt in BIN:
        parts = [d for d in BIN if d != tgt]
        tr = np.concatenate([ids_of(d, "train")[0] for d in parts])
        ytr = np.concatenate([ids_of(d, "train")[1] for d in parts])
        va = np.concatenate([ids_of(d, "val")[0] for d in parts])
        yva = np.concatenate([ids_of(d, "val")[1] for d in parts])
        clf = fit_probe(E, tr, ytr, va, yva)
        allids = SPLITS[tgt].crop_id.to_numpy()
        s = pd.Series(clf.decision_function(E.loc[allids].to_numpy()), index=allids)
        tte, yte = ids_of(tgt, "test")
        for seed in (1, 2, 3):
            add("Pooled training, 3 datasets (leave target out)", "nothing", "none", "dinov2_b14_linear", "pooled", tgt,
                seed, yte, s.loc[tte].to_numpy(), ids=tte)
            e1_rows("Pooled training", "normal target beans", "dinov2_b14_linear", "pooled", tgt, seed, s, yte,
                    s.loc[tte].to_numpy(), test_ids=tte)
    msg.append("frozen pooled done")
    files = [f for f in glob.glob(str(ROOT / "results/runs/cs-sf-lodo-s*/preds/binary__lodo-*.csv.gz")) if "/._" not in f]
    for p in sorted(files):
        tgt, seed = re.match(r"binary__lodo-(.+?)__dinov2_b14__s(\d)", pathlib.Path(p).name).groups()
        d = pd.read_csv(p)
        d = d[d.dataset == tgt].set_index("crop_id")
        d["score"] = d.logit_1 - d.logit_0
        te = d[d.split == "test"]
        add("Pooled training, 3 datasets (leave target out)", "nothing", "none", "dinov2_b14", "pooled", tgt, int(seed),
            te.y.to_numpy(), te.score.to_numpy(), ids=te.index.to_numpy())
        e1_rows("Pooled training", "normal target beans", "dinov2_b14", "pooled", tgt, int(seed), d.score,
                te.y.to_numpy(), te.score.to_numpy(), test_ids=te.index.to_numpy())
    msg.append(f"{len(files)} fine-tuned pooled files")
    return "; ".join(msg)


# ------------------------------------------------------------------ E6
def e6():
    msg = []
    files = [f for f in glob.glob(str(ROOT / "results/runs/*/preds/binary__*__dinov2_b14__s*__masked.csv.gz")) if "/._" not in f]
    for p in sorted(files):
        src, seed = re.match(r"binary__(.+?)__dinov2_b14__s(\d)__masked", pathlib.Path(p).name).groups()
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        for tgt in BIN:
            if tgt == src:
                continue
            te = d[(d.dataset == tgt) & (d.split == "test")]
            add("Bean-only images (train and test)", "nothing", "none", "dinov2_b14", src, tgt, int(seed),
                te.y.to_numpy(), te.score.to_numpy(), ids=te.crop_id.to_numpy())
    msg.append(f"{len(files)} bean-only files (factor test)")
    files = [f for f in glob.glob(str(ROOT / "results/runs/cs-sf-aug-s*/preds/binary__*__strongaug.csv.gz")) if "/._" not in f]
    for p in sorted(files):
        src, seed = re.match(r"binary__(.+?)__dinov2_b14__s(\d)__strongaug", pathlib.Path(p).name).groups()
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        for tgt in BIN:
            if tgt == src:
                continue
            te = d[(d.dataset == tgt) & (d.split == "test")]
            add("Stronger augmentation", "nothing", "none", "dinov2_b14", src, tgt, int(seed),
                te.y.to_numpy(), te.score.to_numpy(), ids=te.crop_id.to_numpy())
    msg.append(f"{len(files)} strong-augmentation files")
    return "; ".join(msg)


# ------------------------------------------------------------------ summary
# Rows of summary.md: (group, label, method, model or None for all models). Missing methods are left out.
G_REF, G_NO, G_UNL, G_NOR, G_LAB = ("Reference", "Needs nothing from the target", "Needs unlabelled target beans",
                                    "Needs normal target beans", "Needs labelled target beans")
HEAD = [
    (G_REF, "In-dataset (source test split)", "In-dataset reference (source test split)", None),
    (G_REF, "No fix, unseen dataset (k = 0)", "No fix (k = 0)", None),
    (G_REF, "Few-shot fine-tuning, k = 25", "Few-shot fine-tuning (k = 25)", None),
    (G_NO, "Pooled training, fine-tuned DINOv2-B", "Pooled training, 3 datasets (leave target out)", "dinov2_b14"),
    (G_NO, "Pooled training, frozen DINOv2-B", "Pooled training, 3 datasets (leave target out)", "dinov2_b14_linear"),
    (G_NO, "Bean-only images, DINOv2-B", "Bean-only images (train and test)", None),
    (G_NO, "Stronger augmentation, DINOv2-B", "Stronger augmentation", None),
    (G_UNL, "Feature centring, frozen probes", "Feature centred (frozen probes)", None),
    (G_UNL, "Feature standardisation, frozen probes", "Feature standardised (frozen probes)", None),
    (G_UNL, "AdaBN, ResNet-50 and EfficientNet-B0", "AdaBN (CNNs)", None),
    (G_NOR, "Normal-only threshold 10%, n = 25", "No fix + normal threshold 10% (n=25)", None),
    (G_NOR, "Normal-only threshold 10%, n = 100", "No fix + normal threshold 10% (n=100)", None),
    (G_NOR, "Normal-only threshold 5%, n = 100", "No fix + normal threshold 5% (n=100)", None),
    (G_NOR, "Centring + threshold 10%, n = 100", "Feature centred + normal threshold 10% (n=100)", None),
    (G_NOR, "AdaBN + threshold 10%, n = 100", "AdaBN + normal threshold 10% (n=100)", None),
    (G_NOR, "Pooled fine-tuned + threshold 10%, n = 100", "Pooled training + normal threshold 10% (n=100)", "dinov2_b14"),
    (G_NOR, "Pooled frozen + threshold 10%, n = 100", "Pooled training + normal threshold 10% (n=100)",
     "dinov2_b14_linear"),
    (G_NOR, "PatchCore WRN-50, n = 100 (+50)", "PatchCore wrn50 (threshold 10% on 50 held-out normals, n=100)", None),
    (G_NOR, "PatchCore DINOv2-B, n = 100 (+50)",
     "PatchCore dinov2_b14 (threshold 10% on 50 held-out normals, n=100)", None),
    (G_LAB, "Few-shot fine-tuning, k = 10", "Few-shot fine-tuning (k = 10)", None),
    (G_LAB, "Few-shot fine-tuning, k = 50", "Few-shot fine-tuning (k = 50)", None),
    (G_LAB, "Few-shot fine-tuning, k = 200", "Few-shot fine-tuning (k = 200)", None),
]
MCOLS = ["bal_acc", "normal_recall", "defect_recall", "auroc", "dr_at_fr5", "dr_at_fr10"]
BOOT = 1000


def subset(R, method, model):
    S = R[R.method == method]
    return S if model is None else S[S.model == model]


def boot_keys(keys):
    """Group bootstrap (photo groups of each target test split, as in the paper; one draw per target shared by all
    methods, seeds and sources). Returns {key: B x 3 array of (balanced accuracy, normal recall, defect recall)}."""
    out, by_t = {}, {}
    for k in keys:
        by_t.setdefault(k[3], []).append(k)
    for tgt, ks in by_t.items():
        ids = SPLITS[tgt].crop_id[SPLITS[tgt].split == "test"].to_numpy()
        pos = {c: i for i, c in enumerate(ids)}
        members = ca.group_members(tgt, ids)
        rng = np.random.default_rng(int(hashlib.md5(f"{tgt}|boot".encode()).hexdigest()[:8], 16))
        cnt = np.stack([np.bincount(rng.integers(0, len(members), len(members)), minlength=len(members))
                        for _ in range(BOOT)]).astype(np.float32)
        gid = np.empty(len(ids), int)
        for j, m in enumerate(members):
            gid[m] = j
        W = cnt[:, gid]  # B x n bean weights
        for k in ks:
            e = SC[k]
            ix = np.array([pos[c] for c in e["ids"]])
            y = np.zeros(len(ids), int) - 1
            y[ix] = e["y"]
            n0, n1 = (y == 0).astype(np.float32), (y == 1).astype(np.float32)
            cols = []
            for sc, t in e["pairs"]:
                p = np.zeros(len(ids), bool)
                p[ix] = np.asarray(sc) > t
                cols += [n0 * ~p, n1 * p]
            A = W @ np.stack(cols, 1)  # B x 2P
            d0, d1 = W @ n0, W @ n1
            nr = (A[:, 0::2] / d0[:, None]).mean(1)
            dr = (A[:, 1::2] / d1[:, None]).mean(1)
            out[k] = np.stack([(nr + dr) / 2, nr, dr], 1)
    return out


def pct(x, d=1):
    return "" if pd.isna(x) else f"{100 * x:.{d}f}"


def summary(R):
    R = R.copy()
    for c in MCOLS:
        R[c] = R[c].astype(float)
    R.round(4).to_csv(OUT / "summary.csv", index=False)
    head = [(g, lab, m, mod) for g, lab, m, mod in HEAD if len(subset(R, m, mod))]
    keys = [k for k in SC if any(k[0] == m and (mod is None or k[1] == mod) for _, _, m, mod in head)]
    B = boot_keys(keys)
    nofix = R[R.method == "No fix (k = 0)"]
    # per method x model x pair CIs (seed mean)
    ci = []
    for _, _, m, mod in head:
        ks = [k for k in keys if k[0] == m and (mod is None or k[1] == mod)]
        for cell in sorted({k[1:4] for k in ks}):
            kk = [k for k in ks if k[1:4] == cell]
            b = np.mean([B[k] for k in kk], 0)
            S = R[(R.method == m) & (R.model == cell[0]) & (R.source == cell[1]) & (R.target == cell[2])]
            r = {"method": m, "model": cell[0], "source": cell[1], "target": cell[2], "n_seeds": len(kk)}
            for j, c in enumerate(["bal_acc", "normal_recall", "defect_recall"]):
                r.update({c: S[c].mean(), f"{c}_lo": np.percentile(b[:, j], 2.5), f"{c}_hi": np.percentile(b[:, j], 97.5)})
            ci.append(r)
    pd.DataFrame(ci).round(4).to_csv(OUT / "summary_ci.csv", index=False)
    # method rows
    rows = []
    for g, lab, m, mod in head:
        S = subset(R, m, mod)
        ks = [k for k in keys if k[0] == m and (mod is None or k[1] == mod)]
        b = np.mean([B[k] for k in ks], 0)
        models = sorted(S.model.unique())
        base = nofix[nofix.target.isin(S.target.unique())]
        if set(models) & set(base.model):
            base = base[base.model.isin(models)]
        if not set(S.source) & {"pooled", "none"}:
            base = base[base.source.isin(S.source.unique())]
        if m.startswith("AdaBN"):  # paired: same kernel run without adapted statistics
            base = R[R.method == "No fix (k = 0), rerun in the AdaBN kernel"]
        r = {"group": g, "label": lab, "method": m, "models": ", ".join(models), "n_cells": len(S),
             "target_data": S.target_data.iloc[0], **{c: S[c].mean() for c in MCOLS},
             "k0_same_models_bal_acc": base.bal_acc.mean() if g != G_REF else np.nan,
             "k0_same_models_normal_recall": base.normal_recall.mean() if g != G_REF else np.nan}
        for j, c in enumerate(["bal_acc", "normal_recall", "defect_recall"]):
            r[f"{c}_lo"], r[f"{c}_hi"] = np.percentile(b[:, j], 2.5), np.percentile(b[:, j], 97.5)
        rows.append(r)
    M = pd.DataFrame(rows)
    M.round(4).to_csv(OUT / "summary_methods.csv", index=False)

    L = ["# Fixes for false alarms on new datasets: summary", "",
         "Binary task, 12 unseen dataset pairs, scored on the target **test** split (in-dataset row: source test split).",
         "Mean over models, pairs and seeds (and over the 10 bean draws for normal-only thresholds and PatchCore).",
         "Brackets: 95% group-bootstrap CI of that mean (1,000 draws of photo groups per target test split).",
         "Normal recall = 1 - false-reject rate. DR@10% FR: defect recall when the threshold rejects 10% of the",
         "target test-split normals (an operating-point summary that uses test labels, not a usable threshold).",
         "\"k = 0, same models\": balanced accuracy of the same models on the same pairs with no fix.", "",
         "| Method | Target data seen | Models | Bal. acc. | Normal recall | Defect recall | DR@10% FR | AUROC "
         "| k = 0, same models |", "|---|---|---|---|---|---|---|---|---|"]
    for g in (G_REF, G_NO, G_UNL, G_NOR, G_LAB):
        Mg = M[M.group == g]
        if not len(Mg):
            continue
        L.append(f"| **{g}** | | | | | | | | |")
        for _, r in Mg.iterrows():
            ci3 = [f"{pct(r[c])} [{pct(r[c + '_lo'])}, {pct(r[c + '_hi'])}]"
                   for c in ("bal_acc", "normal_recall", "defect_recall")]
            L.append(f"| {r.label} | {r.target_data} | {model_names(r.models)} | {' | '.join(ci3)} | "
                     f"{pct(r.dr_at_fr10)} | {pct(r.auroc)} | {pct(r.k0_same_models_bal_acc)} |")
    # which fixes reach <= 10% false reject, per target
    L += ["", "## False reject of 10% or less (normal recall >= 90%), per target", "",
          "Mean over the models, source datasets and seeds of each method. Cells: normal recall / defect recall;",
          "**bold** = normal recall >= 90%.", "",
          "| Method | " + " | ".join(ca_short(t) for t in BIN) + " |", "|---|" + "---|" * len(BIN)]
    for g, lab, m, mod in head:
        if g == G_REF and not m.startswith(("No fix", "Few")):
            continue
        S = subset(R, m, mod)
        cells = []
        for t in BIN:
            St = S[S.target == t]
            if not len(St):
                cells.append("")
                continue
            nr, dr = St.normal_recall.mean(), St.defect_recall.mean()
            c = f"{pct(nr, 0)} / {pct(dr, 0)}"
            cells.append(f"**{c}**" if nr >= 0.90 else c)
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    # pooled vs single-source
    P = R[R.method == "Pooled training, 3 datasets (leave target out)"]
    if len(P):
        L += ["", "## Pooled training vs the mean of the 3 single-source models (same target, same model)", "",
              "| Target | Model | Pooled bal. acc. | Single-source mean | Pooled normal recall | Single-source mean "
              "| Pooled AUROC | Single-source mean |", "|---|---|---|---|---|---|---|---|"]
        for (t, mod), g in P.groupby(["target", "model"]):
            b = nofix[(nofix.target == t) & (nofix.model == mod)]
            L.append(f"| {ca_short(t)} | {NICE.get(mod, mod)} | {pct(g.bal_acc.mean())} | {pct(b.bal_acc.mean())} | "
                     f"{pct(g.normal_recall.mean())} | {pct(b.normal_recall.mean())} | {pct(g.auroc.mean())} | "
                     f"{pct(b.auroc.mean())} |")
    # PatchCore vs few-shot at the same number of labelled beans
    PC = R[R.method.str.startswith("PatchCore") & (R.fr_target == 0.10)]
    FS = R[R.method.str.startswith("Few-shot")]
    if len(PC):
        L += ["", "## PatchCore vs few-shot fine-tuning by number of labelled target beans", "",
              "PatchCore saw only normal target beans (bank of n plus 50 held-out normals for the 10% threshold) and no",
              "source data. Few-shot fine-tuning saw k normal and k defect target beans plus the source dataset.",
              "Mean over the 4 targets (few-shot: also over 3 fine-tuned models, 3 sources and 3 seeds).",
              "Gope and j4ckdev have only 179 and 139 normal train beans, so their banks stop at 129 and 89 (n = 200",
              "uses 129 and 89; for j4ckdev n = 100 also uses 89). Label counts are nominal.", "",
              "| Method | Labelled target beans | Bal. acc. | Normal recall | Defect recall | AUROC |",
              "|---|---|---|---|---|---|"]
        rr = []
        for meth, g in PC.groupby("method"):
            n = int(re.search(r"n=(\d+)", meth).group(1))
            rr.append((n + 50, meth.split(" (")[0].replace("dinov2_b14", "DINOv2-B").replace("wrn50", "WRN-50")
                       + f", n = {n} + 50 normal", g))
        for k, g in FS.groupby(FS.method.str.extract(r"k = (\d+)")[0].astype(int)):
            rr.append((2 * k, f"Few-shot fine-tuning, k = {k}", g))
        for n, lab, g in sorted(rr, key=lambda x: (x[0], x[1])):
            gt = g.groupby("target")[["bal_acc", "normal_recall", "defect_recall", "auroc"]].mean().mean()
            L.append(f"| {lab} | {n} | {pct(gt.bal_acc)} | {pct(gt.normal_recall)} | {pct(gt.defect_recall)} | "
                     f"{pct(gt.auroc)} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    return f"{len(R)} rows, {len(M)} summary rows, {len(ci)} CI cells"


NICE = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "swin_t": "Swin-T", "dinov2_s14": "DINOv2-S",
        "dinov2_b14": "DINOv2-B", "dinov2_s14_linear": "DINOv2-S probe", "dinov2_b14_linear": "DINOv2-B probe",
        "clip_b16_linear": "CLIP probe", "patchcore_wrn50": "WRN-50 patches", "patchcore_dinov2_b14": "DINOv2-B patches"}


def model_names(models):
    ms = models.split(", ")
    return "all 8" if len(ms) == 8 else ", ".join(NICE.get(m, m) for m in ms)


def ca_short(t):
    return {"usk_coffee": "USK", "gope": "Gope", "ws_green_beans": "WS", "j4ckdev_colombia": "j4ckdev"}[t]


STEPS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    do_sum = "summary" in sys.argv[1:]
    want = [a for a in sys.argv[1:] if a in STEPS] or list(STEPS)
    log = {}
    for k in want:
        log[k] = STEPS[k]() or "done"
        print(k, log[k], flush=True)
    R = pd.DataFrame(ROWS)
    if do_sum:
        log["summary"] = summary(R)
        print(log["summary"])
        json.dump(log, open(OUT / "log.json", "w"), indent=1)
    else:
        R.round(4).to_csv(OUT / f"rows_{'_'.join(want)}.csv", index=False)
        json.dump(log, open(OUT / f"log_{'_'.join(want)}.json", "w"), indent=1)
    print(len(R), "rows")
