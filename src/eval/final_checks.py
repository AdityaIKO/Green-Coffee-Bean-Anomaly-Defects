"""Final checks on saved results (task A1-checks). CPU only; reads saved predictions, changes no existing file.

Usage: .venv/bin/python src/eval/final_checks.py [overlap] [gope] [gopewide] [gap] [black] [table]      (default: all)
Writes results/final/checks/*.csv and, for "black", private crop grids in _private/checks/ (not released).
  overlap  bank / threshold / test beans: bean, split-group and near-duplicate overlap; disjoint recomputation
  gope     rotated and flipped copies in the Gope defect project (file names __rot90, __fliph, ...) across splits
  gopewide Gope copies without a marker in the file name
  gap      share of the gap recovered with the source or the target in-dataset balanced accuracy as the ceiling
  black    black beans per dataset, split and original label; where j4ckdev models send GCB's black beans
  table    dataset_table.csv/.md from the data inventory (docs/datasets.md, docs/licences.md, data/manifest.csv)
"""
import hashlib
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in ("src/eval", "src/prep"):
    sys.path.insert(0, str(ROOT / p))
import error_analysis as ea  # noqa: E402
import fine_analysis as fa  # noqa: E402
import shift_fixes as sf  # noqa: E402
import leakage_audit as la  # noqa: E402
from bean_mask import bean_mask  # noqa: E402

OUT = ROOT / "results/final/checks"
PRIV = ROOT / "_private/checks"
BIN = sf.BIN
FINE_SETS = ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]


def save(df, name):
    df.round(4).to_csv(OUT / name, index=False)
    print(f"\n== {name}\n{df.round(4).to_string(index=False)[:6000]}", flush=True)


def gope_meta():
    I = pd.read_csv(ROOT / "data/crops/index_gope.csv")
    sp = pd.read_csv(ROOT / "splits/gope.csv").set_index("crop_id")
    I["split"], I["group"] = I.crop_id.map(sp.split), I.crop_id.map(sp.group)
    base = I.source_image.str.split("/").str[1].str.replace(r"\.rf\..*", "", regex=True)
    m = base.str.extract(r"^(.*?)(?:__(rot-?\d+|flip[hv]))?_(?:jpg|png)$")
    I["project"], I["stem"], I["copy"] = I.source_image.str.split("/").str[0], m[0], m[1].fillna("plain name")
    I["bean"] = I.project + "/" + I.stem
    return I


# ------------------------------------------------------------------ 1 overlap
def patchcore_sets(tgt, draw):
    """The kernel's own draw (kaggle/runs/cs-sf-patchcore): 50 held-out normals, the rest is the bank pool."""
    sp = sf.SPLITS[tgt]
    normals = np.where((sp.split == "train") & (sp.binary == 0))[0]
    h = int(hashlib.md5(f"{tgt}|patchcore|{draw}".encode()).hexdigest()[:8], 16)
    perm = np.random.default_rng(h).permutation(normals)
    c = sp.crop_id.to_numpy()
    return c[perm[:50]], c[perm[50:]]


def normal_pairs(tgt):
    """Every pair of normal beans (no hash pre-filter), best of 8 rotations/flips, rule of the leakage audit;
    plus shape >= 0.98 with DINOv2-B cosine >= 0.95 (catches three same-bean pairs just under the texture cut)."""
    sp = sf.SPLITS[tgt]
    ids = sp.crop_id[sp.binary == 0].to_numpy()
    t = np.load(ROOT / "data/crops/_thumbs.npz")
    pos = {c: k for k, c in enumerate(t["ids"].tolist())}
    X = t["thumbs"][[pos[c] for c in ids]].astype(np.float32)
    z, zh = la.standardise(X), la.standardise(X - ndimage.gaussian_filter(X, sigma=(0, 2, 2)))
    P = [(i, j) for i in range(len(ids)) for j in range(i + 1, len(ids))]
    E = sf.embeddings("dinov2_b14").loc[ids].to_numpy()
    d = pd.DataFrame({"a": ids[[i for i, _ in P]], "b": ids[[j for _, j in P]], "shape": la.verify(z, P),
                      "texture": la.verify(zh, P), "cos": [float(E[i] @ E[j]) for i, j in P]})
    return d[((d["shape"] >= 0.90) & (d.texture >= 0.85)) | ((d["shape"] >= 0.98) & (d.cos >= 0.95))], d


def overlap():
    P = pd.read_csv(ROOT / "results/runs/cs-sf-patchcore/preds/patchcore_scores.csv.gz")
    rows, tw, new = [], [], []
    for tgt in BIN:
        sp = sf.SPLITS[tgt].set_index("crop_id")
        test = set(sp.index[sp.split == "test"])
        gr = lambda s: set(sp.group.loc[list(s)])  # noqa: E731
        dup = pd.DataFrame(columns=["a", "b"])
        if tgt in ("gope", "j4ckdev_colombia"):
            dup, allp = normal_pairs(tgt)
            for r in dup.itertuples():
                tw.append({"target": tgt, "a": r.a, "b": r.b, "split_a": sp.split[r.a], "split_b": sp.split[r.b],
                           "same_group": sp.group[r.a] == sp.group[r.b], "texture": r.texture, "cos": r.cos})
            x = allp[sp.split.reindex(allp.a).to_numpy() != sp.split.reindex(allp.b).to_numpy()]
            print(tgt, "normal pairs", len(allp), "duplicates", len(dup), "top cross-split cos",
                  x.cos.nlargest(5).round(3).tolist(), "top cross-split texture", x.texture.nlargest(5).round(3).tolist())
        twins = {}
        for r in dup.itertuples():
            twins.setdefault(r.a, set()).add(r.b)
            twins.setdefault(r.b, set()).add(r.a)
        for draw in (1, 2, 3):
            held, pool = patchcore_sets(tgt, draw)
            ex = P[(P.target == tgt) & (P.draw == draw)]
            assert set(ex.crop_id[ex.role == "held_normal"]) == set(held) and set(ex.crop_id[ex.role == "test"]) == test
            for n in sorted(ex.n_bank.unique()):
                bank = set(pool[:n])
                h_in = [c for c in held if sp.group[c] in gr(bank) or twins.get(c, set()) & bank]
                rows.append({"rows": "PatchCore", "target": tgt, "draw": draw, "n": n,
                             "beans_bank_and_threshold": len(bank & set(held)), "beans_bank_and_test": len(bank & test),
                             "beans_threshold_and_test": len(set(held) & test),
                             "groups_bank_and_test": len(gr(bank) & gr(test)),
                             "groups_threshold_and_test": len(gr(held) & gr(test)),
                             "threshold_beans_with_twin_or_photo_in_bank": len(h_in), "n_threshold": len(held)})
                if tgt not in ("gope", "j4ckdev_colombia"):
                    continue
                for feat in ("wrn50", "dinov2_b14"):
                    g = ex[(ex.features == feat) & (ex.n_bank == n)]
                    te = g[g.role == "test"]
                    hh = g[g.role == "held_normal"].set_index("crop_id").score
                    for fr in (0.05, 0.10):
                        o = sf.metrics(te.y.to_numpy(), te.score.to_numpy(), np.quantile(hh, 1 - fr))
                        k = sf.metrics(te.y.to_numpy(), te.score.to_numpy(), np.quantile(hh.drop(h_in), 1 - fr))
                        new.append({"row": f"PatchCore {feat} {int(100 * fr)}%", "target": tgt, "n": n, "draw": draw,
                                    "n_threshold_old": len(hh), "n_threshold_new": len(hh) - len(h_in),
                                    **{f"{m}_old": o[m] for m in ("bal_acc", "normal_recall", "defect_recall")},
                                    **{f"{m}_new": k[m] for m in ("bal_acc", "normal_recall", "defect_recall")}})
        for n in sf.NS:
            for d in range(sf.DRAWS):
                ids = set(sf.draw_normals(tgt, n, d))
                rows.append({"rows": "normal-only cut-off", "target": tgt, "draw": d, "n": n,
                             "beans_threshold_and_test": len(ids & test), "groups_threshold_and_test": len(gr(ids) & gr(test)),
                             "threshold_beans_with_twin_in_test": sum(bool(twins.get(c, set()) & test) for c in ids),
                             "n_threshold": len(ids)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "overlap_draws.csv", index=False)
    save(R.groupby(["rows", "target", "n"], as_index=False).max(numeric_only=True).drop(columns="draw"), "overlap_summary.csv")
    save(pd.DataFrame(tw), "normal_twins_gope_j4ckdev.csv")
    N = pd.DataFrame(new)
    save(N.groupby(["row", "target", "n"], as_index=False).mean(numeric_only=True).drop(columns="draw"), "overlap_patchcore_old_new.csv")
    # photos behind the normal beans
    ph = []
    for tgt in BIN:
        I = pd.read_csv(ROOT / f"data/crops/index_{tgt}.csv").set_index("crop_id")
        sp = sf.SPLITS[tgt]
        for lab in (0, 1):
            s = {k: set(I.source_image.loc[g.crop_id]) for k, g in sp[sp.binary == lab].groupby("split")}
            ph.append({"target": tgt, "class": ["normal", "defect"][lab], **{f"photos_{k}": len(v) for k, v in s.items()},
                       "photos_in_train_and_test": len(s["train"] & s["test"])})
    save(pd.DataFrame(ph), "photos_per_split.csv")
    centring()


def centring():
    """Feature centring + normal cut-off: the cut-off beans were part of the train-split mean. Disjoint version:
    the mean is taken over the other train-split beans. The source probe is unchanged."""
    out, SAVED = [], ea.load_binary()
    for bb in ("dinov2_s14", "dinov2_b14", "clip_b16"):
        E = sf.embeddings(bb)
        for src in BIN:
            tr, ytr = sf.ids_of(src, "train")
            va, yva = sf.ids_of(src, "val")
            clf = sf.fit_probe(E, tr, ytr, va, yva)
            mu_s = E.loc[tr].mean().to_numpy()
            for tgt in BIN:
                if tgt == src:
                    continue
                ttr = sf.ids_of(tgt, "train")[0]
                tte, yte = sf.ids_of(tgt, "test")
                w, b = clf.coef_[0], clf.intercept_[0]
                sv = SAVED[(f"{bb}_linear", 1, src)]
                sv = sv[sv.dataset == tgt].set_index("crop_id").score
                assert np.abs(sv.loc[tte].to_numpy() - clf.decision_function(E.loc[tte].to_numpy())).max() < 0.01  # same probe as the paper
                raw = pd.Series(E.loc[np.concatenate([ttr, tte])].to_numpy() @ w + b, index=np.concatenate([ttr, tte]))
                # centring adds the constant w.(mu_s - mu_t) to every score, so only mu_t's projection is needed
                proj_s = float(mu_s @ w)
                ptr = pd.Series(E.loc[ttr].to_numpy() @ w, index=ttr)
                for n in sf.NS:
                    for fr in sf.FRS:
                        for d in range(sf.DRAWS):
                            ids = sf.draw_normals(tgt, n, d)
                            rest = ptr.drop(ids)
                            for tag, mu in (("old", ptr.mean()), ("new", rest.mean())):
                                s = raw + proj_s - float(mu)
                                m = sf.metrics(yte, s.loc[tte].to_numpy(), np.quantile(s.loc[ids], 1 - fr))
                                out.append({"backbone": bb, "source": src, "target": tgt, "n": n, "fr": fr, "draw": d, "set": tag,
                                            **{k: m[k] for k in ("bal_acc", "normal_recall", "defect_recall")}})
    D = pd.DataFrame(out)
    V = D.pivot_table(index=["fr", "n"], columns="set", values=["bal_acc", "normal_recall", "defect_recall"])
    V.columns = [f"{a}_{b}" for a, b in V.columns]
    save(V.reset_index(), "overlap_centring_old_new.csv")


# ------------------------------------------------------------------ 1b Gope copies
def gope():
    I = gope_meta()
    D = I[I.project == "gope_coffeebean"].reset_index(drop=True)
    g = D.groupby("stem").agg(n=("crop_id", "size"), splits=("split", "nunique"), groups=("group", "nunique"))
    tr = set(D.stem[D.split == "train"])
    te = D[D.split == "test"]
    pub = D.published_split.replace({"valid": "val"})
    ptr = set(D.stem[pub == "train"])
    # similarity of copies against random pairs
    E = sf.embeddings("dinov2_b14").loc[D.crop_id].to_numpy()
    t = np.load(ROOT / "data/crops/_thumbs.npz")
    pos = {c: k for k, c in enumerate(t["ids"].tolist())}
    X = t["thumbs"][[pos[c] for c in D.crop_id]].astype(np.float32)
    zh = la.standardise(X - ndimage.gaussian_filter(X, sigma=(0, 2, 2)))
    S = [(i, j) for _, h in D.groupby("stem") for a, i in enumerate(h.index) for j in h.index[a + 1:]]
    r45 = np.array([("45" in D["copy"][i]) != ("45" in D["copy"][j]) for i, j in S])
    rng = np.random.default_rng(0)
    R = [(int(a), int(b)) for a, b in rng.integers(0, len(D), (5000, 2)) if D.stem[a] != D.stem[b]]
    ts, trn = la.verify(zh, S), la.verify(zh, R)
    cos = lambda P: np.array([E[i] @ E[j] for i, j in P])  # noqa: E731
    cs, cr = cos(S), cos(R)
    q = lambda v: float(np.median(v))  # noqa: E731
    facts = [("crops in the Gope defect project", len(D)), ("crops whose file name marks a rotated or flipped copy", int((D["copy"] != "plain name").sum())),
             ("base file names", len(g)), ("base names with more than one crop", int((g.n > 1).sum())),
             ("crops under those names", int(g.n[g.n > 1].sum())), ("base names in more than one of our splits", int((g.splits > 1).sum())),
             ("base names kept in one split group by the audit", int(((g.n > 1) & (g.groups == 1)).sum())),
             ("our test defects", len(te)), ("our test defects with a copy in our train split", int(te.stem.isin(tr).sum())),
             ("published test crops", int((pub == "test").sum())), ("published test crops with a copy in published train", int(D.stem[pub == "test"].isin(ptr).sum())),
             ("copy pairs", len(S)), ("copy pairs at multiples of 90 deg or flips: median texture correlation", q(ts[~r45])),
             ("copy pairs at multiples of 90 deg or flips: share with texture >= 0.85", float((ts[~r45] >= .85).mean())),
             ("copy pairs 45 deg apart: median texture correlation (rule cannot see them)", q(ts[r45])),
             ("copy pairs: median DINOv2-B cosine", q(cs)), ("copy pairs: 5th percentile DINOv2-B cosine", float(np.quantile(cs, .05))),
             ("random pairs: median texture correlation", q(trn)), ("random pairs: share with texture >= 0.85", float((trn >= .85).mean())),
             ("random pairs: median DINOv2-B cosine", q(cr)), ("random pairs: 95th percentile DINOv2-B cosine", float(np.quantile(cr, .95))),
             ("normal and peaberry crops with a copy marker", int((I[I.project != "gope_coffeebean"]["copy"] != "plain name").sum()))]
    save(pd.DataFrame(facts, columns=["fact", "value"]), "gope_copies_facts.csv")
    sib = dict(zip(D.crop_id, D.stem.isin(tr)))
    # in-dataset Gope scores with and without the test defects that have a copy in train
    rows = []
    for (bb, seed, src), d in ea.load_binary().items():
        if src != "gope":
            continue
        h = d[d.dataset == "gope"]
        assert len(h) == 758
        y, p, s = (h.y == 1).to_numpy(), (h.score > 0).to_numpy(), h.crop_id.map(sib).eq(True).to_numpy()
        nr, k = (~p[~y]).mean(), ~(y & s)
        rows.append({"task": "binary", "model": bb, "defect_recall_copy_in_train": p[y & s].mean(), "defect_recall_no_copy": p[y & ~s].mean(),
                     "score_all": (p[y].mean() + nr) / 2, "score_no_copy": (p[y & ~s].mean() + nr) / 2,
                     "n_test": len(y), "n_no_copy": int(k.sum())})
    for (bb, seed, src), (cls, d) in fa.load().items():
        if src != "gope":
            continue
        h = d[d.dataset == "gope"]
        y = h.y.to_numpy()
        p = np.array(cls)[h[[c for c in h.columns if c.startswith("logit_")]].to_numpy().argmax(1)]
        s = h.crop_id.map(sib).eq(True).to_numpy()
        sh = [c for c in cls if (y == c).any()]
        cc = lambda m: (fa.bal_acc(y[m], p[m], sh) - 1 / len(sh)) / (1 - 1 / len(sh))  # noqa: E731
        rows.append({"task": "defect type (chance-corrected)", "model": bb, "score_all": cc(np.ones(len(y), bool)),
                     "score_no_copy": cc(~s), "n_test": len(y), "n_no_copy": int((~s).sum())})
    save(pd.DataFrame(rows).groupby(["task", "model"], as_index=False).mean(), "gope_copies_in_dataset.csv")
    # few-shot draws on Gope: share of test defects with a copy among the k labelled defects
    fs = []
    for seed in (1, 2, 3):
        for k in (10, 25, 50, 100, 200):
            st = set(I.stem[I.crop_id.isin(ea.fs_draw("gope", seed, k)) & (I.binary == 1)])
            fs.append({"k": k, "seed": seed, "test_defects_with_copy_in_draw": int(te.stem.isin(st).sum()), "share": te.stem.isin(st).mean()})
    save(pd.DataFrame(fs).groupby("k", as_index=False).mean().drop(columns="seed"), "gope_copies_fewshot.csv")


def gope_wide():
    """Copies without a marker in the file name: every Gope pair with DINOv2-B cosine >= 0.85, shape >= 0.90 and
    texture >= 0.90 (no hash pre-filter), joined with the file-name copies (cosine >= 0.80) and the audit groups.
    45 degree copies are only found through their names, so this is a lower bound."""
    I = gope_meta()
    E = sf.embeddings("dinov2_b14").loc[I.crop_id].to_numpy()
    t = np.load(ROOT / "data/crops/_thumbs.npz")
    pos = {c: k for k, c in enumerate(t["ids"].tolist())}
    X = t["thumbs"][[pos[c] for c in I.crop_id]].astype(np.float32)
    z, zh = la.standardise(X), la.standardise(X - ndimage.gaussian_filter(X, sigma=(0, 2, 2)))
    par = list(range(len(I)))

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for _, h in I.groupby("group"):
        for b in h.index[1:]:
            par[fd(h.index[0])] = fd(b)
    for _, h in I.groupby("bean"):
        for a, i in enumerate(h.index):
            for j in h.index[a + 1:]:
                if E[i] @ E[j] >= 0.80:
                    par[fd(i)] = fd(j)
    i, j = np.where(np.triu(E @ E.T, 1) >= 0.85)
    P = list(zip(i.tolist(), j.tolist()))
    ok = (la.verify(zh, P) >= 0.90) & (la.verify(z, P) >= 0.90)
    keep = [q for q, k in zip(P, ok) if k]
    extra = sum(I.bean[a] != I.bean[b] and I.group[a] != I.group[b] for a, b in keep)
    for a, b in keep:
        par[fd(a)] = fd(b)
    I["cluster"] = [fd(k) for k in range(len(I))]
    d, n = I[I.binary == 1], I[I.binary == 0]
    tr = set(I.cluster[I.split == "train"])
    te = d[d.split == "test"]
    one = d.sort_values("copy", key=lambda c: c != "plain name", kind="stable").drop_duplicates("cluster").fine.value_counts()
    save(pd.DataFrame([("verified pairs", len(keep)), ("pairs found by neither file name nor audit", extra),
                       ("defect crops", len(d)), ("defect beans (clusters)", d.cluster.nunique()), ("largest cluster", int(d.cluster.value_counts().max())),
                       ("test defects with a copy in train", int(te.cluster.isin(tr).sum())), ("test defects", len(te)),
                       ("test normals with a copy in train", int(n[n.split == "test"].cluster.isin(tr).sum())),
                       ("normal beans (clusters)", n.cluster.nunique()), ("normal crops in a cluster with defects", int(n.cluster.isin(d.cluster).sum())),
                       ("defect clusters with more than one fine label", int((d.groupby("cluster").fine.nunique() > 1).sum())),
                       *[(f"one crop per bean: {c}", int(v)) for c, v in one.items()]], columns=["fact", "value"]), "gope_copies_wide_facts.csv")
    sib = set(te.crop_id[te.cluster.isin(tr)])
    rows = []
    for (bb, seed, src), dd in ea.load_binary().items():
        if src == "gope":
            h = dd[dd.dataset == "gope"]
            y, p, s = (h.y == 1).to_numpy(), (h.score > 0).to_numpy(), h.crop_id.isin(sib).to_numpy()
            nr = (~p[~y]).mean()
            rows.append({"task": "binary", "model": bb, "score_all": (p[y].mean() + nr) / 2, "score_no_copy": (p[y & ~s].mean() + nr) / 2, "n_no_copy": int((~s).sum())})
    for (bb, seed, src), (cls, dd) in fa.load().items():
        if src == "gope":
            h = dd[dd.dataset == "gope"]
            y, s = h.y.to_numpy(), h.crop_id.isin(sib).to_numpy()
            p = np.array(cls)[h[[c for c in h.columns if c.startswith("logit_")]].to_numpy().argmax(1)]
            sh = [c for c in cls if (y == c).any()]
            cc = lambda m: (fa.bal_acc(y[m], p[m], sh) - 1 / len(sh)) / (1 - 1 / len(sh))  # noqa: E731
            rows.append({"task": "defect type (chance-corrected)", "model": bb, "score_all": cc(np.ones(len(y), bool)), "score_no_copy": cc(~s), "n_no_copy": int((~s).sum())})
    save(pd.DataFrame(rows).groupby(["task", "model"], as_index=False).mean(), "gope_copies_wide_in_dataset.csv")


# ------------------------------------------------------------------ 2 gap reference
def gap():
    runs = ea.load_binary()
    IN = {}
    for (bb, seed, src), d in runs.items():
        h = d[d.dataset == src]
        IN[(bb, seed, src)] = ea.ca.bal_acc(h.y.to_numpy(), (h.score > 0).astype(int).to_numpy())
    seeds = lambda R, c: [IN[(b, s, t)] for b, s, t in zip(R[c[0]], R[c[1]], R[c[2]])]  # noqa: E731
    Q = pd.read_csv(ROOT / "results/error_analysis/threshold_repick.csv")
    Q["ceil_source"], Q["ceil_target"] = seeds(Q, ("model", "seed", "source")), seeds(Q, ("model", "seed", "target"))
    assert (Q.ceil_source - Q.in_bal_acc).abs().max() < 1e-3
    C = pd.read_csv(ROOT / "results/cross/binary_recal.csv")
    C["ceil_source"], C["ceil_target"] = seeds(C, ("backbone", "seed", "source")), seeds(C, ("backbone", "seed", "target"))
    assert (C.ceil_source - C.in_dataset_bal_acc).abs().max() < 1e-3

    def rec(D, col, base, ceil):
        g = D[ceil] - D[base]
        return ((D[col] - D[base]) / g).where(g > 0.01)

    out, cells = [], []

    def line(where, quantity, D, col, base, filt="all"):
        a, b = rec(D, col, base, "ceil_source"), rec(D, col, base, "ceil_target")
        out.append({"where": where, "quantity": quantity, "scope": filt, "cells_source": int(a.notna().sum()),
                    "cells_target": int(b.notna().sum()), "source_ceiling": a.median(), "target_ceiling": b.median()})

    for col, q in (("k10_bal_acc", "threshold, k = 10 (200 draws)"), ("k25_bal_acc", "threshold, k = 25 (200 draws)"), ("oracle_threshold_bal_acc", "best threshold on the test split")):
        line("results/cross/binary_recal.csv", q, C, col, "cross_test_bal_acc")
        for t in BIN:
            line("results/cross/binary_recal.csv", q, C[C.target == t], col, "cross_test_bal_acc", t)
    ft = Q[Q.model.isin(["resnet50", "swin_t", "dinov2_b14"])]
    for k in (10, 25, 50):
        line("results/error_analysis/threshold_repick.csv", f"re-picked threshold, k = {k}", Q, f"repick_k{k}", "k0_bal_acc")
        line("results/error_analysis/threshold_repick.csv", f"fine-tuned few-shot, k = {k}", ft, f"fewshot_k{k}", "k0_bal_acc", "ResNet-50, Swin-T, DINOv2-B")
        for t in BIN:
            line("results/error_analysis/threshold_repick.csv", f"re-picked threshold, k = {k}", Q[Q.target == t], f"repick_k{k}", "k0_bal_acc", t)
            line("results/error_analysis/threshold_repick.csv", f"fine-tuned few-shot, k = {k}", ft[ft.target == t], f"fewshot_k{k}", "k0_bal_acc", t)
        for m, h in Q.groupby("model"):
            line("results/error_analysis/threshold_repick_summary.csv", f"re-picked threshold, k = {k}", h, f"repick_k{k}", "k0_bal_acc", m)
            if h[f"fewshot_k{k}"].notna().any():
                line("results/error_analysis/threshold_repick_summary.csv", f"few-shot, k = {k}", h, f"fewshot_k{k}", "k0_bal_acc", m)
    save(pd.DataFrame(out), "gap_ceiling.csv")
    # shift-fix rows: no share of the gap is stored; computed here from the mean rows with the target's ceiling
    R = pd.read_csv(ROOT / "results/shift_fixes/summary.csv", low_memory=False)
    ceil = {(b, t): np.mean([IN[(b, s, t)] for s in (1, 2, 3) if (b, s, t) in IN]) for b in {k[0] for k in IN} for t in BIN}
    nof = R[R.method == "No fix (k = 0)"]
    M = pd.read_csv(ROOT / "results/shift_fixes/summary_methods.csv")
    sh = []
    for r in M.itertuples():
        if r.group == "Reference" and not r.method.startswith("Few"):
            continue
        S = R[R.method == r.method]
        S = S[S.model.isin(r.models.split(", "))]
        models = [m for m in r.models.split(", ") if (m, "gope") in ceil] or sorted({k[0] for k in ceil})
        base = nof[nof.model.isin(models)].groupby("target").bal_acc.mean()
        if r.method.startswith("AdaBN"):
            base = R[R.method == "No fix (k = 0), rerun in the AdaBN kernel"].groupby("target").bal_acc.mean()
        c = pd.Series({t: np.mean([ceil[(m, t)] for m in models]) for t in BIN})
        v = S.groupby("target").bal_acc.mean()
        sh.append({"method": r.label, "bal_acc": v.mean(), "no_fix_same_models": base.mean(), "target_ceiling": c.mean(),
                   "share_of_mean_gap": (v.mean() - base.mean()) / (c.mean() - base.mean()),
                   **{f"share_{t}": (v[t] - base[t]) / (c[t] - base[t]) for t in BIN}})
    save(pd.DataFrame(sh), "gap_shift_fixes.csv")


# ------------------------------------------------------------------ 3 black beans
def lum(path):
    a = np.asarray(Image.open(ROOT / path).convert("RGB"))
    m = bean_mask(a)
    return float((a[m] @ np.array([0.299, 0.587, 0.114])).mean())


def black():
    rows, lab, meta = [], [], {}
    for ds in FINE_SETS + ["usk_coffee", "ws_green_beans"]:
        I = pd.read_csv(ROOT / f"data/crops/index_{ds}.csv").merge(
            pd.read_csv(ROOT / f"splits/{ds}.csv")[["crop_id", "split"]], on="crop_id")
        meta[ds] = I
        b = I[I.fine == "black"]
        c = b.split.value_counts()
        rows.append({"dataset": ds, **{s: int(c.get(s, 0)) for s in ("train", "val", "test")}, "total": len(b),
                     "photos": b.source_image.nunique()})
        for o, g in b.groupby("orig_label"):
            c = g.split.value_counts()
            lum_v = [lum(p) for p in g.path.sample(min(60, len(g)), random_state=0)]
            lab.append({"dataset": ds, "original_label": o, **{s: int(c.get(s, 0)) for s in ("train", "val", "test")},
                        "total": len(g), "median_bean_grey_level": float(np.median(lum_v)), "grey_p10": np.quantile(lum_v, .1), "grey_p90": np.quantile(lum_v, .9)})
    save(pd.DataFrame(rows), "black_counts.csv")
    save(pd.DataFrame(lab), "black_labels.csv")
    # where do models from j4ckdev (and, for comparison, Gope) send the black beans of each target, by original label
    pr = []
    for (bb, seed, src), (cls, d) in fa.load().items():
        if src not in ("j4ckdev_colombia", "gope", "gcb_sca"):
            continue
        for tgt in ("gcb_sca", "gope", "j4ckdev_colombia"):
            if tgt == src:
                continue
            h = d[d.dataset == tgt]
            sh = [c for c in cls if (h.y == c).any()]
            L = h[[c for c in h.columns if c.startswith("logit_")]].to_numpy()[:, [cls.index(c) for c in sh]]
            o = h.crop_id.map(meta[tgt].set_index("crop_id").orig_label)
            p = np.array(sh)[L.argmax(1)]
            for lb in o[h.y == fa.FINE.index("black")].unique():
                k = (o == lb).to_numpy() & (h.y == fa.FINE.index("black")).to_numpy()
                pr.append({"source": src, "target": tgt, "model": bb, "seed": seed, "original_label": lb, "n": int(k.sum()),
                           **{f"pred_{fa.FINE[c]}": float((p[k] == c).mean()) for c in sh}})
    PR = pd.DataFrame(pr)
    PR = PR.groupby(["source", "target", "model", "original_label"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    PR.round(4).to_csv(OUT / "black_predictions.csv", index=False)
    print(PR[(PR.target == "gcb_sca")].round(3).to_string(index=False))
    # training-size test on frozen features: Gope probe cut to j4ckdev's number of black training beans
    S = []
    FN = fa.FINE
    tbl = {ds: meta[ds][["crop_id", "fine", "split", "orig_label"]] for ds in ("gope", "gcb_sca", "j4ckdev_colombia")}
    nb = int(((tbl["j4ckdev_colombia"].fine == "black") & (tbl["j4ckdev_colombia"].split == "train")).sum())
    for bb in ("dinov2_b14", "clip_b16"):
        E = sf.embeddings(bb)
        for src in ("gope", "j4ckdev_colombia"):
            T = tbl[src][tbl[src].split == "train"]
            sizes = [("all", None)] + [("cut", nb), ("cut", 25)]
            for tag, n in sizes:
                for rep in range(1 if n is None else 5):
                    tr = T if n is None else pd.concat([g.sample(min(n, len(g)), random_state=rep) for _, g in T.groupby("fine")])
                    clf = LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000).fit(E.loc[tr.crop_id].to_numpy(), tr.fine)
                    for tgt in ("gcb_sca", "gope", "j4ckdev_colombia"):
                        if tgt == src:
                            continue
                        te = tbl[tgt][tbl[tgt].fine == "black"]
                        shared = [c for c in clf.classes_ if c in set(tbl[tgt].fine)]
                        sc = clf.decision_function(E.loc[te.crop_id].to_numpy())[:, [list(clf.classes_).index(c) for c in shared]]
                        S.append({"features": bb, "source": src, "black_train_beans": int((tr.fine == "black").sum()), "target": tgt, "rep": rep,
                                  "black_recall": float((np.array(shared)[sc.argmax(1)] == "black").mean()), "n_black": len(te)})
    save(pd.DataFrame(S).groupby(["features", "source", "target", "black_train_beans"], as_index=False).mean().drop(columns="rep"), "black_train_size.csv")
    PRIV.mkdir(parents=True, exist_ok=True)
    for ds in ("gope", "gcb_sca", "j4ckdev_colombia"):
        b = meta[ds][meta[ds].fine == "black"]
        pick = b.sample(12, random_state=0).sort_values("orig_label")
        sheet = Image.new("RGB", (4 * 228, 3 * 228), "white")
        for k, p in enumerate(pick.path):
            sheet.paste(Image.open(ROOT / p).convert("RGB").resize((224, 224)), ((k % 4) * 228, (k // 4) * 228))
        sheet.save(PRIV / f"black_grid_{ds}.png")
        print(ds, "grid, row by row:", pick.orig_label.tolist())


# ------------------------------------------------------------------ 5 dataset table
NS = "not stated"
RF = "https://universe.roboflow.com/"
T = [  # id, name, url(s), licence, country, photo style, images, task, role; facts from the data inventory
    ("usk_coffee", "USK-Coffee", "https://coffee.comvislab-usk.org/", "none stated (site: open for everyone, cite)",
     "Indonesia (Aceh)", "single-bean crops, digital camera, 256x256", "8,000", "binary", "source and target"),
    ("gope", "Gope (coffeebean v11 + g_p_bean v3)", RF + "hira-lal-gope/coffeebean-dwr6t/dataset/11 ; " + RF + "hira-lal-gope/g_p_bean/dataset/3",
     "CC BY 4.0", NS + " on Roboflow (press: Timor-Leste, unverified)", "single beans on a black background, 640x640",
     "5,044 + 252", "binary, defect type", "source and target"),
    ("ws_green_beans", "WS green_beans", RF + "ws-kfoki/green_beans-9dpn9/dataset/1", "CC BY 4.0 (uploader-asserted)", NS,
     "multi-bean photos, 512x512", "1,389 exported, 406 source photos", "binary", "source and target"),
    ("j4ckdev_colombia", "j4ckdev", "https://github.com/J4ckDev/GreenCoffeeBeansDataset", "CC BY-NC-SA 4.0", "Colombia (to confirm)",
     "group photos, one class per photo", "11", "binary, defect type", "source and target"),
    ("gcb_sca", "GCB (Thai SCA)", RF + "green-coffee-bean-defects/gcb-defect-detection",
     "unknown at the original source (Roboflow copy: CC BY 4.0)", "Thailand", "single-bean photos, 500x500", "966", "defect type", "source and target"),
    ("himawan_sni", "Himawan", RF + "nur-muhammad-himawan/arabica-green-coffee-bean-defect/dataset/4", "CC BY 4.0",
     "Indonesia (inferred from the labels)", "several beans per photo, 6000x4000", "700", "defect type", "source and target"),
    ("amadea", "Amadea grade sets (5)", " ; ".join(RF + f"vania-amadea-bjyua/defects-in-{g}-grade-green-arabica-coffee/dataset/{v}" for g, v in
     (("specialty", 6), ("premium", 2), ("exchange", 2), ("below", 2), ("off", 1))), "CC BY 4.0", NS,
     "many beans per photo, only defects boxed, 4240x2384", "900 (180 per grade)", "batch grade", "RQ4 field check only"),
    ("amadea_types", "Amadea defect types", RF + "vania-amadea-bjyua/defects-in-green-arabica-coffee-2/dataset/2", "CC BY 4.0", NS,
     "photos", "80", "none", "downloaded, not used"),
    ("ws_coffee_grade", "WS coffee_grade", RF + "ws-kfoki/coffee-grade-h3okf/dataset/1", "CC BY 4.0", NS, NS,
     "1,214 exported, 552 source images", "none", "downloaded, not used"),
]


def table():
    rows = []
    for key, name, url, lic, country, style, images, task, role in T:
        f = ROOT / f"data/crops/index_{key}.csv"
        if f.exists():
            I = pd.read_csv(f)
            c = I.orig_label.str.split("|").explode().value_counts()
            beans, total = "; ".join(f"{a} {b:,}" for a, b in c.items()), f"{len(I):,}"
        elif key == "amadea":
            b = pd.read_csv(ROOT / "data/amadea_half/boxes.csv").grade.value_counts()
            beans = "defect boxes: " + "; ".join(f"{g} {b[g]:,}" for g in ("specialty", "premium", "exchange", "below", "off"))
            total = NS + " (good beans not boxed)"
        elif key == "amadea_types":
            beans, total = "blackbeans 48; fungus 26; parchment 9; broken 6", "89 labels"
        else:
            beans, total = "classes insect, good, break; counts " + NS, NS
        rows.append({"dataset": name, "source_url": url, "licence": lic, "country": country, "photo_style": style, "images": images,
                     "beans": total, "beans_per_class": beans, "label_type_visual_or_semantic": NS, "task": task, "role": role})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "dataset_table.csv", index=False)
    L = ["# Dataset table", "", "Facts from docs/datasets.md, docs/licences.md, data/manifest.csv and data/crops/index_*.csv only. \"" + NS + "\" = not in",
         "the inventory. Beans = crops in the study (Gope: a bean can carry several labels, so its classes add up to more",
         "than its beans). The inventory does not record a visual or semantic label type for any dataset.", "",
         "| " + " | ".join(c.replace("_", " ") for c in D.columns) + " |", "|" + "---|" * len(D.columns)]
    L += ["| " + " | ".join(str(v) for v in r) + " |" for r in D.to_numpy()]
    (OUT / "dataset_table.md").write_text("\n".join(L) + "\n")
    print(D.drop(columns=["source_url"]).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for k in sys.argv[1:] or ["overlap", "gope", "gopewide", "gap", "black", "table"]:
        print("\n########", k)
        {"overlap": overlap, "gope": gope, "gopewide": gope_wide, "gap": gap, "black": black, "table": table}[k]()
