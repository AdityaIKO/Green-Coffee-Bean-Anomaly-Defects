"""Numbers for the re-split audit report, from results/final/resplit/audit and saved predictions. CPU only.

Usage: .venv/bin/python src/eval/resplit_audit.py
Writes results/final/resplit/*.csv. Changes no existing file.
  ws        beans filmed in several frames: photo pairs with >= WSMIN beans on one motion (frames_null: 0 by chance)
  v2 check  splits/gope_v2.csv against a second method (leakage_audit correlation on the thumbnails, all pairs)
  scores    in-dataset scores on saved predictions with and without test beans that have a copy in train
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in ("src/eval", "src/prep"):
    sys.path.insert(0, str(ROOT / p))
import error_analysis as ea  # noqa: E402
import fine_analysis as fa  # noqa: E402
import leakage_audit as la  # noqa: E402
from final_checks import gope_meta  # noqa: E402

OUT = ROOT / "results/final/resplit"
WSMIN, CUT = 8, 0.735


def comp(ids, edges):
    par = {i: i for i in ids}

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        par[fd(a)] = fd(b)
    return pd.Series({i: fd(i) for i in ids})


def save(df, name):
    df.to_csv(OUT / name, index=False)
    print(f"\n== {name}\n{df.round(4).to_string(index=False)}", flush=True)


def ws():
    I = pd.read_csv(ROOT / "data/crops/index_ws_green_beans.csv").merge(
        pd.read_csv(ROOT / "splits/ws_green_beans.csv")[["crop_id", "group", "split"]], on="crop_id")
    P = pd.read_csv(OUT / "audit/frames_pairs_ws_green_beans.csv.gz")
    F = pd.read_csv(OUT / "audit/frames_ws_green_beans.csv")
    rows, sib = [], {}
    for k in (6, WSMIN, 15):
        p, f = P[P.inliers >= k], F[F.inliers >= k]
        ph = comp(sorted(I.source_image.unique()), f[["photo_a", "photo_b"]].itertuples(index=False))
        I["scene"] = I.source_image.map(ph)
        I["bean"] = I.crop_id.map(comp(I.crop_id, p[["a", "b"]].itertuples(index=False)))
        tr = set(I.bean[I.split == "train"])
        te = I[I.split == "test"]
        sib[k] = set(te.crop_id[te.bean.isin(tr)])
        sc = I.groupby("scene").split.agg(set)
        m = I.groupby("bean").binary.agg(["size", "nunique"])
        sp = I.groupby("source_image").split.first()
        rows += [(k, a, b) for a, b in [
            ("photo pairs that show the same beans", len(f)), ("photos", len(ph)), ("photos that share beans with another photo", int(ph.duplicated(keep=False).sum())),
            ("separate scenes (linked photos count once)", ph.nunique()), ("photos in the largest scene", int(ph.value_counts().max())),
            ("linked photo pairs that our splits put on different sides", int((sp.loc[f.photo_a].to_numpy() != sp.loc[f.photo_b].to_numpy()).sum())),
            ("scenes in more than one of our splits", int((sc.map(len) > 1).sum())),
            ("crops", len(I)), ("distinct beans (copies matched by position)", I.bean.nunique()), ("crops whose bean is in another photo", int(I.bean.duplicated(keep=False).sum())),
            ("test crops", len(te)), ("test crops with the same bean in train", len(sib[k])),
            ("test crops from a scene that is also in train", int(te.scene.isin(set(I.scene[I.split == "train"])).sum())),
            ("test crops, distinct beans", te.bean.nunique()),
            ("beans seen more than once", int((m["size"] > 1).sum())), ("of these, labelled normal in one photo and defect in another", int((m["nunique"] > 1).sum()))]]
    save(pd.DataFrame(rows, columns=["min_beans_on_one_motion", "fact", "value"]), "ws_copies.csv")
    p = P[P.inliers >= WSMIN]
    by = I.set_index("crop_id").binary
    q = p.assign(ba=by.loc[p.a].to_numpy(), bb=by.loc[p.b].to_numpy())
    c = pd.crosstab(q.ba, q.bb)
    S = pd.read_csv(OUT / "audit/scan_ws_green_beans.csv.gz")
    sc = {frozenset((a, b)): v for a, b, v in S[["a", "b", "scan"]].itertuples(index=False)}
    q["scan"] = [sc.get(frozenset(t), 0.0) for t in zip(q.a, q.b)]
    sp = I.set_index("crop_id").split
    q["sa"], q["sb"] = sp.loc[q.a].to_numpy(), sp.loc[q.b].to_numpy()
    direct = lambda h: len(set(h.a[(h.sa == "test") & (h.sb == "train")]) | set(h.b[(h.sb == "test") & (h.sa == "train")]))  # noqa: E731
    save(pd.DataFrame([(t, len(h), direct(h), float((h.ba == h.bb).mean())) for t in (0, 0.6, 0.8, 0.9) for h in [q[q.scan >= t]]],
                      columns=["min_surface_score", "same_bean_pairs", "test_crops_with_direct_match_in_train", "same_binary_label_share"]), "ws_direct_matches.csv")
    save(pd.DataFrame([("same-bean pairs", len(q)), ("pairs with the same binary label", int((q.ba == q.bb).sum())), ("share", float((q.ba == q.bb).mean())),
                       ("share expected if labels were independent", float((q.ba == 1).mean() * (q.bb == 1).mean() + (q.ba == 0).mean() * (q.bb == 0).mean()))],
                      columns=["fact", "value"]), "ws_label_agreement.csv")
    print(c)
    return sib[WSMIN], I[["crop_id", "bean", "scene", "split", "source_image"]]


def scores(gope_sib, ws_sib, ws_tab):
    rows = []
    for (bb, seed, src), d in ea.load_binary().items():
        if src not in ("gope", "ws_green_beans"):
            continue
        h = d[d.dataset == src]
        y, p = (h.y == 1).to_numpy(), (h.score > 0).to_numpy()
        s = h.crop_id.isin(gope_sib if src == "gope" else ws_sib).to_numpy()
        ba = lambda m: (p[y & m].mean() + (~p[~y & m]).mean()) / 2  # noqa: E731
        # Gope normals never have a copy in train, so the copied share is scored for WS only
        rows.append({"task": "binary", "dataset": src, "model": bb, "score_all": ba(np.ones(len(y), bool)), "score_no_copy": ba(~s),
                     "score_copy": ba(s) if (~y & s).any() else np.nan, "n_test": len(y), "n_no_copy": int((~s).sum()),
                     "n_no_copy_defect": int((y & ~s).sum()), "n_no_copy_normal": int((~y & ~s).sum())})
    for (bb, seed, src), (cls, d) in fa.load().items():
        if src != "gope":
            continue
        h = d[d.dataset == src]
        y, s = h.y.to_numpy(), h.crop_id.isin(gope_sib).to_numpy()
        p = np.array(cls)[h[[c for c in h.columns if c.startswith("logit_")]].to_numpy().argmax(1)]
        sh = [c for c in cls if (y == c).any()]
        cc = lambda m: (fa.bal_acc(y[m], p[m], sh) - 1 / len(sh)) / (1 - 1 / len(sh))  # noqa: E731
        rows.append({"task": "defect type (chance-corrected)", "dataset": src, "model": bb, "score_all": cc(np.ones(len(y), bool)),
                     "score_no_copy": cc(~s), "n_test": len(y), "n_no_copy": int((~s).sum())})
    R = pd.DataFrame(rows)
    save(R.groupby(["task", "dataset", "model"], as_index=False).mean().drop(columns=["seed"], errors="ignore"), "in_dataset_without_copies.csv")


def gope_check():
    v = pd.read_csv(ROOT / "splits/gope_v2.csv")
    t = np.load(ROOT / "data/crops/_thumbs.npz")
    pos = {c: k for k, c in enumerate(t["ids"].tolist())}
    X = t["thumbs"][[pos[c] for c in v.crop_id]].astype(np.float32)
    zh, z = la.standardise(X - ndimage.gaussian_filter(X, sigma=(0, 2, 2))), la.standardise(X)
    n, best = len(v), np.full((len(v), len(v)), -1, np.float32)
    shp = best.copy()
    for T, S in zip(la.dihedral(zh), la.dihedral(z)):
        best = np.maximum(best, zh.reshape(n, -1) @ T.reshape(n, -1).T / 4096)
        shp = np.maximum(shp, z.reshape(n, -1) @ S.reshape(n, -1).T / 4096)
    i, j = np.where(np.triu((best >= 0.85) & (shp >= 0.90), 1))
    s = v.split.to_numpy()
    D = pd.read_csv(OUT / "audit/scan_gope.csv.gz")
    sp = v.set_index("crop_id").split
    D = D[D.a.isin(sp.index) & D.b.isin(sp.index)]
    x = sp.loc[D.a].to_numpy() != sp.loc[D.b].to_numpy()
    both = D[(D.scan >= CUT)]
    g = v.set_index("crop_id")
    facts = [("rows", n), ("repeated crop ids", int(v.crop_id.duplicated().sum())), ("beans in more than one split", int((v.groupby("group").split.nunique() > 1).sum())),
             ("pairs of v2 crops with rotation score >= cut, all", len(both)), ("same, in different splits", int((x & (D.scan >= CUT)).sum())),
             ("highest rotation score across splits", float(D.scan[x].max())),
             ("second method (thumbnail correlation, 8 turns): pairs found", len(i)), ("same, in different splits", int((s[i] != s[j]).sum()))]
    old = pd.read_csv(ROOT / "splits/gope.csv").set_index("crop_id")
    for lab in ("train", "test"):
        a, b = set(g.index[(g.binary == 0) & (g.split == lab)]), set(old.index[(old.binary == 0) & (old.split == lab)])
        facts.append((f"normal {lab} crops identical to the old split", int(a == b)))
    save(pd.DataFrame(facts, columns=["check", "value"]), "gope_v2_check.csv")
    for a, b in zip(i, j):
        if s[a] != s[b]:
            print("cross-split by second method:", v.crop_id[a], v.crop_id[b], round(float(best[a, b]), 3))


def main():
    gope_check()
    I = gope_meta()
    D = pd.read_csv(OUT / "audit/scan_gope.csv.gz")
    I["bean2"] = I.crop_id.map(comp(I.crop_id, D.loc[D.scan >= CUT, ["a", "b"]].itertuples(index=False)))
    d = I[I.binary == 1]
    tr = set(I.bean2[I.split == "train"])
    te = d[d.split == "test"]
    print("gope test", len(te), "copied", te.bean2.isin(tr).sum(), "distinct beans", te.bean2.nunique(),
          "distinct beans copied", te.bean2[te.bean2.isin(tr)].nunique())
    wsib, tab = ws()
    scores(set(te.crop_id[te.bean2.isin(tr)]), wsib, tab)


if __name__ == "__main__":
    main()
