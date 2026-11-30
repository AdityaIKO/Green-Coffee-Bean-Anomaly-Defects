"""Gope split v2: one crop per bean, no bean in two splits. The old split (splits/gope.csv) is not touched.

Beans are the clusters of crops with a rotation-audit score >= CUT (src/prep/rotation_audit.py). The cut is in an empty
gap: every pair from 0.74 up is the same bean and every pair from 0.73 down is not (all pairs from 0.70 to 0.76 viewed).
Defects: one crop per bean (plain file name first, then the smallest crop id); its label counts. A bean whose copies
were all in one split stays there. The others are placed once (seed 0) so that each class is near 5:1:1.
Normals: kept in their current split, except val crops whose bean is also in train (dropped; train and test unchanged). A defect that is also listed as a normal goes to the normal's split.

Usage: .venv/bin/python src/prep/make_gope_v2.py
Writes splits/gope_v2.csv, results/final/resplit/{gope_v2_dropped.csv, gope_v2_counts.csv, gope_v2_facts.csv} and
data/crops/gope_v2_index.csv (this name is not matched by the index_*.csv loaders).
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from final_checks import gope_meta  # noqa: E402

CUT, SEED = 0.735, 0
OUT = ROOT / "results/final/resplit"
RATIO = {"train": 5 / 7, "val": 1 / 7, "test": 1 / 7}


def main():
    I = gope_meta()
    pos = {c: k for k, c in enumerate(I.crop_id)}
    par = list(range(len(I)))

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    D = pd.read_csv(OUT / "audit/scan_gope.csv.gz")
    for a, b in D.loc[D.scan >= CUT, ["a", "b"]].itertuples(index=False):
        par[fd(pos[a])] = fd(pos[b])
    I["bean"] = [f"gope_b{fd(k)}" for k in range(len(I))]
    n, d = I[I.binary == 0].copy(), I[I.binary == 1].copy()
    n0 = n.copy()
    trn = set(n.bean[n.split == "train"])
    nx = n[(n.split == "val") & n.bean.isin(trn)]      # val copies of train normals
    n = n.drop(nx.index)
    nsplit = n.groupby("bean").split.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "MIXED")
    assert (nsplit != "MIXED").all()
    d["plain"] = d["copy"] != "plain name"
    kept = d.sort_values(["plain", "crop_id"]).drop_duplicates("bean").copy()
    old = d.groupby("bean").split.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
    kept["new"] = kept.bean.map(nsplit).fillna(kept.bean.map(old))
    fixed = kept.new != ""
    rng = np.random.default_rng(SEED)
    for c, g in kept.groupby("fine"):
        have = g.new.value_counts()
        need = {s: max(0.0, RATIO[s] * len(g) - have.get(s, 0)) for s in RATIO}
        todo = np.sort(g.index[g.new == ""].to_numpy())
        todo = todo[rng.permutation(len(todo))]
        tot = sum(need.values())
        k = {s: int(round(len(todo) * need[s] / tot)) for s in ("val", "test")} if tot else {"val": 0, "test": 0}
        kept.loc[todo[:k["test"]], "new"] = "test"
        kept.loc[todo[k["test"]:k["test"] + k["val"]], "new"] = "val"
        kept.loc[todo[k["test"] + k["val"]:], "new"] = "train"
    n["new"] = n.split
    V = pd.concat([kept, n]).sort_index()
    assert set(V.new) == {"train", "val", "test"} and (V.groupby("bean").new.nunique() == 1).all()
    v2 = V[["crop_id", "bean", "fine", "binary", "new"]].rename(columns={"bean": "group", "new": "split"})
    v2.to_csv(ROOT / "splits/gope_v2.csv", index=False)
    pd.read_csv(ROOT / "data/crops/index_gope.csv").set_index("crop_id").loc[v2.crop_id].reset_index().to_csv(ROOT / "data/crops/gope_v2_index.csv", index=False)
    k = dict(zip(kept.bean, kept.crop_id))
    x = d[~d.crop_id.isin(kept.crop_id)]
    pd.DataFrame({"dropped_crop": x.crop_id, "kept_crop": x.bean.map(k), "bean": x.bean, "old_split": x.split,
                  "dropped_label": x.fine}).to_csv(OUT / "gope_v2_dropped.csv", index=False)
    nx[["crop_id", "bean", "split", "fine"]].to_csv(OUT / "gope_v2_dropped_normals.csv", index=False)
    C = pd.concat([pd.crosstab(f.fine, f.split).assign(version=v) for v, f in (("old", I), ("v2", v2))]).reset_index()
    C = C[["version", "fine", "train", "val", "test"]]
    C["total"] = C[["train", "val", "test"]].sum(axis=1)
    C.to_csv(OUT / "gope_v2_counts.csv", index=False)
    te, tr = d[d.split == "test"], set(I.bean[I.split == "train"])
    same = v2.merge(I[["crop_id", "split"]], on="crop_id", suffixes=("", "_old"))
    F = [("cut", CUT), ("crops before", len(I)), ("crops in v2", len(v2)), ("defect crops before", len(d)), ("defect beans", len(kept)),
         ("defect crops dropped", len(x)), ("largest defect cluster", int(d.bean.value_counts().max())),
         ("old test defects", len(te)), ("old test defects with a copy in old train", int(te.bean.isin(tr).sum())),
         ("old test normals with a copy in old train", int(n[n.split == "test"].bean.isin(tr & set(n.bean)).sum())),
         ("old test defects in distinct beans", te.bean.nunique()),
         ("defect beans that stayed in their old split", int(fixed.sum())), ("defect beans placed anew", int((~fixed).sum())),
         ("defect beans with more than one fine label", int((d.groupby("bean").fine.nunique() > 1).sum())),
         ("normal crops before", len(n0)), ("normal val crops dropped (bean also in train)", len(nx)), ("normal crops in v2", len(n)), ("normal beans", n.bean.nunique()),
         ("normal beans listed twice inside one split", int(n.bean.duplicated().sum())), ("normal crops whose bean is also a defect crop", int(n.bean.isin(d.bean).sum())),
         ("v2 test crops that were in old train or val", int(((same.split == "test") & (same.split_old != "test")).sum()))]
    pd.DataFrame(F, columns=["fact", "value"]).to_csv(OUT / "gope_v2_facts.csv", index=False)
    print(pd.DataFrame(F).to_string(index=False), "\n", C.to_string(index=False))


if __name__ == "__main__":
    main()
