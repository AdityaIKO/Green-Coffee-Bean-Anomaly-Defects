"""WS split v2: grouped by scene. The old split (splits/ws_green_beans.csv) is not touched. All crops are kept.

A scene is every photo joined by: >= 6 beans on one motion (rotation_audit frames), >= 7 keypoints on one motion
(ws_photo_links), >= 5 beans in one layout (ws_layout_links), or a group of the first audit. The keypoint cut is loose on purpose: joining two different scenes
costs a little balance, leaving two parts of one scene apart leaks.
The largest scene goes to train. The other scenes are placed by a seeded search for train / val / test near 5:1:1 in
both classes; each of val and test must get at least MINSC scenes.

Usage: .venv/bin/python src/prep/make_ws_v2.py
Writes splits/ws_green_beans_v2.csv and results/final/resplit/ws_v2_*.csv.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from resplit_audit import comp  # noqa: E402

OUT = ROOT / "results/final/resplit"
BEANS, KEYS, LAYOUT, MINSC, SEED, TRIES = 6, 7, 5, 8, 0, 300000


def main():
    I = pd.read_csv(ROOT / "data/crops/index_ws_green_beans.csv").merge(
        pd.read_csv(ROOT / "splits/ws_green_beans.csv")[["crop_id", "group", "split"]].rename(columns={"split": "old"}), on="crop_id")
    F = pd.read_csv(OUT / "audit/frames_ws_green_beans.csv")
    K = pd.read_csv(OUT / "audit/ws_sift_links.csv.gz")
    L = pd.read_csv(OUT / "audit/ws_layout_links.csv.gz")
    ph = sorted(I.source_image.unique())
    A = I.groupby("group").source_image.unique()
    pick = lambda d: list(d[["photo_a", "photo_b"]].itertuples(index=False))  # noqa: E731
    audit = [(g[0], x) for g in A for x in g[1:]]
    rows = []
    for k in (6, 7, 8, 10, 15, 20, 30, 9999):
        c = comp(ph, pick(F[F.inliers >= BEANS]) + pick(K[K.inliers >= k]) + pick(L[L.inliers >= LAYOUT]) + audit)
        n = I.groupby(I.source_image.map(c)).size()
        rows.append({"min_keypoints": k if k < 9999 else "not used", "keypoint_links": int((K.inliers >= k).sum()), "scenes": len(n),
                     "largest_scene_crops": int(n.max()), "largest_scene_share": n.max() / len(I)})
    pd.DataFrame(rows).round(3).to_csv(OUT / "ws_v2_scene_cuts.csv", index=False)
    c = comp(ph, pick(F[F.inliers >= BEANS]) + pick(K[K.inliers >= KEYS]) + pick(L[L.inliers >= LAYOUT]) + audit)
    names = {s: f"ws_scene{i:03d}" for i, s in enumerate(sorted(c.unique()))}
    I["scene"] = I.source_image.map(c).map(names)
    G = I.groupby("scene").agg(crops=("crop_id", "size"), photos=("source_image", "nunique"), defects=("binary", "sum"))
    G["normals"] = G.crops - G.defects
    G = G.sort_values("crops", ascending=False)
    big, rest = G.index[0], G.index[1:]
    N, D = G.normals.loc[rest].to_numpy(), G.defects.loc[rest].to_numpy()
    tN, tD = G.normals.sum() / 7, G.defects.sum() / 7
    rng = np.random.default_rng(SEED)
    best = (1e9, None)
    for _ in range(TRIES // 1000):
        p = rng.uniform(0.1, 0.45)
        a = rng.choice(3, size=(1000, len(rest)), p=[1 - 2 * p, p, p])
        cost = np.zeros(1000)
        for s in (1, 2):
            m = a == s
            cost += np.abs(m @ N - tN) / tN + np.abs(m @ D - tD) / tD + 10 * (m.sum(1) < MINSC)
        i = cost.argmin()
        if cost[i] < best[0]:
            best = (cost[i], a[i].copy())
    sp = {big: "train", **dict(zip(rest, np.array(["train", "val", "test"])[best[1]]))}
    I["split"] = I.scene.map(sp)
    v = I[["crop_id", "scene", "fine", "binary", "split"]].rename(columns={"scene": "group"})
    v.to_csv(ROOT / "splits/ws_green_beans_v2.csv", index=False)
    G["split"] = G.index.map(sp)
    G.reset_index().to_csv(OUT / "ws_v2_scenes.csv", index=False)
    C = []
    for s in ("train", "val", "test"):
        h = I[I.split == s]
        o = I[I.old == s]
        C.append({"split": s, "old_crops": len(o), "old_normal": int((o.binary == 0).sum()), "old_defect": int(o.binary.sum()),
                  "v2_crops": len(h), "v2_normal": int((h.binary == 0).sum()), "v2_defect": int(h.binary.sum()), "v2_scenes": h.scene.nunique(),
                  "v2_photos": h.source_image.nunique(), "largest_scene_share_of_normals": (h[h.binary == 0].scene.value_counts().max() / max(1, (h.binary == 0).sum())),
                  "largest_scene_share_of_defects": h[h.binary == 1].scene.value_counts().max() / max(1, h.binary.sum())})
    pd.DataFrame(C).round(3).to_csv(OUT / "ws_v2_counts.csv", index=False)
    # checks, all on the final split
    P = I.groupby("source_image").split.first()
    x = lambda d: int((P.loc[d.photo_a].to_numpy() != P.loc[d.photo_b].to_numpy()).sum())  # noqa: E731
    Z = pd.read_csv(OUT / "audit/frames_pairs_ws_green_beans.csv.gz")
    S = pd.read_csv(OUT / "audit/scan_ws_green_beans.csv.gz")
    cs = I.set_index("crop_id").split
    xs = cs.loc[S.a].to_numpy() != cs.loc[S.b].to_numpy()
    old = I.set_index("crop_id").old
    xo = old.loc[S.a].to_numpy() != old.loc[S.b].to_numpy()
    T = [("scenes in more than one split", int((I.groupby("scene").split.nunique() > 1).sum())), ("photos in more than one split", int((I.groupby("source_image").split.nunique() > 1).sum())),
         *[(f"bean links across splits, >= {k} beans", x(F[F.inliers >= k])) for k in (4, 5, 6, 8)],
         *[(f"keypoint links across splits, >= {k}", x(K[K.inliers >= k])) for k in (5, 6, 7, 8)],
         *[(f"layout links across splits, >= {k} beans", x(L[L.inliers >= k])) for k in (4, 5, 6)],
         ("keypoint links in all, exactly 5 / 6 / 7", "/".join(str(int((K.inliers == k).sum())) for k in (5, 6, 7))),
         *[(f"bean pairs across splits with surface score >= {t}: old / v2", f"{int((xo & (S.scan >= t)).sum())} / {int((xs & (S.scan >= t)).sum())}") for t in (0.7, 0.8, 0.85, 0.9)],
         ("v2 test crops that were in old train or val", int(((I.split == "test") & (I.old != "test")).sum()))]
    pd.DataFrame(T, columns=["check", "value"]).to_csv(OUT / "ws_v2_checks.csv", index=False)
    print("cost", best[0])
    for f in ("scene_cuts", "counts", "checks"):
        print(pd.read_csv(OUT / f"ws_v2_{f}.csv").to_string(index=False))
    print(G.to_string())


if __name__ == "__main__":
    main()
