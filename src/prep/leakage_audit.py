"""Two-stage near-duplicate audit over all crops.

Stage 1 (candidates): pHash Hamming distance <= --cand (default 8), within and across datasets.
Stage 2 (verification): Pearson correlation of 64x64 greyscale thumbnails (shape) and of their
high-pass version (texture), each the best of the 8 rotations/flips. A pair is a duplicate when
shape >= --corr (0.90) and texture >= --texture (0.85). Calibrated on known-false pairs (j4ckdev
cross-class, cross-dataset: texture <= 0.75) and known-true pairs (identical Gope images: >= 0.8),
plus visual checks. Exact = pHash and dHash both 0 and texture >= 0.99.
Two source photos are "repeated" when they share at least one verified duplicate crop.
Needs data/crops/_thumbs.npz (src/prep/build_thumbs.py).

Usage: python src/prep/leakage_audit.py [--cand 8 --corr 0.90 --texture 0.85]
Writes results/leakage/{candidates.csv, pairs.csv, summary.csv, clusters.csv, thresholds.csv, params.txt}.
"""
import argparse
import csv
import pathlib
from collections import defaultdict

import numpy as np
from scipy import ndimage

ROOT = pathlib.Path(__file__).resolve().parents[2]
CROPS = ROOT / "data" / "crops"
OUT = ROOT / "results" / "leakage"


def load_rows():
    rows = []
    for f in sorted(CROPS.glob("index_*.csv")):
        if not f.name.startswith("._"):
            with f.open() as fh:
                rows += list(csv.DictReader(fh))
    return rows


def h2u(hexes):
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def candidates(ph, I, J, cand, same, chunk=512):
    out = []
    for s in range(0, len(I), chunk):
        d = np.bitwise_count(ph[I[s:s + chunk], None] ^ ph[None, J])
        ii, jj = np.nonzero(d <= cand)
        if same:
            keep = J[jj] > I[ii + s]
            ii, jj = ii[keep], jj[keep]
        out += list(zip(I[ii + s].tolist(), J[jj].tolist(), d[ii, jj].tolist()))
    return out


def dihedral(x):
    """x: (k, 64, 64) -> list of 8 transformed copies."""
    r = [x, np.rot90(x, 1, (1, 2)), np.rot90(x, 2, (1, 2)), np.rot90(x, 3, (1, 2))]
    return r + [t[:, :, ::-1] for t in r]


def standardise(x):
    return (x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-6)


def verify(z, pairs, chunk=4096):
    corr = np.empty(len(pairs), dtype=np.float32)
    if not pairs:
        return corr
    a_idx = np.array([p[0] for p in pairs])
    b_idx = np.array([p[1] for p in pairs])
    for s in range(0, len(pairs), chunk):
        A = z[a_idx[s:s + chunk]]
        B = z[b_idx[s:s + chunk]]
        best = np.full(len(A), -1.0, dtype=np.float32)
        for T in dihedral(B):
            best = np.maximum(best, (A * T).mean(axis=(1, 2)))
        corr[s:s + chunk] = best
    return corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", type=int, default=8)
    ap.add_argument("--corr", type=float, default=0.90)
    ap.add_argument("--texture", type=float, default=0.85)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    pos = {r["crop_id"]: k for k, r in enumerate(rows)}
    t = np.load(CROPS / "_thumbs.npz")
    order = np.array([pos[c] for c in t["ids"]])
    thumbs = np.empty((len(rows), 64, 64), dtype=np.float32)
    thumbs[order] = t["thumbs"].astype(np.float32)
    z = standardise(thumbs)
    # texture channel: high-pass (image minus Gaussian blur), removes overall bean shape
    zh = standardise(thumbs - ndimage.gaussian_filter(thumbs, sigma=(0, 2, 2)))

    ph, dh = h2u([r["phash"] for r in rows]), h2u([r["dhash"] for r in rows])
    ds = np.array([r["dataset"] for r in rows])
    names = sorted(set(ds))
    idx = {n: np.nonzero(ds == n)[0] for n in names}

    cand = []
    for a_i, a in enumerate(names):
        for b in names[a_i:]:
            cand += candidates(ph, idx[a], idx[b], args.cand, same=(a == b))
    corr = verify(z, cand)
    hp = verify(zh, cand)
    ddist = [int(np.bitwise_count(dh[i] ^ dh[j])) for i, j, _ in cand]

    with (OUT / "candidates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_a", "crop_b", "dataset_a", "dataset_b", "phash_dist", "dhash_dist", "corr", "texture_corr"])
        for (i, j, dp), dd, c, h in zip(cand, ddist, corr, hp):
            w.writerow([rows[i]["crop_id"], rows[j]["crop_id"], rows[i]["dataset"], rows[j]["dataset"], dp, dd,
                        f"{c:.4f}", f"{h:.4f}"])

    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    dups = [(i, j, dp, dd, h) for (i, j, dp), dd, c, h in zip(cand, ddist, corr, hp)
            if c >= args.corr and h >= args.texture]
    photo_links = set()
    with (OUT / "pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_a", "crop_b", "dataset_a", "dataset_b", "split_a", "split_b", "source_a", "source_b",
                    "fine_a", "fine_b", "phash_dist", "dhash_dist", "corr", "exact", "kind"])
        for i, j, dp, dd, c in dups:
            ra, rb = rows[i], rows[j]
            exact = dp == 0 and dd == 0 and c >= 0.99
            if ra["dataset"] != rb["dataset"]:
                kind = "cross-dataset"
            elif ra["source_image"] == rb["source_image"]:
                kind = "same-source-photo"
            else:
                kind = "within-dataset"
                union(i, j)
                photo_links.add((ra["dataset"], *sorted([ra["source_image"], rb["source_image"]])))
            w.writerow([ra["crop_id"], rb["crop_id"], ra["dataset"], rb["dataset"], ra["published_split"],
                        rb["published_split"], ra["source_image"], rb["source_image"], ra["fine"], rb["fine"],
                        dp, dd, f"{c:.4f}", int(exact), kind])

    # crops from one source photo share a group; photos linked by a duplicate bean merge their groups
    first = {}
    for k, r in enumerate(rows):
        key = (r["dataset"], r["source_image"])
        if key in first:
            union(k, first[key])
        else:
            first[key] = k
    for d_, a, b in photo_links:
        union(first[(d_, a)], first[(d_, b)])
    with (OUT / "clusters.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "dataset", "group"])
        for k, r in enumerate(rows):
            w.writerow([r["crop_id"], r["dataset"], f"{r['dataset']}_g{find(k)}"])

    def norm(s):
        return {"valid": "val"}.get(s, s)

    summ = []
    for n in names:
        within = [(i, j, dp, dd, c) for i, j, dp, dd, c in dups
                  if rows[i]["dataset"] == n == rows[j]["dataset"] and rows[i]["source_image"] != rows[j]["source_image"]]
        exact = sum(1 for i, j, dp, dd, c in within if dp == 0 and dd == 0 and c >= 0.99)
        sp = lambda k: norm(rows[k]["published_split"])
        clean = lambda s: s and "|" not in s
        xs = [(i, j) for i, j, *_ in within if clean(sp(i)) and clean(sp(j)) and sp(i) != sp(j)]
        tt = [(i, j) for i, j in xs if {sp(i), sp(j)} == {"train", "test"}]
        test_twin = {k for p in tt for k in p if sp(k) == "test"}
        n_test = sum(1 for k in idx[n] if sp(k) == "test")
        links = [l for l in photo_links if l[0] == n]
        photo_split = {}
        for k in idx[n]:
            photo_split[rows[k]["source_image"]] = sp(k)
        summ.append({
            "dataset": n, "crops": len(idx[n]),
            "dup_pairs": len(within), "exact_dup_pairs": exact,
            "crops_in_dup_pairs": len({k for p in within for k in p[:2]}),
            "dup_pairs_across_published_splits": len(xs), "train_test_dup_pairs": len(tt),
            "test_crops_with_train_twin": len(test_twin), "published_test_crops": n_test,
            "pct_test_with_train_twin": round(100 * len(test_twin) / n_test, 2) if n_test else "",
            "dup_pairs_with_label_conflict": sum(1 for i, j, *_ in within if rows[i]["fine"] != rows[j]["fine"]),
            "source_photos_linked": len(links),
            "linked_photos_across_splits": sum(1 for _, a, b in links
                                               if clean(photo_split[a]) and clean(photo_split[b]) and photo_split[a] != photo_split[b]),
            "cross_dataset_dup_pairs": sum(1 for i, j, *_ in dups if (rows[i]["dataset"] == n) != (rows[j]["dataset"] == n)),
        })
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    thr = []
    for n in names:
        m = np.array([rows[i]["dataset"] == n == rows[j]["dataset"] and rows[i]["source_image"] != rows[j]["source_image"]
                      for i, j, _ in cand], dtype=bool)
        c, h = corr[m], hp[m]
        thr.append({"dataset": n, "candidates_phash_le_%d" % args.cand: int(m.sum()),
                    **{f"texture_ge_{x}": int(((c >= args.corr) & (h >= x)).sum()) for x in (0.80, 0.85, 0.90, 0.95)}})
    with (OUT / "thresholds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(thr[0]))
        w.writeheader()
        w.writerows(thr)
    (OUT / "params.txt").write_text(f"candidate_phash_max={args.cand}\nshape_corr_min={args.corr}\n"
                                    f"texture_corr_min={args.texture}\n"
                                    "verify=pearson on 64x64 grey and on its high-pass (sigma 2), best of 8 rotations/flips\n")
    for s in summ:
        print(s)
    for x in thr:
        print(x)


if __name__ == "__main__":
    main()
