"""Third linker for the WS photos: weak bean matches (surface score >= 0.48) that agree on angle (within 15 degrees) and
mirror state and fit one scaled rotation of the boxes. Finds the same layout under other light, where surface scores
and keypoints are weak. Null: the same fit after shuffling the boxes of one photo. CPU only.

Usage: .venv/bin/python src/prep/ws_layout_links.py
Writes results/final/resplit/audit/ws_layout_links.csv.gz and ws_layout_null.csv.
"""
import sys
import pathlib
import time

import cv2
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/prep"))
import rotation_audit as ra  # noqa: E402

LOW, TOL = 0.48, 10.0


def fit(P, Q):
    if len(P) < 3:
        return 0
    A, inl = cv2.estimateAffine2D(P, Q, ransacReprojThreshold=TOL, maxIters=500) if len(P) >= 4 else (None, None)
    if A is None:
        return 0
    s = np.linalg.svd(A[:, :2], compute_uv=False)
    return int(inl.sum()) if s[0] < 3 and s[1] > 0.33 and s[0] / s[1] < 1.6 else 0


def main():
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(0)
    I = ra.index()
    ids, img, mk = ra.load_canon()
    k = np.nonzero((I.dataset == "ws_green_beans").to_numpy())[0]
    Z = ra.spectra(img[k], mk[k])
    t = time.time()
    R, _ = ra.scan_pairs(Z, Z, True, keep=LOW)
    print("weak pairs", len(R), f"{time.time() - t:.0f} s", flush=True)
    W = I.iloc[k].reset_index(drop=True)
    B = ra.boxes("ws_green_beans").loc[W.crop_id, ["cx", "cy"]].to_numpy(np.float32)
    pid, names = pd.factorize(W.source_image, sort=True)
    a, b = R[:, 0].astype(int), R[:, 1].astype(int)
    pa, pb = pid[a], pid[b]
    ok = pa != pb
    a, b, pa, pb, sc, an, fl = a[ok], b[ok], pa[ok], pb[ok], R[ok, 2], R[ok, 3] * 360 / ra.NT, R[ok, 4]
    key = np.minimum(pa, pb) * 1000 + np.maximum(pa, pb)
    o = np.lexsort((-sc, key))
    cuts = np.nonzero(np.diff(key[o]))[0] + 1
    out, null = [], []
    for g in np.split(o, cuts):
        best, nb = 0, 0
        for f in (0, 1):
            h = g[fl[g] == f]
            if len(h) < 4:
                continue
            # bean angle flips sign with the order of the pair; order every pair by photo number
            for c in range(0, 360, 15):
                d = np.abs((an[h] - c + 180) % 360 - 180)
                q = h[d <= 15]
                if len(q) < 4:
                    continue
                q = q[np.sort(np.unique(a[q], return_index=True)[1])]
                q = q[np.sort(np.unique(b[q], return_index=True)[1])]
                if len(q) < 4:
                    continue
                P, Q = B[a[q]], B[b[q]]
                best = max(best, fit(P, Q))
                nb = max(nb, fit(P, Q[rng.permutation(len(Q))]))
        if best:
            out.append((names[min(pa[g[0]], pb[g[0]])], names[max(pa[g[0]], pb[g[0]])], best))
        null.append(nb)
    D = pd.DataFrame(out, columns=["photo_a", "photo_b", "inliers"])
    D.to_csv(ra.OUT / "ws_layout_links.csv.gz", index=False)
    null = np.array(null)
    N = pd.DataFrame([{"min_inliers": x, "photo_pairs": int((D.inliers >= x).sum()), "null_photo_pairs": int((null >= x).sum())} for x in (4, 5, 6, 7, 8, 10)])
    N.to_csv(ra.OUT / "ws_layout_null.csv", index=False)
    print(N.to_string(index=False))


if __name__ == "__main__":
    main()
