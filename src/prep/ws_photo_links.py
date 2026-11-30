"""Second linker for the WS photos: whole-photo SIFT matches with one affine motion, every photo pair, both mirror states.
It uses no box and no bean crop, so it is independent of src/prep/rotation_audit.py. CPU only.

Usage: .venv/bin/python src/prep/ws_photo_links.py
Writes results/final/resplit/audit/ws_sift_links.csv.gz (pairs with >= 5 keypoints on one motion).
"""
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/prep"))
OUT = ROOT / "results/final/resplit/audit"
K = []


def feats(path):
    g = cv2.imread(path, 0)
    out = []
    for im in (g, g[:, ::-1].copy()):
        m = cv2.erode((cv2.GaussianBlur(im, (0, 0), 2) > 12).astype(np.uint8), np.ones((9, 9), np.uint8))  # black rotation corners
        kp, d = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.02).detectAndCompute(im, m * 255)
        d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
        out.append((np.float32([k.pt for k in kp]), d))
    return out


def init(paths):
    global K
    cv2.setNumThreads(1)
    K = [feats(p) for p in paths]


def row(i):
    cv2.setRNGSeed(0)
    res = []
    P, D = K[i][0]
    for j in range(i + 1, len(K)):
        best = (0, 0, 0)
        for f in (0, 1):
            Q, E = K[j][f]
            s = D @ E.T
            nn = np.argpartition(-s, 1, axis=1)[:, :2]
            v = np.take_along_axis(s, nn, 1)
            o = v.argmax(1)
            k, a, b = nn[np.arange(len(s)), o], v.max(1), v.min(1)
            ok = (np.sqrt(np.maximum(2 - 2 * a, 0)) < 0.80 * np.sqrt(np.maximum(2 - 2 * b, 1e-9))) & (s.argmax(0)[k] == np.arange(len(s)))
            n = int(ok.sum())
            if n >= 5:
                A, inl = cv2.estimateAffinePartial2D(P[ok], Q[k[ok]], ransacReprojThreshold=6, maxIters=2000)
                if A is not None:
                    c, z = int(inl.sum()), float(np.hypot(A[0, 0], A[0, 1]))
                    if 0.4 < z < 2.5 and c > best[0]:
                        best = (c, f, n)
        if best[0] >= 5:
            res.append((i, j, *best))
    return res


def main():
    import make_crops as mc
    jobs = sorted((src, str(p)) for _, _, p, _, src, _ in mc.build("ws_green_beans")[1])
    t = time.time()
    with ProcessPoolExecutor(5, initializer=init, initargs=([p for _, p in jobs],)) as ex:
        R = [x for r in ex.map(row, range(len(jobs)), chunksize=4) for x in r]
    n = [s for s, _ in jobs]
    D = pd.DataFrame([(n[i], n[j], c, f, m) for i, j, c, f, m in R], columns=["photo_a", "photo_b", "inliers", "mirror", "matches"])
    D.to_csv(OUT / "ws_sift_links.csv.gz", index=False)
    print(len(n), "photos", f"{time.time() - t:.0f} s\n", D.inliers.describe(percentiles=[.5, .9, .99]))


if __name__ == "__main__":
    main()
