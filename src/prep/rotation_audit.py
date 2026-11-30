"""Rotation-aware duplicate audit of every crop. CPU only. No hash, file-name or embedding pre-filter.

Every bean is cut out with bean_mask, moved to its centroid and scaled to a fixed area, so a copy at any angle gets the
same size. The surface (band-pass grey inside the eroded mask) is sampled on a polar grid, where a rotation is a shift.
canon   cut-outs; scan = the search below; frames = box check for the multi-bean photo sets
scan    every pair within a dataset, every 3.75 degrees, with and without a mirror flip (polar correlation by FFT)
frames  WS and Himawan: do the matched beans of two photos fit one affine motion of the annotated boxes? The scan never
        sees box positions, so this is an independent check. Null: the same fit after shuffling the boxes of one photo.

Usage: .venv/bin/python src/prep/rotation_audit.py [canon] [scan] [frames]      (default: all)
Writes data/crops/_canon.npz (cache, not released) and results/final/resplit/audit/*.csv(.gz).
"""
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sfft

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/prep"))
from bean_mask import bean_mask  # noqa: E402

CACHE = ROOT / "data/crops/_canon.npz"
OUT = ROOT / "results/final/resplit/audit"
SETS = ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia", "usk_coffee", "ws_green_beans"]
S, RAD = 96, 30.0          # canonical image side, bean radius (sqrt(area / pi))
NR, NT, NF = 20, 96, 24    # radii, angles (3.75 degrees), harmonics kept
KEEP = 0.40                # scan score kept for refine


def index():
    return pd.concat([pd.read_csv(ROOT / f"data/crops/index_{d}.csv") for d in SETS], ignore_index=True)


def canon_one(path):
    a = np.asarray(Image.open(ROOT / path).convert("RGB"))
    m = bean_mask(a)
    ok = bool(m.mean() < 0.98)
    ys, xs = np.nonzero(m)
    k = RAD / np.sqrt(m.sum() / np.pi)
    A = np.float32([[k, 0, S / 2 - 0.5 - k * xs.mean()], [0, k, S / 2 - 0.5 - k * ys.mean()]])
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    inter = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
    if k < 0.6:  # plain area reduction first, so no aliasing
        f = max(0.5, k)
        g2 = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        B = A.copy()
        B[:, :2] = A[:, :2] / f
        img = cv2.warpAffine(g2, B, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        img = cv2.warpAffine(g, A, (S, S), flags=cv2.INTER_LINEAR if inter else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mk = cv2.warpAffine(m.astype(np.uint8), A, (S, S), flags=cv2.INTER_NEAREST)
    return img, mk, ok


def canon():
    I = index()
    t = time.time()
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(canon_one, I.path, chunksize=100))
    np.savez(CACHE, ids=I.crop_id.to_numpy(str), img=np.stack([r[0] for r in R]), mask=np.stack([r[1] for r in R]),
             ok=np.array([r[2] for r in R]))
    I["ok"] = [r[2] for r in R]
    print("canon", len(R), f"{time.time() - t:.0f} s; mask failed (whole crop kept):", I.groupby("dataset").ok.apply(lambda v: int((~v).sum())).to_dict())


def texture(img, mk):
    """Band-pass grey inside the mask (normalised convolution, so the outline adds nothing), and the eroded mask."""
    m = mk.astype(np.float32)
    g = img.astype(np.float32) * m
    b = lambda s: cv2.GaussianBlur(g, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-3)  # noqa: E731
    e = cv2.erode(mk, np.ones((3, 3), np.uint8), iterations=2).astype(np.float32)
    return (b(0.8) - b(5.0)) * e, e


_th = 2 * np.pi * np.arange(NT) / NT
_r = np.linspace(2, 40, NR)
_mx = (S / 2 - 0.5 + _r[:, None] * np.cos(_th)).astype(np.float32)
_my = (S / 2 - 0.5 + _r[:, None] * np.sin(_th)).astype(np.float32)


def spectra(img, mk):
    """Unit-norm polar spectra (n, NR, NF) weighted by ring area."""
    Z = np.empty((len(img), NR, NF), np.complex64)
    for k in range(len(img)):
        t, e = texture(img[k], mk[k])
        p = cv2.remap(t, _mx, _my, cv2.INTER_LINEAR)
        q = cv2.remap(e, _mx, _my, cv2.INTER_LINEAR)
        w = np.sqrt(_r)[:, None]
        p = (p - (p * w).sum() / ((q * w).sum() + 1e-6) * q) * w
        F = np.fft.rfft(p, axis=1)[:, :NF]
        F[:, 1:] *= np.sqrt(2)
        Z[k] = F / (np.linalg.norm(F) + 1e-9)
    return Z


def scan_pairs(A, B, same, keep=KEEP, chunk=256):
    """Best normalised correlation over shifts and mirror for every pair; returns i, j, score, shift, flip above keep.
    Also the histogram of all scores (bins of 0.01 from -0.2 to 1)."""
    bi = np.ascontiguousarray(B.transpose(2, 0, 1))     # NF, n, NR
    res, hist, top = [], np.zeros(120, np.int64), np.full(len(A), -1.0, np.float32)
    for s in range(0, len(A), chunk):
        a = np.ascontiguousarray(A[s:s + chunk].transpose(2, 0, 1))
        j0 = s if same else 0
        for c in range(j0, len(B), 1024):
            best = sh = fl = None
            for flip in (0, 1):
                b = bi[:, c:c + 1024]
                x = np.matmul(a.conj(), (b.conj() if flip else b).transpose(0, 2, 1))   # NF, m, n
                x = x.transpose(1, 2, 0).copy()
                x[..., 1:] /= 2
                full = sfft.irfft(x, n=NT, axis=-1, workers=8, overwrite_x=True) * NT
                k = full.argmax(-1)
                v = np.take_along_axis(full, k[..., None], -1)[..., 0]
                if best is None:
                    best, sh, fl = v, k, np.zeros_like(k, bool)
                else:
                    u = v > best
                    best, sh, fl = np.where(u, v, best), np.where(u, k, sh), u
            ii, jj = np.indices(best.shape)
            if same:
                ok = (jj + c) > (ii + s)
                best = np.where(ok, best, -9)
            hist += np.histogram(best, bins=120, range=(-0.2, 1.0))[0]
            h = np.nonzero(best >= keep)
            res.append(np.column_stack([h[0] + s, h[1] + c, best[h], sh[h], fl[h]]).astype(np.float32))
    return np.concatenate(res), hist


def load_canon():
    z = np.load(CACHE)
    return z["ids"], z["img"], z["mask"]


def scan(sets=None):
    OUT.mkdir(parents=True, exist_ok=True)
    I = index()
    ids, img, mk = load_canon()
    assert (ids == I.crop_id.to_numpy(str)).all()
    for d in sets or SETS:
        t = time.time()
        k = np.nonzero((I.dataset == d).to_numpy())[0]
        Z = spectra(img[k], mk[k])
        R, hist = scan_pairs(Z, Z, True, keep=0.60 if len(k) > 5500 else KEEP)
        D = pd.DataFrame({"a": ids[k][R[:, 0].astype(int)], "b": ids[k][R[:, 1].astype(int)], "scan": R[:, 2].round(4),
                          "angle": R[:, 3] * 360 / NT, "flip": R[:, 4].astype(int)})
        D.to_csv(OUT / f"scan_{d}.csv.gz", index=False)
        pd.DataFrame({"bin_low": np.round(-0.2 + 0.01 * np.arange(120), 2), "pairs": hist}).to_csv(OUT / f"scan_hist_{d}.csv", index=False)
        print(d, "crops", len(k), "pairs", int(hist.sum()), "kept", len(D), f"{time.time() - t:.0f} s", flush=True)


def boxes(ds):
    """Box centres of every crop, from the same annotation copies make_crops.py used."""
    import make_crops as mc
    import re
    _, jobs = mc.build(ds)
    rows = []
    for _, key, p, sp, src, anns in jobs:
        for i, (name, (x, y, w, h)) in enumerate(anns):
            rows.append((f"{ds}_{re.sub(r'[^A-Za-z0-9]+', '_', src)[:120]}_{i}", x + w / 2, y + h / 2, w, h))
    return pd.DataFrame(rows, columns=["crop_id", "cx", "cy", "bw", "bh"]).drop_duplicates("crop_id").set_index("crop_id")


def fit(P, Q, tol):
    A, inl = cv2.estimateAffine2D(P, Q, ransacReprojThreshold=tol, maxIters=2000, confidence=0.999)
    if A is None:
        return None, 0
    sv = np.linalg.svd(A[:, :2], compute_uv=False)
    if sv[0] > 1.8 or sv[1] < 0.55:
        return None, 0
    return A, int(inl.sum())


def frames(sets=("ws_green_beans", "himawan_sni"), minscan=0.60):
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(0)
    for d in sets:
        I = pd.read_csv(ROOT / f"data/crops/index_{d}.csv").set_index("crop_id")
        B = boxes(d).reindex(I.index)
        assert B.cx.notna().all()
        assert (abs(B.bw.round() - I.box_w) <= 1).all() and (abs(B.bh.round() - I.box_h) <= 1).all()
        tol = 0.2 * float(B[["bw", "bh"]].mean(axis=1).median())
        D = pd.read_csv(OUT / f"scan_{d}.csv.gz")
        D = D[D.scan >= minscan].copy()
        for c in "ab":
            D["p" + c] = I.source_image[D[c]].to_numpy()
        D = D[D.pa != D.pb]
        sw = (D.pa > D.pb).to_numpy()
        for x, y in (("a", "b"), ("pa", "pb")):
            u, v = D[x].to_numpy(), D[y].to_numpy()
            D[x], D[y] = np.where(sw, v, u), np.where(sw, u, v)
        ph, null, pairs = [], [], []
        by = {p: g for p, g in B.groupby(I.source_image)}
        for (pa, pb), g in D.groupby(["pa", "pb"]):
            g = g.sort_values("scan", ascending=False)
            g = g[~g.a.duplicated() & ~g.b.duplicated()]
            if len(g) < 4:
                continue
            P = B.loc[g.a, ["cx", "cy"]].to_numpy(np.float32)
            Q = B.loc[g.b, ["cx", "cy"]].to_numpy(np.float32)
            A, n = fit(P, Q, tol)
            null.append(fit(P, Q[rng.permutation(len(Q))], tol)[1])
            r = {"photo_a": pa, "photo_b": pb, "matched": len(g), "inliers": n}
            if A is not None:
                a, b = by[pa], by[pb]
                X = a[["cx", "cy"]].to_numpy() @ A[:, :2].T + A[:, 2]
                dist = np.linalg.norm(X[:, None] - b[["cx", "cy"]].to_numpy()[None], axis=-1)
                j, i = dist.argmin(1), dist.argmin(0)
                m = [(k, j[k]) for k in range(len(a)) if i[j[k]] == k and dist[k, j[k]] <= 2 * tol]
                r.update(mirror=int(np.linalg.det(A[:, :2]) < 0), beans_a=len(a), beans_b=len(b), same_bean_by_position=len(m))
                pairs += [(pa, pb, a.index[k], b.index[q], n, float(dist[k, q])) for k, q in m]
            ph.append(r)
        ph = pd.DataFrame(ph).sort_values("inliers", ascending=False)
        ph.to_csv(OUT / f"frames_{d}.csv", index=False)
        pd.DataFrame(pairs, columns=["photo_a", "photo_b", "a", "b", "inliers", "dist"]).round(2).to_csv(OUT / f"frames_pairs_{d}.csv.gz", index=False)
        null = np.array(null)
        h = pd.DataFrame([{"min_inliers": k, "photo_pairs": int((ph.inliers >= k).sum()), "null_photo_pairs": int((null >= k).sum())}
                          for k in (4, 5, 6, 7, 8, 10, 15, 20, 30)])
        h.to_csv(OUT / f"frames_null_{d}.csv", index=False)
        print(d, "tolerance px", round(tol, 1), "tested photo pairs", len(ph), "\n", h.to_string(index=False), flush=True)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["canon", "scan", "frames"]
    if "canon" in steps:
        canon()
    if "scan" in steps:
        scan([s for s in steps if s in SETS] or None)
    if "frames" in steps:
        frames()
