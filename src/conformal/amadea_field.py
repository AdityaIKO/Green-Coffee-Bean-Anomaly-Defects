"""RQ4 field check on the Amadea grade photos (real lot grades, never used for training).

Usage: python src/conformal/amadea_field.py [emb_dir]
Inputs: tile embeddings from kernel cs-amadea-embed (emb/amadea_<backbone>.npz, emb/amadea_tiles.csv), and the
bean-crop embeddings of the four binary datasets (results/runs/cs-embed/emb).
1. Defect probe: logistic regression (balanced, C on pooled source validation) trained on the training splits of
   USK, Gope, WS and j4ckdev pooled (frozen DINOv2-B or CLIP features, L2-normalised). Applied to every tile.
   Tile AUROC against the box labels (tile = 1 if a defect box centre lies inside). Caveat: tiles cut beans, and
   unboxed defective beans exist (only defect beans were annotated, completeness unknown).
2. Per photo: predicted defect share = mean tile defect probability; boxed defect count from the annotations.
   Spearman correlation of each with the ordinal grade (specialty < premium < exchange < below < off).
3. Split-conformal grade sets (alpha = 0.1), 50 random photo splits stratified by grade (40% fit, 30% calibrate,
   30% test). Fit: median score per grade. Nonconformity: |score - median of the candidate grade|, scaled by the
   pooled median absolute deviation. Reported for the model's predicted share and, as a ceiling, for the boxed
   count. Coverage, mean set size, and nearest-median point accuracy.
Writes results/conformal/amadea_*.csv.
"""
import csv
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/conformal"
GRADES = ["specialty", "premium", "exchange", "below", "off"]
BINARY = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
ALPHA, REPS = 0.1, 50


def source_probe(bb):
    z = np.load(ROOT / "results/runs/cs-embed/emb" / f"{bb}.npz")
    E = z["emb"].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    pos = {i: k for k, i in enumerate(z["ids"].tolist())}
    X, y, sp = [], [], []
    for ds in BINARY:
        for r in csv.DictReader(open(ROOT / "splits" / f"{ds}.csv")):
            X.append(E[pos[r["crop_id"]]]); y.append(int(r["binary"])); sp.append(r["split"])
    X, y, sp = np.array(X), np.array(y), np.array(sp)
    best = (-1, None, None)
    for C in (0.1, 1.0, 10.0, 100.0):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X[sp == "train"], y[sp == "train"])
        f = f1_score(y[sp == "val"], m.predict(X[sp == "val"]), average="macro")
        if f > best[0]:
            best = (f, C, m)
    return best[2], best[1]


def conformal_sets(score, grade, rng):
    """score, grade (0..4) per photo -> per-rep coverage, set size, point accuracy."""
    res = []
    idx_by_g = [np.where(grade == g)[0] for g in range(5)]
    for _ in range(REPS):
        fit, cal, te = [], [], []
        for ix in idx_by_g:
            p = rng.permutation(ix)
            a, b = int(0.4 * len(p)), int(0.7 * len(p))
            fit += list(p[:a]); cal += list(p[a:b]); te += list(p[b:])
        fit, cal, te = map(np.array, (fit, cal, te))
        med = np.array([np.median(score[fit][grade[fit] == g]) for g in range(5)])
        mad = np.median(np.abs(score[fit] - med[grade[fit]])) + 1e-9
        s_cal = np.abs(score[cal] - med[grade[cal]]) / mad
        q = np.quantile(s_cal, min(1.0, (1 - ALPHA) * (1 + 1 / len(cal))))
        S = np.abs(score[te][:, None] - med[None, :]) / mad <= q
        res.append({"coverage": S[np.arange(len(te)), grade[te]].mean(), "set_size": S.sum(1).mean(),
                    "point_acc": (np.abs(score[te][:, None] - med[None, :]).argmin(1) == grade[te]).mean()})
    return pd.DataFrame(res).agg(["mean", "std"])


def main(emb_dir):
    emb_dir = pathlib.Path(emb_dir)
    tiles = pd.read_csv(emb_dir / "amadea_tiles.csv")
    tiles["y"] = (tiles.n_box_centres > 0).astype(int)
    rng = np.random.default_rng(0)
    photo = tiles.groupby("file").agg(grade=("grade", "first"), boxes=("n_box_centres", "sum")).reset_index()
    photo["g"] = photo.grade.map(GRADES.index)
    rows, conf = [], []
    for bb in ("dinov2_b14", "clip_b16"):
        f = emb_dir / f"amadea_{bb}.npz"
        if not f.exists():
            continue
        T = np.load(f)["emb"].astype(np.float32)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-8
        assert len(T) == len(tiles), (len(T), len(tiles))
        m, C = source_probe(bb)
        tiles[f"p_{bb}"] = m.predict_proba(T)[:, 1]
        share = tiles.groupby("file")[f"p_{bb}"].mean()
        photo[f"share_{bb}"] = photo.file.map(share)
        rho_g = spearmanr(photo[f"share_{bb}"], photo.g).correlation
        rho_b = spearmanr(photo[f"share_{bb}"], photo.boxes).correlation
        rows.append({"backbone": f"{bb}_linear", "C": C, "tile_auroc": roc_auc_score(tiles.y, tiles[f"p_{bb}"]),
                     "mean_tile_p_defect": tiles[f"p_{bb}"].mean(), "share_boxed_tiles": tiles.y.mean(),
                     "spearman_share_vs_grade": rho_g, "spearman_share_vs_boxcount": rho_b})
        c = conformal_sets(photo[f"share_{bb}"].to_numpy(), photo.g.to_numpy(), rng)
        conf.append({"predictor": f"{bb}_linear share", **{f"{k}_{s}": c.loc[s, k] for k in c.columns for s in c.index}})
    c = conformal_sets(photo.boxes.to_numpy().astype(float), photo.g.to_numpy(), rng)
    conf.append({"predictor": "boxed defect count (annotation ceiling)",
                 **{f"{k}_{s}": c.loc[s, k] for k in c.columns for s in c.index}})
    rows.append({"backbone": "annotation", "spearman_share_vs_grade": spearmanr(photo.boxes, photo.g).correlation})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "amadea_probe.csv", index=False)
    pd.DataFrame(conf).round(4).to_csv(OUT / "amadea_conformal.csv", index=False)
    photo.round(4).to_csv(OUT / "amadea_photos.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(conf).round(3).to_string(index=False))
    print(photo.groupby("grade")[[c for c in photo.columns if c.startswith("share_")] + ["boxes"]].median().reindex(GRADES).round(3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/runs/cs-amadea-embed/emb")
