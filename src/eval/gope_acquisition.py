"""Acquisition-shortcut check inside Gope (normal beans from Roboflow `g_p_bean`, defects from `coffeebean`).

Usage: python src/eval/gope_acquisition.py
Project and label are fully confounded (no class in both projects), so a within-class project probe is
impossible. Three substitutes, written to results/factor/gope_acquisition/:

1. stats.csv, effect_sizes.csv: per-crop image statistics inside the bean mask (brightness, colour,
   saturation, sharpness, high-frequency noise, bean size and aspect ratio in the source photo, JPEG
   quality of the source file). Effect size (Cohen's d) of Gope g_p_bean vs coffeebean is compared with
   normal vs defect in USK-Coffee and j4ckdev, where both classes share one acquisition. Colour and
   brightness are expected to differ with the label; sharpness, noise, JPEG quality and size should not.
2. duplicates.csv: the beans that appear in both projects (leakage audit pairs). A project probe on frozen
   features (trained without these beans) scores both copies. If the two copies of one bean get different
   project predictions, the features carry acquisition or export differences, not only bean content.
3. probe.csv: cross-validated AUROC of the project probe on DINOv2-S, DINOv2-B and CLIP features.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/prep"))
from bean_mask import bean_mask  # noqa: E402

OUT = ROOT / "results/factor/gope_acquisition"
EMB = ROOT / "results/runs/cs-embed/emb"


def jpeg_quality(path):
    """IJG quality estimate from the luminance quantization table (standard scaling)."""
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
    try:
        q = Image.open(path).quantization
    except Exception:
        return np.nan
    if not q:
        return np.nan
    t = np.array(q[0], float)
    s = np.median(t * 100 / std)
    return float((200 - s) / 2 if s <= 100 else 5000 / s)


def crop_stats(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    m = bean_mask(a)
    core = ndimage.binary_erosion(m, iterations=6)
    if core.sum() < 200:
        core = m
    g = a.astype(float).mean(-1)
    lap = ndimage.laplace(g)
    hp = g - ndimage.gaussian_filter(g, 1.0)
    hsv = np.asarray(Image.fromarray(a).convert("HSV")).astype(float)
    return {"brightness": g[m].mean(), "r": a[..., 0][m].mean(), "g": a[..., 1][m].mean(), "b": a[..., 2][m].mean(),
            "saturation": hsv[..., 1][m].mean(), "sharpness_laplace_var": lap[core].var(),
            "noise_hp_mad": np.median(np.abs(hp[core] - np.median(hp[core]))), "mask_fraction": m.mean()}


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s if s > 0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    groups = {}
    g = pd.read_csv(ROOT / "data/crops/index_gope.csv")
    g["group"] = np.where(g.source_image.str.startswith("gope_gpbean"), "gope_gpbean", "gope_coffeebean")
    rawidx = {(q.parent.parent.name if q.parent.name == "images" else q.parent.parent.name, q.name): q
              for proj in ("gope_coffeebean", "gope_gpbean") for q in (ROOT / "data/raw" / proj).rglob("*.jpg")
              if not q.name.startswith("._")}
    rawidx = {(k[1]): v for k, v in rawidx.items()}
    g["raw"] = g.source_image.map(lambda s: rawidx.get(s.split("/")[1]))
    groups["gope"] = g
    for ds in ("usk_coffee", "j4ckdev_colombia"):
        d = pd.read_csv(ROOT / f"data/crops/index_{ds}.csv")
        d["group"] = np.where(d.binary == 1, f"{ds}_defect", f"{ds}_normal")
        d["raw"] = None
        groups[ds] = d
    for ds, d in groups.items():
        # all of the small groups, a sample of up to 600 of the large ones
        take = []
        for grp, h in d.groupby("group"):
            take.append(h if len(h) <= 600 else h.sample(600, random_state=0))
        for _, r in pd.concat(take).iterrows():
            s = crop_stats(ROOT / r.path)
            s.update(crop_id=r.crop_id, dataset=ds, group=r.group, fine=r.fine, box_px=max(r.box_w, r.box_h),
                     aspect=r.box_w / r.box_h, jpeg_q=jpeg_quality(r.raw) if r.raw is not None else np.nan)
            rows.append(s)
    S = pd.DataFrame(rows)
    S.round(4).to_csv(OUT / "stats.csv", index=False)
    feats = ["brightness", "saturation", "r", "g", "b", "sharpness_laplace_var", "noise_hp_mad", "box_px", "aspect", "jpeg_q"]
    comp = {"gope: g_p_bean vs coffeebean": ("gope_gpbean", "gope_coffeebean"),
            "usk: normal vs defect": ("usk_coffee_normal", "usk_coffee_defect"),
            "j4ck: normal vs defect": ("j4ckdev_colombia_normal", "j4ckdev_colombia_defect")}
    E = pd.DataFrame({name: {f: cohens_d(S[S.group == a][f], S[S.group == b][f]) for f in feats}
                      for name, (a, b) in comp.items()})
    # class-matched view inside Gope: good beans vs the most normal-looking defect class (sour only)
    gs = S[(S.group == "gope_gpbean") & (S.fine == "normal")]
    so = S[(S.group == "gope_coffeebean") & (S.crop_id.isin(g[g.orig_label == "sour"].crop_id))]
    E["gope: good vs sour-only"] = [cohens_d(gs[f], so[f]) for f in feats]
    E.round(2).to_csv(OUT / "effect_sizes.csv")
    med = S.groupby("group")[feats].median().round(2)
    med.to_csv(OUT / "group_medians.csv")

    # duplicates across the two projects
    P = pd.read_csv(ROOT / "results/leakage/pairs.csv")
    P = P[(P.dataset_a == "gope") & (P.dataset_b == "gope")]
    cross = P[P.source_a.str.startswith("gope_gpbean") != P.source_b.str.startswith("gope_gpbean")]
    dup_ids = set(cross.crop_a) | set(cross.crop_b)
    probe, dups = [], []
    for bb in ("dinov2_s14", "dinov2_b14", "clip_b16"):
        z = np.load(EMB / f"{bb}.npz")
        pos = {i: k for k, i in enumerate(z["ids"].tolist())}
        X = z["emb"].astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        ids = g.crop_id.to_numpy()
        Xg = X[[pos[i] for i in ids]]
        y = (g.group == "gope_gpbean").to_numpy().astype(int)
        keep = ~np.isin(ids, list(dup_ids))
        # cross-validated project AUROC (groups = source photo would be ideal; one bean per photo in Gope v11)
        sc = np.zeros(keep.sum())
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xg[keep], y[keep]):
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(Xg[keep][tr], y[keep][tr])
            sc[te] = clf.decision_function(Xg[keep][te])
        probe.append({"backbone": bb, "project_auroc_cv": roc_auc_score(y[keep], sc), "n": int(keep.sum()),
                      "n_gpbean": int(y[keep].sum())})
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(Xg[keep], y[keep])
        prob = dict(zip(ids, clf.predict_proba(Xg)[:, 1]))
        # reference: cosine similarity of each gpbean bean to its nearest coffeebean bean (non-duplicate)
        A = Xg[(y == 1) & keep]
        B = Xg[(y == 0) & keep]
        nn = (A @ B.T).max(1)
        for _, r in cross.iterrows():
            ga, gb = (r.crop_a, r.crop_b) if r.source_a.startswith("gope_gpbean") else (r.crop_b, r.crop_a)
            dups.append({"backbone": bb, "gpbean_crop": ga, "coffeebean_crop": gb,
                         "gpbean_label": g.set_index("crop_id").orig_label[ga],
                         "coffeebean_label": g.set_index("crop_id").orig_label[gb],
                         "p_gpbean_for_gpbean_copy": prob[ga], "p_gpbean_for_coffeebean_copy": prob[gb],
                         "cos_between_copies": float(X[pos[ga]] @ X[pos[gb]]),
                         "ref_median_nn_cos_gpbean_to_coffeebean": float(np.median(nn))})
    pd.DataFrame(probe).round(4).to_csv(OUT / "probe.csv", index=False)
    pd.DataFrame(dups).round(4).to_csv(OUT / "duplicates.csv", index=False)
    print("effect sizes (Cohen's d):\n", E.round(2).to_string())
    print("\ngroup medians:\n", med.to_string())
    print("\nproject probe:\n", pd.DataFrame(probe).round(3).to_string(index=False))
    D = pd.DataFrame(dups)
    print("\nduplicates across projects:\n", D.round(3).drop(columns=["gpbean_crop", "coffeebean_crop"]).to_string(index=False))


if __name__ == "__main__":
    main()
