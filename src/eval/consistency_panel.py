"""Poster panel "Does a consistency loss help?" (results/final/consistency/). Black only. Safe to rerun; missing conditions are pending.

Usage: .venv/bin/python src/eval/consistency_panel.py
Reads results/v2/runs/cs2-cons-{a,b,c,d}/ (smoke kernels are ignored). ResNet-50 trained on USK, 3 seeds per condition.
Per condition: in-dataset balanced accuracy (USK test), unseen balanced accuracy, good beans kept and defects found (mean over
Gope v2 all beans, j4ckdev all beans, WS v2 test scenes), and the share of USK test predictions that flip under each
perturbation (against the unperturbed image). 95% intervals: 2,000 group bootstraps of the test beans (the same draws for
every condition, so differences are paired); the value is the mean over the 3 seeds. Paired differences: D - C, C - A, B - C.
Per seed: the all-beans value of each seed (consistency_seeds.csv), and differences paired by seed number. The bootstrap
intervals do not cover seed-to-seed spread, so the per-seed table shows it.
"""
import glob
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import poster_v2 as pv  # noqa: E402

OUT = ROOT / "results/final/consistency"
COND = {"A": "A: one view", "C": "C: three views", "D": "D: three views + consistency", "B": "B: AugMix + consistency"}
UNSEEN = ["gope", "j4ckdev_colombia", "ws_green_beans"]
FAM = {"dark": ["dark_0.8", "dark_0.6", "dark_0.4"], "bright": ["bright_1.2", "bright_1.4", "bright_1.6"], "noise": ["noise_0.02", "noise_0.05", "noise_0.10"]}


def runs(c):
    P = sorted(p for p in glob.glob(str(ROOT / f"results/v2/runs/cs2-cons-{c.lower()}/preds/consistency_{c}__resnet50__s[123].csv.gz")) if "/._" not in p)
    return P if len(P) == 3 else []


def stats(c, W):
    rows = []
    for p in runs(c):
        d = pd.read_csv(p)
        d["score"] = d.logit_1 - d.logit_0
        r = {}
        for t in ["usk_coffee"] + UNSEEN:
            g = d[d.dataset == t]
            spl = ["test"] if t in ("usk_coffee", "ws_green_beans") else ["train", "val", "test"]
            r[t] = pv.boot_rec(g.crop_id.to_numpy(), g.y.to_numpy(), (g.score > 0).to_numpy().astype(int), [W[(t, x)] for x in spl])
        q = pd.read_csv(p.replace(".csv.gz", "_perturb.csv.gz"))
        ids, w = W[("usk_coffee", "test")]
        w = w[:, pd.Series(np.arange(len(ids)), index=ids).reindex(q.crop_id).to_numpy()]
        o = q["score_original"].to_numpy() > 0
        flips = {k: (w @ ((q[f"score_{k}"].to_numpy() > 0) != o)) / w.sum(1) for v in FAM.values() for k in v}
        rows.append({"in": r["usk_coffee"].mean(0), "unseen": np.mean([r[t].mean(0) for t in UNSEEN], 0),
                     "good": np.mean([r[t][0] for t in UNSEEN], 0), "defect": np.mean([r[t][1] for t in UNSEEN], 0),
                     **{f"flip_{f}": np.mean([flips[k] for k in ks], 0) for f, ks in FAM.items()},
                     "flip_all": np.mean(list(flips.values()), 0), **{f"flip_{k}": v for k, v in flips.items()}})
    if not rows:
        return None
    mean = {k: np.mean([x[k] for x in rows], 0) for k in rows[0]}
    mean["_seeds"] = [{k: x[k][0] for k in x} for x in rows]  # row 0 = all test beans
    return mean


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W = {(d, sp): pv.weights(d, sp, seed=11) for d in pv.TGT for sp in ("train", "val", "test")}
    A = {c: stats(c, W) for c in COND if runs(c)}
    keys = ["in", "unseen", "good", "defect", "flip_dark", "flip_bright", "flip_noise", "flip_all"]
    rows = []
    for c in COND:
        if c not in A:
            rows.append({"condition": COND[c], "status": "pending" if c != "B" else "pending (runs only if 2.5 h of quota stay)"})
            continue
        r = {"condition": COND[c], "status": "final, 3 seeds"}
        for k in A[c]:
            if k == "_seeds":
                continue
            r[k], r[k + "_lo"], r[k + "_hi"] = pv.ci(A[c][k])
        rows.append(r)
    T = pd.DataFrame(rows)
    T.round(6).to_csv(OUT / "consistency_panel.csv", index=False)
    D = []
    for a, b in (("D", "C"), ("C", "A"), ("B", "C"), ("D", "A")):
        if a in A and b in A:
            r = {"difference": f"{a} - {b}"}
            for k in keys:
                r[k], r[k + "_lo"], r[k + "_hi"] = pv.ci(A[a][k] - A[b][k])
            D.append(r)
        else:
            D.append({"difference": f"{a} - {b}", "status": "pending"})
    D = pd.DataFrame(D)
    D.round(6).to_csv(OUT / "consistency_differences.csv", index=False)
    S = pd.DataFrame([{"condition": COND[c], "seed": i + 1, **{k: x[k] for k in keys}} for c in COND if c in A for i, x in enumerate(A[c]["_seeds"])])
    S.round(6).to_csv(OUT / "consistency_seeds.csv", index=False)
    f = lambda r, k: "pending" if k not in r or pd.isna(r[k]) else f"{100 * r[k]:.1f} [{100 * r[k + '_lo']:.1f}, {100 * r[k + '_hi']:.1f}]"  # noqa: E731
    fd = lambda r, k: "pending" if k not in r or pd.isna(r[k]) else f"{100 * r[k]:+.1f} [{100 * r[k + '_lo']:+.1f}, {100 * r[k + '_hi']:+.1f}]"  # noqa: E731
    L = ["# Does a consistency loss help?", "", "ResNet-50 trained on USK, 3 seeds per condition, lr 2e-4, early stopping on USK validation macro F1. Unseen = mean over Gope v2",
         "(all beans), j4ckdev (all beans, same photo) and WS (v2 test scenes). Flips: share of the 1,143 USK test predictions that change under",
         "the perturbation (dark = gain 0.8/0.6/0.4, bright = 1.2/1.4/1.6, noise = sigma 0.02/0.05/0.10; mean of the three). [95% group-bootstrap",
         "interval over test beans, mean of 3 seeds.] Seeds are not resampled.", "",
         "| Condition | In-dataset USK | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Status |", "|---|---|---|---|---|---|---|---|---|"]
    for r in T.to_dict("records"):
        L.append(f"| {r['condition']} | " + " | ".join(f(r, k) for k in keys[:-1]) + f" | {r['status']} |")
    L += ["", "## Paired differences (points)", "", "| Difference | In-dataset | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Flips, all |", "|---|---|---|---|---|---|---|---|---|"]
    for r in D.to_dict("records"):
        L.append(f"| {r['difference']} | " + " | ".join(fd(r, k) for k in keys) + " |")
    L += ["", "## Per seed: unseen balanced accuracy (all beans)", "",
          "Each seed is one training run. The intervals above cover test beans only, so this is the spread they leave out.", "",
          "| Condition | Seed 1 | Seed 2 | Seed 3 | Mean | Range |", "|---|---|---|---|---|---|"]
    for c in COND:
        if c in A:
            u = [100 * x["unseen"] for x in A[c]["_seeds"]]
            L.append(f"| {COND[c]} | " + " | ".join(f"{v:.1f}" for v in u) + f" | {np.mean(u):.1f} | {max(u) - min(u):.1f} |")
        else:
            L.append(f"| {COND[c]} | pending | pending | pending | pending | pending |")
    L += ["", "## Per seed: paired differences in unseen balanced accuracy (points)", "",
          "Same seed number in both conditions. A difference is consistent only if all three seeds share its sign.", "",
          "| Difference | Seed 1 | Seed 2 | Seed 3 | Same sign in all 3 |", "|---|---|---|---|---|"]
    for a, b in (("D", "C"), ("C", "A"), ("B", "C"), ("D", "A")):
        if a in A and b in A:
            u = [100 * (x["unseen"] - y["unseen"]) for x, y in zip(A[a]["_seeds"], A[b]["_seeds"])]
            same = "yes" if all(v > 0 for v in u) or all(v < 0 for v in u) else "no"
            L.append(f"| {a} - {b} | " + " | ".join(f"{v:+.1f}" for v in u) + f" | {same} |")
        else:
            L.append(f"| {a} - {b} | pending | pending | pending | pending |")
    (OUT / "consistency_panel.md").write_text("\n".join(L) + "\n")
    figure(T, D, S)
    print("\n".join(L))


def figure(T, D, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = "black"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K, "axes.edgecolor": K})
    T = T.set_index("condition")
    conds = list(COND.values())
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1.3, 1.5]})
    panels = [(axs[0], [("unseen", "o", K, "Unseen balanced accuracy")], "Unseen datasets (%)", (40, 90)),
              (axs[1], [("good", "o", K, "Good beans kept"), ("defect", "s", "white", "Defects found")], "Unseen datasets (%)", (0, 100)),
              (axs[2], [("flip_dark", "v", K, "Dark"), ("flip_bright", "^", "white", "Bright"), ("flip_noise", "D", "0.5", "Noise")], "USK test predictions that flip (%)", None)]
    for ax, series, ylab, lim in panels:
        n = len(series)
        for j, (k, m, face, lab) in enumerate(series):
            for i, c in enumerate(conds):
                x = i + (j - (n - 1) / 2) * 0.22
                if c not in T.index or not str(T.loc[c, "status"]).startswith("final"):
                    if j == 0:
                        from matplotlib.transforms import blended_transform_factory
                        ax.text(i, 0.5, "pending" if "AugMix" not in c else "pending /\nnot run", ha="center", va="center", rotation=90, fontsize=9,
                                transform=blended_transform_factory(ax.transData, ax.transAxes))
                    continue
                v, lo, hi = (100 * T.loc[c, k + s] for s in ("", "_lo", "_hi"))
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=K, capsize=3, lw=1)
                ax.scatter(x, v, marker=m, s=60, facecolor=face, edgecolor=K, zorder=3, label=lab if i == 0 else None)
                if k == "unseen" and len(S):
                    sv = 100 * S.loc[S.condition == c, "unseen"].to_numpy()
                    ax.scatter(np.full(len(sv), x + 0.25), sv, marker="x", s=30, color=K, lw=1, zorder=3, label="Single seeds" if i == 0 else None)
        ax.set_xticks(range(len(conds)), [c.split(": ")[0] for c in conds], fontsize=12)
        ax.set_xlim(-0.6, len(conds) - 0.4)
        if lim:
            ax.set_ylim(*lim)
        else:
            ax.set_ylim(bottom=0)
        ax.set_ylabel(ylab, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        if n > 1 or ax is axs[0]:
            ax.legend(frameon=False, fontsize=10, loc="best")
    axs[0].set_title("Accuracy on new datasets", loc="left", fontsize=12)
    axs[1].set_title("Good kept and defects found", loc="left", fontsize=12)
    axs[2].set_title("Robustness to light and noise", loc="left", fontsize=12)
    note = "A: one view. C: three views (light, noise). D: C + consistency loss (JSD, lambda 1). B: AugMix + JSD (lambda 12). ResNet-50 trained on USK, 3 seeds; bars: 95% group-bootstrap intervals over test beans (not seeds); x: single seeds."
    ok = D[D.get("unseen").notna()] if "unseen" in D else D.iloc[0:0]
    if len(ok):
        note += "\nPaired differences, unseen balanced accuracy: " + "; ".join(f"{r.difference} {100 * r.unseen:+.1f} [{100 * r.unseen_lo:+.1f}, {100 * r.unseen_hi:+.1f}]" for r in ok.itertuples())
    if len(S) and len(ok):
        sg = []
        for d in ok.difference:
            a, b = (COND[x] for x in d.split(" - "))
            u = S[S.condition == a].unseen.to_numpy() - S[S.condition == b].unseen.to_numpy()
            if len(u) == 3:
                sg.append(f"{d} {'yes' if (u > 0).all() or (u < 0).all() else 'no'}")
        note += "\nSame sign in all 3 seeds, paired by seed number: " + "; ".join(sg) + "."
    fig.text(0.01, 0.01, note, fontsize=9, va="bottom")
    fig.suptitle("Does a consistency loss help?", x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"poster_consistency.{e}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
