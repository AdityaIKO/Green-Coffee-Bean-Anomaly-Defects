"""Cross-dataset matrix and drop table from results/runs/*/metrics/*.json.

Usage: python src/eval/summarize_cross.py <task> [seed]
Writes results/cross/<task>_matrix.csv (one row per backbone, source, target) and
results/cross/<task>_drop_simple.csv (per backbone and source: in-dataset score, mean cross score, drop),
and prints markdown tables. Cross scores use every crop of the target ("cross_all"). Superseded for the paper by cross_analysis.py
(binary) and fine_analysis.py (fine); kept as a quick unfiltered overview.
"""
import csv
import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHORT = {"usk_coffee": "USK", "gope": "Gope", "ws_green_beans": "WS", "j4ckdev_colombia": "j4ck",
         "gcb_sca": "GCB", "himawan_sni": "Himawan"}
ORDER = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14",
         "dinov2_s14_linear", "dinov2_b14_linear", "clip_b16_linear"]


def main(task, seed=None):
    # training runs only (few-shot, factor variants and re-prediction metrics have other formats); when a run
    # exists twice, the CNN retrain with fp32 validation (cs-bin-fp32) replaces the original, as in cross_analysis
    files = sorted((p for p in ROOT.glob("results/runs/*/metrics/*.json")
                    if "smoke" not in p.parts[-3] and not p.parts[-3].startswith("cs-sf-")  # shift-fix runs
                    and not p.name.startswith("._")),
                   key=lambda p: 1 if p.parts[-3].startswith("cs-bin-fp32") else 0)
    keep = {}
    for p in files:
        r = json.load(open(p))
        if "eval" not in r or r.get("variant", "none") != "none" or r.get("task") != task:
            continue
        if seed is None or r["seed"] == int(seed):
            keep[(r["backbone"], r["seed"], r["source"])] = r
    runs = list(keep.values())
    out = ROOT / "results/cross"
    out.mkdir(parents=True, exist_ok=True)
    mat, drop = [], []
    for r in runs:
        for ds, e in r["eval"].items():
            mat.append({"backbone": r["backbone"], "seed": r["seed"], "source": r["source"], "target": ds,
                        "role": e["role"], "n": e["n"], "macro_f1": e["macro_f1"], "bal_acc": e["bal_acc"],
                        "acc": e.get("acc")})
    with open(out / f"{task}_matrix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mat[0]))
        w.writeheader()
        w.writerows(sorted(mat, key=lambda x: (ORDER.index(x["backbone"]) if x["backbone"] in ORDER else 99,
                                               x["seed"], x["source"], x["target"])))
    g = defaultdict(list)
    for r in runs:
        g[(r["backbone"], r["source"])].append(r)
    for (bb, src), rs in g.items():
        for r in rs:
            ind = r["eval"][src]
            cross = [e for d, e in r["eval"].items() if d != src]
            mf = sum(e["macro_f1"] for e in cross) / len(cross)
            mb = sum(e["bal_acc"] for e in cross) / len(cross)
            drop.append({"backbone": bb, "seed": r["seed"], "source": src,
                         "in_macro_f1": ind["macro_f1"], "cross_macro_f1": round(mf, 4),
                         "drop_macro_f1": round(ind["macro_f1"] - mf, 4),
                         "in_bal_acc": ind["bal_acc"], "cross_bal_acc": round(mb, 4),
                         "drop_bal_acc": round(ind["bal_acc"] - mb, 4)})
    drop.sort(key=lambda x: (ORDER.index(x["backbone"]) if x["backbone"] in ORDER else 99, x["seed"], x["source"]))
    with open(out / f"{task}_drop_simple.csv", "w", newline="") as f:  # not fine_drop.csv (fine_analysis.py)
        w = csv.DictWriter(f, fieldnames=list(drop[0]))
        w.writeheader()
        w.writerows(drop)

    # markdown: balanced accuracy matrix per backbone, then drop summary
    dsets = sorted({m["source"] for m in mat} | {m["target"] for m in mat}, key=lambda d: list(SHORT).index(d))
    for bb in [b for b in ORDER if any(m["backbone"] == b for m in mat)]:
        print(f"\n{bb}: balanced accuracy (%), rows = train, columns = test (diagonal = in-dataset test split)")
        print("| train \\ test | " + " | ".join(SHORT[d] for d in dsets) + " |")
        print("| --- |" + " --- |" * len(dsets))
        for s in dsets:
            cells = []
            for t in dsets:
                v = [m["bal_acc"] for m in mat if m["backbone"] == bb and m["source"] == s and m["target"] == t]
                cells.append(f"{100 * sum(v) / len(v):.1f}" if v else "")
            print(f"| {SHORT[s]} | " + " | ".join(cells) + " |")
    print("\nMean over sources: in-dataset vs cross-dataset (%)")
    print("| Backbone | In-dataset bal. acc | Cross bal. acc | Drop (points) | In-dataset macro F1 | Cross macro F1 | Drop (points) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for bb in [b for b in ORDER if any(d["backbone"] == b for d in drop)]:
        rs = [d for d in drop if d["backbone"] == bb]
        a = lambda k: 100 * sum(d[k] for d in rs) / len(rs)  # noqa: E731
        print(f"| {bb} | {a('in_bal_acc'):.1f} | {a('cross_bal_acc'):.1f} | {a('drop_bal_acc'):.1f} | "
              f"{a('in_macro_f1'):.1f} | {a('cross_macro_f1'):.1f} | {a('drop_macro_f1'):.1f} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
