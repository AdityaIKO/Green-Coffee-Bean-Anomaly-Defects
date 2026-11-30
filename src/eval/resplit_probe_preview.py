"""Preview of the new splits with frozen linear probes (paper recipe), old against v2. CPU only, writes one new file.

Usage: .venv/bin/python src/eval/resplit_probe_preview.py
Writes results/final/resplit/probe_preview.csv: binary balanced accuracy of the probe trained on the source.
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import shift_fixes as sf  # noqa: E402

NEW = {"gope": "gope_v2", "ws_green_beans": "ws_green_beans_v2"}


def ids(tab, s):
    d = tab[tab.split == s]
    return d.crop_id.to_numpy(), d.binary.to_numpy()


def main():
    old = {d: pd.read_csv(ROOT / f"splits/{d}.csv") for d in sf.BIN}
    new = {d: pd.read_csv(ROOT / f"splits/{NEW.get(d, d)}.csv") for d in sf.BIN}
    rows, keep = [], {}
    for bb in ("dinov2_s14", "dinov2_b14", "clip_b16"):
        E = sf.embeddings(bb)
        for ver, T in (("old", old), ("v2", new)):
            for src in sf.BIN:
                if ver == "v2" and src not in NEW:
                    clf = keep[(bb, src)]
                else:
                    clf = sf.fit_probe(E, *ids(T[src], "train"), *ids(T[src], "val"))
                if ver == "old":
                    keep[(bb, src)] = clf
                for tgt in sf.BIN:
                    x, y = ids(T[tgt], "test")
                    p = clf.predict(E.loc[x].to_numpy())
                    nr, dr = (p[y == 0] == 0).mean(), (p[y == 1] == 1).mean()
                    rows.append({"backbone": bb, "split": ver, "source": src, "target": tgt, "n_test": len(y), "bal_acc": (nr + dr) / 2, "normal_recall": nr, "defect_recall": dr})
            print(bb, ver, flush=True)
    D = pd.DataFrame(rows)
    D.round(4).to_csv(ROOT / "results/final/resplit/probe_preview.csv", index=False)
    P = D.pivot_table(index=["source", "target"], columns="split", values="bal_acc")
    P["change"] = P.v2 - P.old
    print((100 * P).round(1).to_string())
    I = D[D.source == D.target].pivot_table(index=["backbone", "source"], columns="split", values="bal_acc")
    print((100 * I).round(1).to_string())
    S = pd.DataFrame({"in_dataset": D[D.source == D.target].groupby("split").bal_acc.mean(), "unseen": D[D.source != D.target].groupby("split").bal_acc.mean()})
    S["drop"] = S.in_dataset - S.unseen
    print((100 * S).round(1))
    S.round(4).to_csv(ROOT / "results/final/resplit/probe_preview_mean.csv")


if __name__ == "__main__":
    main()
