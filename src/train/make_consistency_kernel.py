"""Kaggle kernels for the consistency supplement (src/train/consistency_template.py). Pushes nothing.

Usage: python src/train/make_consistency_kernel.py
Writes kaggle/runs/cs2-cons-*/ and kaggle/runs/cs2_cons_kernels.csv. ResNet-50, source USK, views light_noise,
lr 2e-4, lambda 1 for D and 12 for B (AugMix default). Both datasets attached, Tesla T4, private, owner = the author.
"""
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OWNER = "adityawahyuwijanarko"
DATA = [f"{OWNER}/coffee-shift-crops", f"{OWNER}/coffee-shift-splits-v2"]
LAM = {"A": 0.0, "B": 12.0, "C": 0.0, "D": 1.0}
# (slug, condition, seeds, smoke, perturb, stage, estimated GPU h incl. start-up)
KERNELS = [("cs2-cons-smoke-c", "C", [1], True, True, "smoke", 0.15), ("cs2-cons-smoke-d", "D", [1], True, True, "smoke", 0.15),
           ("cs2-cons-c", "C", [1, 2, 3], False, True, "T2", 0.9), ("cs2-cons-d", "D", [1, 2, 3], False, True, "T2", 0.9),
           ("cs2-cons-a", "A", [1, 2, 3], False, True, "T5", 0.45), ("cs2-cons-b", "B", [1, 2, 3], False, True, "T3", 1.3)]


def write(slug, cond, seeds, smoke, perturb):
    runs = [{"backbone": "resnet50", "condition": cond, "lambda": LAM[cond], "lr": 2e-4, "views": "augmix" if cond == "B" else "light_noise" if cond != "A" else "base", "seed": s} for s in seeds]
    src = (ROOT / "src/train/consistency_template.py").read_text()
    for k, v in (("__RUNS__", json.dumps(runs)), ("__SMOKE__", str(smoke)), ("__PERTURB__", str(perturb))):
        assert src.count(k) == 1, k
        src = src.replace(k, v)
    d = ROOT / "kaggle/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(src)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": DATA, "competition_sources": [], "kernel_sources": []}, indent=2))
    return runs


def main():
    rows = []
    for slug, cond, seeds, smoke, perturb, stage, h in KERNELS:
        write(slug, cond, seeds, smoke, perturb)
        rows.append({"stage": stage, "slug": slug, "condition": cond, "seeds": " ".join(map(str, seeds)), "smoke": smoke, "perturb": perturb, "est_gpu_h": h})
    with open(ROOT / "kaggle/runs/cs2_cons_kernels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "kernels written")


if __name__ == "__main__":
    main()
