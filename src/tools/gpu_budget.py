"""GPU-hour budget from the measured 200-step timings (Gate G4).

Usage: python src/tools/gpu_budget.py [results/timing/timing.csv]
Writes results/timing/budget.csv and prints a markdown table for docs/compute.md.
Every assumption is a constant below so the budget can be recomputed when the protocol changes.
"""
import csv
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Protocol (brief 5.1-5.4, label_map.yaml tasks)
TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"],
         "fine": ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]}
SEEDS = 3
BATCH = 32
EPOCHS = 15                 # cap; early stopping on source val usually ends sooner
EVAL_FACTOR = 1.35          # + val each epoch and test on every target (forward only, ~1/3 of a train step)
OVERHEAD_MIN = 3            # per run: model build, data load from zips, checkpoint
KS = [10, 25, 50, 100, 200]  # k = 0 needs no training
FS_EPOCHS, FS_MIN_STEPS = 30, 100
FACTOR_RUNS = 20            # background-only, masked, gray-world, train-degraded (brief 6.2)
N_CROPS_EMBED = 37766


def train_sizes():
    out = {}
    for ds in {d for v in TASKS.values() for d in v}:
        with open(ROOT / "splits" / f"{ds}.csv") as f:
            out[ds] = sum(r["split"] == "train" for r in csv.DictReader(f))
    return out


def n_classes():
    return {"binary": 2, "fine": 6}


def main(path):
    t = {r["model"]: r for r in csv.DictReader(open(path))}
    ms = {k: float(v["ms_per_step"]) for k, v in t.items() if v["ms_per_step"]}
    ips = {k: float(v["img_per_s"]) for k, v in t.items()}
    sizes = train_sizes()
    sup_t = min(("vit_b16", "swin_t"), key=lambda m: ms[m])  # brief: ViT-B/16 or Swin-T
    finetuned = ["resnet50", "efficientnet_b0", sup_t, "dinov2_s14_ft", "dinov2_b14_ft"]
    rows = []

    # 1. Embedding extraction: every crop per frozen backbone, 4 variants (original, masked, gray-world, degraded)
    h = sum(N_CROPS_EMBED * 4 / ips[m] for m in ("dinov2_b14_embed", "clip_b16_embed")) / 3600
    h += 2 * 2 * OVERHEAD_MIN / 60
    rows.append(("Embedding extraction (DINOv2-B, CLIP B/16; 4 image variants)", 2, h))

    # 2. In-dataset + cross-dataset: one training per source, tested on all targets
    runs, h = 0, 0.0
    for m in finetuned:
        for task, dss in TASKS.items():
            for ds in dss:
                steps = math.ceil(sizes[ds] / BATCH) * EPOCHS
                h += SEEDS * (steps * ms[m] / 1000 * EVAL_FACTOR + OVERHEAD_MIN * 60) / 3600
                runs += SEEDS
    rows.append((f"Fine-tune grid ({len(finetuned)} backbones x 8 source-task cells x {SEEDS} seeds)", runs, h))

    # 3. Few-shot: linear probes run on cached embeddings (CPU); full fine-tune for best backbone only.
    pairs = sum(len(d) * (len(d) - 1) for d in TASKS.values())
    runs, h = 0, 0.0
    worst = max(ms[m] for m in finetuned)  # best backbone unknown until G5; budget for the slowest
    for task, dss in TASKS.items():
        for _ in range(len(dss) * (len(dss) - 1)):
            for k in KS:
                steps = max(FS_MIN_STEPS, math.ceil(k * n_classes()[task] / BATCH) * FS_EPOCHS)
                h += SEEDS * (steps * worst / 1000 * EVAL_FACTOR + OVERHEAD_MIN * 60 / 3) / 3600
                runs += SEEDS
    rows.append((f"Few-shot full fine-tune ({pairs} ordered pairs x {len(KS)} k x {SEEDS} seeds, slowest backbone)",
                 runs, h))
    lp_runs = pairs * (len(KS) + 1) * SEEDS * 2
    rows.append(("Few-shot linear probes (2 backbones, on cached embeddings)", lp_runs, 0.0))

    # 4. Factor tests: average-size source, DINOv2-B and ResNet-50
    avg = sum(sizes.values()) / len(sizes)
    per = (math.ceil(avg / BATCH) * EPOCHS * (ms["dinov2_b14_ft"] + ms["resnet50"]) / 2 / 1000 * EVAL_FACTOR
           + OVERHEAD_MIN * 60) / 3600
    rows.append((f"Factor tests ({FACTOR_RUNS} runs)", FACTOR_RUNS, FACTOR_RUNS * per))
    rows.append(("Conformal batch simulation", 0, 0.0))

    total = sum(r[2] for r in rows)
    out = ROOT / "results" / "timing" / "budget.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "runs", "gpu_hours"])
        w.writerows([(b, r, round(h, 2)) for b, r, h in rows] + [("Total", "", round(total, 2))])
    print(f"GPU: {next(iter(t.values()))['gpu']}; supervised transformer chosen: {sup_t}\n")
    print("| Model | ms/step (bs 32) | img/s | peak GB |\n| --- | --- | --- | --- |")
    for k, v in t.items():
        print(f"| {k} | {v['ms_per_step'] or '-'} | {v['img_per_s']} | {v['peak_gb'] or '-'} |")
    print("\n| Block | Runs | GPU hours |\n| --- | --- | --- |")
    for b, r, h in rows:
        print(f"| {b} | {r} | {h:.1f} |")
    print(f"| **Total** | | **{total:.1f}** |")
    print("\ntrain sizes:", sizes)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "timing" / "timing.csv")
