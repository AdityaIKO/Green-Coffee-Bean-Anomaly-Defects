"""Write a few-shot (RQ2) Kaggle kernel: shared header of train_template.py + fewshot_part.py.

Usage: python src/train/make_fewshot_kernel.py <task> <backbone> <seed>
Checkpoints come from the training kernels of the same seed (ResNet-50 binary: fp32-validation retrains).
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OWNER = "adityawahyuwijanarko"
KS = [0, 10, 25, 50, 100, 200]


def ckpt_kernel(task, bb, seed):
    b = bb.replace("_", "-")
    if task == "binary" and bb in ("resnet50", "efficientnet_b0"):
        return f"{OWNER}/cs-bin-fp32-s{seed}-{b}"
    return f"{OWNER}/cs-{'bin' if task == 'binary' else 'fine'}-s{seed}-{b}"


def main(task, bb, seed):
    seed = int(seed)
    slug = f"cs-fs-{'bin' if task == 'binary' else 'fine'}-s{seed}-{bb.replace('_', '-')}"
    head = (ROOT / "src/train/train_template.py").read_text().split("# ---------- one run ----------")[0]
    runs = [{"backbone": bb, "task": task, "seed": seed}]
    head = head.replace("__RUNS__", json.dumps(runs)).replace("__SMOKE__", "False").replace("__VARIANT__", '"none"')
    mask = (ROOT / "src/prep/bean_mask.py").read_text().split('"""', 2)[2]
    head = head.replace("__BEAN_MASK__", mask.strip())
    part = (ROOT / "src/train/fewshot_part.py").read_text().replace("__KS__", json.dumps(KS))
    d = ROOT / "kaggle/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(head + "\n" + part)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/coffee-shift-crops"],
        "competition_sources": [], "kernel_sources": [ckpt_kernel(task, bb, seed)]}, indent=2))
    # expected metrics: pairs with >= 2 shared classes x len(KS); binary: 12 pairs
    n_pairs = 12 if task == "binary" else None
    (d / "runs.json").write_text(json.dumps([{"task": task, "backbone": bb, "seed": seed, "ks": KS,
                                              "expected_metrics": n_pairs * len(KS) if n_pairs else None}]))
    print(slug)


if __name__ == "__main__":
    main(*sys.argv[1:])
