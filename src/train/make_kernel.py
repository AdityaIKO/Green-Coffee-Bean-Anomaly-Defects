"""Write a Kaggle kernel folder for one batch of runs from src/train/train_template.py.

Usage: python src/train/make_kernel.py <slug> <task> <backbone[,backbone]> <seed[,seed]> [--smoke]
Sources default to every dataset of the task. Writes kaggle/runs/<slug>/.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"],
         "fine": ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]}
OWNER = "adityawahyuwijanarko"


def main(slug, task, backbones, seeds, smoke=False):
    runs = [{"backbone": b, "task": task, "source": s, "seed": int(sd)}
            for sd in seeds.split(",") for b in backbones.split(",") for s in TASKS[task]]
    if smoke:
        runs = list({r["backbone"]: r for r in reversed(runs)}.values())  # one run per backbone
    src = (ROOT / "src/train/train_template.py").read_text()
    src = src.replace("__RUNS__", json.dumps(runs)).replace("__SMOKE__", str(bool(smoke)))
    d = ROOT / "kaggle/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(src)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/coffee-shift-crops"],
        "competition_sources": [], "kernel_sources": []}, indent=2))
    (d / "runs.json").write_text(json.dumps(runs, indent=1))
    print(d, len(runs), "runs")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--smoke"]
    main(*a, smoke="--smoke" in sys.argv)
