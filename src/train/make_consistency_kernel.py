"""Write a Kaggle kernel folder for one batch of runs from src/train/consistency_template.py.

Usage: python src/train/make_consistency_kernel.py <slug> <task> <backbone[,backbone]> <seed[,seed]> [--smoke]
       [--condition=A|C|D] [--lambda=1,6,12] [--lr=2e-4] [--views=light_noise|light_noise_bgcrop]
       [--perturb] [--sources=usk_coffee] [--owner=<kaggle-username>]
Sources default to ["usk_coffee"] (T1/T2/T5 are USK-only; T4 pools usk_coffee,gope,j4ckdev_colombia;
ws_green_beans is never a training source and is rejected). Writes kaggle/runs/<slug>/. 
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]}
DATASET_OWNER = "adityawahyuwijanarko"  # owner of the dataset sources
DEFAULT_SOURCES = ["usk_coffee"]


def main(slug, task, backbones, seeds, smoke=False, condition="D", lambdas="1", lr="2e-4",
         views="light_noise_bgcrop", perturb=False, sources=None, owner=None, lambda_val=None):
    # Parse comma-separated values
    bb_list = backbones.split(",")
    seed_list = [int(s) for s in seeds.split(",")]
    lambda_list = [float(x) for x in (lambda_val or lambdas).split(",")]
    view_list = views.split(",")
    srcs = sources.split(",") if sources else DEFAULT_SOURCES
    if not srcs or srcs == [""]:
        raise SystemExit("--sources must not be empty.")
    for s in srcs:
        if s == "ws_green_beans":
            raise SystemExit("ws_green_beans is NEVER a training source; refusing to generate the kernel.")

    runs = []
    for sd in seed_list:
        for b in bb_list:
            for lam in lambda_list:
                for v in view_list:
                    runs.append({"backbone": b, "condition": condition, "lambda": lam, "lr": float(lr),
                                 "views": v, "seed": sd, "source": srcs[0]})
    
    if smoke:
        # One run per backbone for smoke test
        runs = list({r["backbone"]: r for r in reversed(runs)}.values())

    src = (ROOT / "src/train/consistency_template.py").read_text()
    src = src.replace("__RUNS__", json.dumps(runs))
    src = src.replace("__SMOKE__", str(bool(smoke)))
    src = src.replace("__CONDITION__", json.dumps(condition))
    src = src.replace("__LAMBDA__", json.dumps(lambda_list[0] if lambda_list else 1.0))
    src = src.replace("__LR__", json.dumps(float(lr)))
    src = src.replace("__VIEWS__", json.dumps(view_list[0] if view_list else "light_noise"))
    src = src.replace("__SEED__", json.dumps(seed_list[0] if seed_list else 1))
    src = src.replace("__PERTURB__", str(bool(perturb) and not smoke))
    src = src.replace("__SOURCE__", json.dumps(srcs[0]))
    src = src.replace("__OWNER__", json.dumps(owner if owner else DATASET_OWNER))
    mask = (ROOT / "src/prep/bean_mask.py").read_text().split('"""', 2)[2]  # drop the module docstring
    src = src.replace("__BEAN_MASK__", mask.strip())
    d = ROOT / "kaggle/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(src)
    
    # Dataset sources: both coffee-shift-crops and coffee-shift-splits-v2
    dataset_sources = [
        f"{DATASET_OWNER}/coffee-shift-crops",
        f"{DATASET_OWNER}/coffee-shift-splits-v2"
    ]
    
    kernel_owner = owner if owner else DATASET_OWNER
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{kernel_owner}/{slug}",
        "title": slug,
        "code_file": f"{slug}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": []}, indent=2))
    (d / "runs.json").write_text(json.dumps(runs, indent=1))
    print(d, len(runs), "runs")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    kw = {}
    for x in sys.argv[1:]:
        if x.startswith("--") and "=" in x:
            k, v = x[2:].split("=", 1)
            if k == "lambda":
                k = "lambda_val"
            kw[k] = v
        elif x.startswith("--"):
            # Boolean flags
            kw[x[2:]] = True
    main(*a, **kw)