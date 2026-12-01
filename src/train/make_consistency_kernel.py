"""Write a Kaggle kernel folder for one batch of runs from src/train/consistency_template.py. 

Usage: python src/train/make_consistency_kernel.py <slug> <task> <backbone[,backbone]> <seed[,seed]> [--smoke] 
       [--variant=masked|bgonly|degrade_train] [--sources=gope,usk_coffee] 
Sources default to every dataset of the task. Writes kaggle/runs/<slug>/. 
""" 
import json 
import pathlib 
import sys 

ROOT = pathlib.Path(__file__).resolve().parents[2] 
TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"], 
         "fine": ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]} 
OWNER = "adityawahyuwijanarko" 


def main(slug, task, backbones, seeds, smoke=False, variant="none", sources=None): 
    srcs = sources.split(",") if sources else TASKS[task] 
    runs = [{"backbone": b, "task": task, "source": s, "seed": int(sd)} 
            for sd in seeds.split(",") for b in backbones.split(",") for s in srcs] 
    if smoke: 
        runs = list({r["backbone"]: r for r in reversed(runs)}.values())  # one run per backbone 
    src = (ROOT / "src/train/consistency_template.py").read_text() 
    src = src.replace("__RUNS__", json.dumps(runs)).replace("__SMOKE__", str(bool(smoke))) 
    src = src.replace("__VARIANT__", json.dumps(variant)) 
    mask = (ROOT / "src/prep/bean_mask.py").read_text().split('"""', 2)[2]  # drop the module docstring 
    src = src.replace("__BEAN_MASK__", mask.strip()) 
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
    a = [x for x in sys.argv[1:] if not x.startswith("--")] 
    kw = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x) 
    main(*a, smoke="--smoke" in sys.argv, **kw)