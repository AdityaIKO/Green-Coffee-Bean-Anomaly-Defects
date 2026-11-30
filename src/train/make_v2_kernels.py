"""Kaggle kernels for the v2 rerun (results/final/resplit/RUN_PLAN.md): Gope retrained on gope_v2, WS as a target only.

Usage: .venv/bin/python src/train/make_v2_kernels.py
Writes kaggle/runs/cs2-*/ and kaggle/runs/cs2_kernels.csv. Pushes nothing. The old generators and templates are read,
not changed. Every edit below must match exactly once, else the build stops. Slugs start with cs2- so that loaders of
the old results (cs-*) never read them, and new Gope checkpoints cannot be confused with old ones.
"""
import ast
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/train"))
import make_fewshot_kernel as fsk  # noqa: E402
import make_shift_kernels as msk  # noqa: E402

OWNER = msk.OWNER
BBS = ["resnet50", "efficientnet_b0", "swin_t", "dinov2_s14", "dinov2_b14"]
SEEDS = (1, 2, 3)
DATASETS = [f"{OWNER}/coffee-shift-crops", f"{OWNER}/coffee-shift-splits-v2"]
WS = "ws_green_beans"
N = {"gope": 2038, WS: 18223}
for k, v in N.items():
    assert len(pd.read_csv(ROOT / f"splits/{k}_v2.csv")) == v


def once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


READ_OLD = 'rows = list(csv.DictReader(open(os.path.join(root, f"{ds}.csv"))))'
READ_V2 = 'rows = list(csv.DictReader(open(split_file(ds))))'
FN = f'''

V2 = {json.dumps(N)}  # re-split datasets and their row counts; every other dataset keeps its old split file


def split_file(ds):
    if ds not in V2:
        return os.path.join(root, f"{{ds}}.csv")
    f = glob.glob(f"/kaggle/input/**/{{ds}}_v2.csv", recursive=True)
    assert len(f) == 1, (ds, f)
    n = sum(1 for _ in csv.DictReader(open(f[0])))
    assert n == V2[ds], (ds, n)
    print("v2 split for", ds, n, "rows", flush=True)
    return f[0]

'''


def v2(s):
    """Read the v2 split files, and refuse to train on WS."""
    s = once(s, READ_OLD, READ_V2)
    s = once(s, 'print("dataset root", root', FN.lstrip("\n").rstrip("\n") + '\n\n\nprint("dataset root", root')
    return once(s, 't0 = time.time()\nfor ds in needed:\n    rows', f'assert all(r.get("source") != "{WS}" for r in RUNS)\nt0 = time.time()\nfor ds in needed:\n    rows')


LOG = []


def write(slug, code, kernels=(), note="", hours=None, wave=None):
    ast.parse(code)
    for t in ("__RUNS__", "__SMOKE__", "__VARIANT__", "__BEAN_MASK__", "__KS__", "__POOLS__"):
        assert t not in code, (slug, t)
    d = ROOT / "kaggle/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(code)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": DATASETS,
        "competition_sources": [], "kernel_sources": list(kernels)}, indent=2))
    LOG.append({"wave": wave, "slug": slug, "what": note, "est_gpu_h": hours, "needs_outputs_of": " ".join(k.split("/")[1] for k in kernels)})


def train(task, bbs, seeds, variant="none"):
    runs = [{"backbone": b, "task": task, "source": "gope", "seed": s} for s in seeds for b in bbs]
    return v2(msk.base(runs, variant=variant))


def fewshot(task, seed):
    bbs = ["resnet50", "swin_t", "dinov2_b14"]
    head = v2(msk.header([{"backbone": b, "task": task, "seed": seed} for b in bbs]))
    head = once(head, f'"binary": ["usk_coffee", "gope", "{WS}", "j4ckdev_colombia"]', '"binary": ["usk_coffee", "gope", "j4ckdev_colombia"]')
    part = (ROOT / "src/train/fewshot_part.py").read_text().replace("__KS__", json.dumps(fsk.KS))
    part = once(part, '        if len(cks) != 1:\n            print("checkpoint not found or ambiguous:", src, bb, seed, cks, flush=True)\n            continue\n',
                '        cks = [p for p in cks if ("/cs2-" in p) == (src == "gope")]  # new Gope models, old models of the other sets\n'
                '        assert len(cks) == 1, (src, bb, seed, cks)\n')
    part = once(part, "            if tgt == src:\n                continue\n", '            if tgt == src or "gope" not in (src, tgt):\n                continue\n')
    b = lambda x: x.replace("_", "-")  # noqa: E731
    old = [fsk.ckpt_kernel(task, x, seed) for x in bbs]
    new = [f"{OWNER}/cs2-{'bin' if task == 'binary' else 'fine'}-s{seed}"]
    assert all(b(x) in k for x, k in zip(bbs, old))
    return head + "\n" + part, new + old


def degrade_test():
    s = (ROOT / "kaggle/runs/cs-fac-degrade-test/cs-fac-degrade-test.py").read_text()
    s = once(s, READ_OLD, READ_V2)
    s = once(s, "ckpts = sorted(glob.glob", FN.lstrip("\n").rstrip("\n") + "\n\n\nckpts = sorted(glob.glob")
    s = once(s, "ckpt/binary__*__s1.pt", "ckpt/binary__gope__*.pt")
    s = once(s, "assert len(ckpts) == 20, ckpts", 'assert len(ckpts) == 15 and all("/cs2-" in c for c in ckpts), ckpts')
    s = once(s, '_, src, bb, _ = name.split("__")', '_, src, bb, sd = name.split("__")')
    s = once(s, '"seed": 1,', '"seed": int(sd[1:]),')
    return s


def lodo(seed):
    s = msk.lodo_code(seed)
    for t in msk.BIN:  # WS leaves every pool; every dataset is still a held-out target once
        s = once(s, f'"lodo-{t}": ' + json.dumps([d for d in msk.BIN if d != t]), f'"lodo-{t}": ' + json.dumps([d for d in msk.BIN if d not in (t, WS)]))
    return v2(s)


def aug():
    # the three seeds in one kernel, Gope source only
    s = msk.aug_code(1)
    old = json.dumps([{"backbone": "dinov2_b14", "task": "binary", "source": t, "seed": 1} for t in msk.BIN])
    return v2(once(s, old, json.dumps([{"backbone": "dinov2_b14", "task": "binary", "source": "gope", "seed": x} for x in SEEDS])))


def adabn():
    """As before, but the beans used for cut-offs (half of the normal train beans, at most 200) are not adapted on."""
    s = v2(msk.header([{"task": "binary"}])) + msk.ADABN
    s = once(s, 'assert len(CK) == 24, CK', f'CK = [p for p in CK if "__{WS}__" not in p and ("/cs2-" in p) == ("__gope__" in p)]\nassert len(CK) == 18, CK\nimport hashlib')
    s = once(s, '        tr = np.where(D["split"] == "train")[0]\n',
             '        nt = np.where((D["split"] == "train") & (D["binary"] == 0))[0]\n'
             '        h = int(hashlib.md5(f"{tgt}|adabn-held".encode()).hexdigest()[:8], 16)\n'
             '        held = set(np.random.default_rng(h).permutation(nt)[:min(200, len(nt) // 2)].tolist())\n'
             '        tr = np.array([i for i in np.where(D["split"] == "train")[0] if i not in held])\n')
    s = once(s, '"base_logit_0", "base_logit_1"])', '"base_logit_0", "base_logit_1", "held_for_cutoff"])')
    return once(s, '+ [f"{v:.4f}" for v in base_lg[i]])', '+ [f"{v:.4f}" for v in base_lg[i]] + [int(i in held)])')


def main():
    # an old kernel is attached only to see how checkpoint paths look (the few-shot and AdaBN kernels pick by path)
    sm = train("binary", ["resnet50"], [1]) + '\nprint("checkpoint paths", glob.glob("/kaggle/input/**/ckpt/*.pt", recursive=True), flush=True)\n'
    write("cs2-smoke", sm, [f"{OWNER}/cs-bin-fp32-s1-resnet50"], note="gate G-C: one Gope ResNet-50 run, seed 1", hours=0.1, wave=0)
    for s in SEEDS:
        write(f"cs2-bin-s{s}", train("binary", BBS, [s]), note="binary grid, Gope source, 5 backbones", hours=0.4, wave=1)
        write(f"cs2-fine-s{s}", train("fine", BBS, [s]), note="defect-type grid, Gope source, 5 backbones", hours=0.3, wave=1)
    for s in SEEDS:
        for task, n, h in (("binary", "bin", 0.73), ("fine", "fine", 0.94)):
            code, k = fewshot(task, s)
            write(f"cs2-fs-{n}-s{s}", code, k, note=f"few-shot {task}, pairs with Gope, 3 backbones", hours=h, wave=2)
    for var, h in (("masked", 0.62), ("bgonly", 0.60), ("border", 0.42), ("degrade_train", 0.50)):
        write(f"cs2-fac-{var.replace('_', '-')}", train("binary", ["resnet50", "dinov2_b14"], SEEDS, var), note=f"factor test {var}, Gope source, 2 backbones x 3 seeds", hours=h, wave=3)
    write("cs2-fac-degrade-test", degrade_test(), [f"{OWNER}/cs2-bin-s{s}" for s in SEEDS], note="degrade test, 15 new Gope models", hours=0.34, wave=3)
    write("cs2-sf-aug", aug(), note="strong augmentation, Gope source, 3 seeds", hours=0.35, wave=4)
    write("cs2-sf-adabn", adabn(), [f"{OWNER}/cs2-bin-s{s}" for s in SEEDS] + [f"{OWNER}/cs-bin-fp32-s{s}-{b}" for s in SEEDS for b in ("resnet50", "efficientnet-b0")],
          note="AdaBN, 9 pairs, cut-off beans not adapted on", hours=1.0, wave=4)
    write("cs2-sf-patchcore", v2(msk.header([{"task": "binary"}])) + msk.PATCHCORE, note="PatchCore, 4 targets", hours=0.57, wave=4)
    for s in SEEDS:
        write(f"cs2-sf-lodo-s{s}", lodo(s), note="pooled training without WS, 4 targets", hours=1.0, wave=4)
    L = pd.DataFrame(LOG)
    L.to_csv(ROOT / "kaggle/runs/cs2_kernels.csv", index=False)
    print(L.drop(columns="needs_outputs_of").to_string(index=False), "\nkernels", len(L), "est GPU h", round(L.est_gpu_h.sum(), 1))


if __name__ == "__main__":
    main()
