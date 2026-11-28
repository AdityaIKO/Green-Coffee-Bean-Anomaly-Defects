"""Kaggle kernels for the shift-fix experiments (results/shift_fixes/PLAN.md), built from train_template.py.

Usage: python src/train/make_shift_kernels.py
Writes kaggle/runs/<slug>/ for:
  cs-sf-smoke         pipeline check of the pooled and strong-augmentation code (one step each)
  cs-sf-adabn         E3: AdaBN for the fp32 ResNet-50 / EfficientNet-B0 checkpoints (no weight updates)
  cs-sf-patchcore     E4: PatchCore on normal target train beans (WideResNet-50 and DINOv2-B patch features)
  cs-sf-lodo-s{1,2,3} E5: leave-one-dataset-out pooled training, fine-tuned DINOv2-B
  cs-sf-aug-s{1,2,3}  E6b: fine-tuned DINOv2-B with stronger augmentation, 4 single sources
Target data rules: AdaBN and PatchCore read only the target train split (unlabelled images; normal beans for
PatchCore); the target test split is only scored. Pooled training uses the train and val splits of the 3 other
datasets and never the held-out one.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OWNER = "adityawahyuwijanarko"
BIN = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
TPL = (ROOT / "src/train/train_template.py").read_text()
MASK = (ROOT / "src/prep/bean_mask.py").read_text().split('"""', 2)[2].strip()


def base(runs, variant="none", smoke=False):
    s = TPL.replace("__RUNS__", json.dumps(runs)).replace("__SMOKE__", str(bool(smoke)))
    return s.replace("__VARIANT__", json.dumps(variant)).replace("__BEAN_MASK__", MASK)


def header(runs):
    """Template up to the training code: imports, data in RAM, augmentation, predict()."""
    s = base(runs)
    return s[:s.index("# ---------- one run ----------")]


def write(slug, code, kernel_sources=()):
    d = ROOT / "kaggle/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.py").write_text(code)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/coffee-shift-crops"],
        "competition_sources": [], "kernel_sources": list(kernel_sources)}, indent=2))
    print("wrote", d)


# ------------------------------------------------------------------ E5: pooled leave-one-dataset-out
POOL_CODE = '''
POOLS = __POOLS__  # pseudo-source name -> the 3 datasets whose train and val splits are pooled


def build_pool(name):
    """Concatenate the train and val splits of the pooled datasets (the held-out dataset is never read)."""
    parts = POOLS[name]
    sel = [np.where(np.isin(DATA[p]["split"], ["train", "val"]))[0] for p in parts]
    DATA[name] = {"X": torch.cat([DATA[p]["X"][i] for p, i in zip(parts, sel)]),
                  "ids": sum([[DATA[p]["ids"][j] for j in i] for p, i in zip(parts, sel)], []),
                  "split": np.concatenate([DATA[p]["split"][i] for p, i in zip(parts, sel)]),
                  "binary": np.concatenate([DATA[p]["binary"][i] for p, i in zip(parts, sel)]),
                  "fine": np.concatenate([DATA[p]["fine"][i] for p, i in zip(parts, sel)])}
    print(f"pool {name}: {len(DATA[name]['ids'])} crops from {parts}", flush=True)


'''

# ------------------------------------------------------------------ E6b: stronger augmentation
AUG_CODE = '''

def strong_aug(x):
    """E6b, on top of augment(): colour (saturation 0.7-1.3, per-channel gain 0.9-1.1), brightness 0.7-1.3,
    Gaussian blur (sigma 0-1.5, half the batch), downscaling to a 27-56 px bean (30% of batches)."""
    n = x.shape[0]
    g = x.mean(1, keepdim=True)
    sat = 0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=x.device)
    x = g + (x - g) * sat
    x = x * (0.9 + 0.2 * torch.rand(n, 3, 1, 1, device=x.device))
    x = x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=x.device))
    sigma = random.uniform(0.0, 1.5)
    if sigma > 0.1:
        r = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
        k1 = torch.exp(-r ** 2 / (2 * sigma ** 2))
        k1 = k1 / k1.sum()
        k2 = (k1[:, None] * k1[None, :]).expand(3, 1, 7, 7)
        half = torch.rand(n, device=x.device) < 0.5
        if half.any():
            x[half] = F.conv2d(F.pad(x[half], (3, 3, 3, 3), mode="replicate"), k2, groups=3)
    if random.random() < 0.3:
        x = degrade_batch(x, random.uniform(27, 56))
    return x.clamp(0, 1)
'''


def lodo_code(seed, smoke=False):
    runs = [{"backbone": "dinov2_b14", "task": "binary", "source": f"lodo-{t}", "seed": seed} for t in BIN]
    pools = {f"lodo-{t}": [d for d in BIN if d != t] for t in BIN}
    s = base(runs, smoke=smoke)
    s = s.replace("# ---------- one run ----------", POOL_CODE.replace("__POOLS__", json.dumps(pools))
                  + "# ---------- one run ----------")
    # data loading reads only the 4 real datasets (pseudo-sources are built per run)
    s = s.replace('needed = sorted({d for r in RUNS for d in TASKS[r["task"]]})',
                  'needed = sorted({d for r in RUNS for d in TASKS[r["task"]]})  # pooled runs: built later')
    s = s.replace('    seed = spec["seed"]\n', '    seed = spec["seed"]\n    if spec["source"] in POOLS:\n'
                  '        build_pool(spec["source"])\n', 1)
    own = 'POOLS.get(src, [src])'
    s = s.replace('idx = np.where(Dd["split"] == "test")[0] if ds == src else np.arange(len(Dd["ids"]))',
                  f'idx = np.where(Dd["split"] == "test")[0] if ds in {own} else np.arange(len(Dd["ids"]))')
    s = s.replace('"role": "in_dataset_test" if ds == src else "cross_all"',
                  f'"role": "in_dataset_test" if ds in {own} else "cross_all"')
    s = s.replace('                if ds != src:  # same numbers', f'                if ds not in {own}:  # same numbers')
    s = s.replace("    del m, opt, best_state\n", "    del m, opt, best_state\n    DATA.pop(src, None) if src in POOLS else None\n")
    s = s.replace("torch.save({kk: (v.half()", "0 and torch.save({kk: (v.half()")  # no checkpoints: predictions are enough
    for a in ('if ds in POOLS.get(src, [src]) else np.arange', 'build_pool(spec["source"])', 'if ds not in POOLS.get'):
        assert a in s, a
    return s


def aug_code(seed, smoke=False):
    runs = [{"backbone": "dinov2_b14", "task": "binary", "source": t, "seed": seed} for t in BIN]
    s = base(runs, variant="strongaug", smoke=smoke)
    s = s.replace("\n\ndef batches(", AUG_CODE + "\n\ndef batches(")
    s = s.replace("            x = augment(x)\n", "            x = augment(x)\n            if VARIANT == \"strongaug\":\n"
                  "                x = strong_aug(x)\n")
    s = s.replace("torch.save({kk: (v.half()", "0 and torch.save({kk: (v.half()")
    assert "x = strong_aug(x)" in s
    return s


# ------------------------------------------------------------------ E3: AdaBN
ADABN = '''
# ---------- E3: AdaBN (inference only) ----------
import re
import torch.nn as nn

CK = sorted(p for p in glob.glob("/kaggle/input/**/ckpt/binary__*.pt", recursive=True) if "/._" not in p)
CK = [p for p in CK if re.search(r"__(resnet50|efficientnet_b0)__s\\d\\.pt$", p)]
print(len(CK), "checkpoints", flush=True)
assert len(CK) == 24, CK


def predict32(m, ds, idx, mean, std):
    m.eval()
    out = []
    with torch.no_grad():
        for _, x in batches(DATA[ds]["X"], idx, mean, std, False):
            out.append(m(x).float().cpu())
    return torch.cat(out).numpy()


os.makedirs(f"{OUT}/preds", exist_ok=True)
for p in CK:
    src, bb, seed = re.match(r".*/binary__(.+?)__(.+?)__s(\\d)\\.pt$", p).groups()
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(p, map_location="cpu").items()}
    mid = BACKBONES[bb][0]
    for tgt in TASKS["binary"]:
        if tgt == src:
            continue
        name = f"adabn__binary__{src}__{tgt}__{bb}__s{seed}"
        m = timm.create_model(mid, pretrained=False, num_classes=2).to(dev)
        m.load_state_dict(state)
        mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
        D = DATA[tgt]
        allidx = np.arange(len(D["ids"]))
        base_lg = predict32(m, tgt, allidx, mean, std)
        # AdaBN: running statistics from the unlabelled target train split, cumulative average, no weight update
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.reset_running_stats()
                mod.momentum = None
        m.eval()
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.train()
        tr = np.where(D["split"] == "train")[0]
        with torch.no_grad():
            for _, x in batches(D["X"], tr, mean, std, False):
                m(x)
        lg = predict32(m, tgt, allidx, mean, std)
        with gzip.open(f"{OUT}/preds/{name}.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["crop_id", "dataset", "split", "y", "logit_0", "logit_1", "base_logit_0", "base_logit_1"])
            for i in allidx:
                w.writerow([D["ids"][i], tgt, D["split"][i], int(D["binary"][i])] + [f"{v:.4f}" for v in lg[i]]
                           + [f"{v:.4f}" for v in base_lg[i]])
        te = D["split"] == "test"
        print("done", name, "test bal acc base", round(bal_acc(D["binary"][te], base_lg[te].argmax(1)), 4),
              "adabn", round(bal_acc(D["binary"][te], lg[te].argmax(1)), 4), flush=True)
        del m
        torch.cuda.empty_cache()
print("ALL DONE", flush=True)
'''

# ------------------------------------------------------------------ E4: PatchCore
PATCHCORE = '''
# ---------- E4: PatchCore on normal target train beans ----------
import hashlib

NS, HELD, DRAWS = (25, 50, 100, 200), 50, (1, 2, 3)


class WRN:
    def __init__(self):
        self.m = timm.create_model("wide_resnet50_2.tv_in1k", pretrained=True, features_only=True,
                                   out_indices=(2, 3)).to(dev).eval()
        self.mean, self.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __call__(self, x):
        f2, f3 = self.m(x)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)
        return f.flatten(2).transpose(1, 2)  # B x P x C


class DINO:
    def __init__(self):
        self.m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                                   img_size=SIZE).to(dev).eval()
        self.mean, self.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __call__(self, x):
        t = self.m.forward_features(x)
        return t[:, self.m.num_prefix_tokens:]


def feats(net, ds, idx):
    mean = torch.tensor(net.mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(net.std, device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _, x in batches(DATA[ds]["X"], idx, mean, std, False):
            out.append(net(x).half())
    return out  # list of batches on the GPU


def score(net, ds, idx, bank, per_img, ns):
    """Image score = max over patches of the distance to the nearest bank patch, for each nested bank size."""
    mean = torch.tensor(net.mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(net.std, device=dev).view(1, 3, 1, 1)
    res = {n: [] for n in ns}
    chunk = 25 * per_img
    with torch.no_grad():
        for _, x in batches(DATA[ds]["X"], idx, mean, std, False):
            with torch.autocast("cuda", dtype=torch.float16):
                q = net(x).half()
            B, P, C = q.shape
            qf = q.reshape(-1, C).float()
            best = torch.full((qf.shape[0],), float("inf"), device=dev)
            done = 0
            for n in ns:
                stop = n * per_img
                while done < stop:
                    b = bank[done:min(done + chunk, stop)].float()
                    for r in range(0, qf.shape[0], 16384):  # query chunks keep the distance matrix near 1 GB
                        best[r:r + 16384] = torch.minimum(best[r:r + 16384], torch.cdist(qf[r:r + 16384], b).min(1).values)
                    done += b.shape[0]
                res[n].append(best.view(B, P).max(1).values.cpu())
    return {n: torch.cat(v).numpy() for n, v in res.items()}


rows = []
for name, Net in (("wrn50", WRN), ("dinov2_b14", DINO)):
    net = Net()
    for tgt in TASKS["binary"]:
        D = DATA[tgt]
        normals = np.where((D["split"] == "train") & (D["binary"] == 0))[0]
        test = np.where(D["split"] == "test")[0]
        for draw in DRAWS:
            h = int(hashlib.md5(f"{tgt}|patchcore|{draw}".encode()).hexdigest()[:8], 16)
            perm = np.random.default_rng(h).permutation(normals)
            held, pool = perm[:HELD], perm[HELD:]
            ns = [n for n in NS if n <= len(pool)] + ([len(pool)] if len(pool) < max(NS) else [])
            nmax = max(ns)
            fb = torch.cat(feats(net, tgt, pool[:nmax]))  # nmax x P x C
            per_img = fb.shape[1]
            bank = fb.reshape(-1, fb.shape[2])
            for role, idx in (("held_normal", held), ("test", test)):
                sc = score(net, tgt, idx, bank, per_img, ns)
                for n in ns:
                    for i, v in zip(idx, sc[n]):
                        rows.append([name, tgt, draw, n, role, D["ids"][i], int(D["binary"][i]), f"{v:.5f}"])
            print("done", name, tgt, "draw", draw, "banks", ns, flush=True)
            del fb, bank
            torch.cuda.empty_cache()
    del net
    torch.cuda.empty_cache()
os.makedirs(f"{OUT}/preds", exist_ok=True)
with gzip.open(f"{OUT}/preds/patchcore_scores.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["features", "target", "draw", "n_bank", "role", "crop_id", "y", "score"])
    w.writerows(rows)
print("ALL DONE", flush=True)
'''


def main():
    runs = [{"task": "binary"}]
    write("cs-sf-adabn", header(runs) + ADABN,
          [f"{OWNER}/cs-bin-fp32-s{s}-{b}" for s in (1, 2, 3) for b in ("resnet50", "efficientnet-b0")])
    write("cs-sf-patchcore", header(runs) + PATCHCORE)
    for s in (1, 2, 3):
        write(f"cs-sf-lodo-s{s}", lodo_code(s))
        write(f"cs-sf-aug-s{s}", aug_code(s))
    # smoke: one pooled run and one strong-augmentation run, one epoch of a few steps
    lo, au = lodo_code(1, smoke=True), aug_code(1, smoke=True)
    lo = lo.replace('"source": "lodo-gope"', '"source": "lodo-gope"', 1)
    smoke = lo.replace('for spec in RUNS:\n    run(spec)', 'for spec in RUNS[:1]:\n    run(spec)')
    write("cs-sf-smoke-lodo", smoke)
    write("cs-sf-smoke-aug", au.replace('for spec in RUNS:\n    run(spec)', 'for spec in RUNS[3:4]:\n    run(spec)'))


if __name__ == "__main__":
    main()
