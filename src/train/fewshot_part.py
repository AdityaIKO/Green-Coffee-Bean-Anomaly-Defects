# ---------- few-shot adaptation (RQ2); appended to the shared header by src/train/make_fewshot_kernel.py ----------
# For each source model (checkpoint from the training kernels) and each other dataset of the task:
#   k = 0: the source model as is; k = 10, 25, 50, 100, 200 labelled target beans per class drawn from the
#   target train+val splits (nested draws: the first k of one random order per class, seed-specific, identical
#   for every backbone), full fine-tune from the source model, fixed step budget, no target validation.
# Scored on the target test split, on the classes shared by source and target (fine task), argmax over shared
# classes only. Writes metrics/<run>.json and preds/<run>.csv.gz.
import hashlib

KS = __KS__
CKPT_GLOB = "/kaggle/input/**/ckpt/{task}__{src}__{bb}__s{seed}.pt"
FS_EPOCHS, FS_MIN_STEPS = 30, 100


def draw(ds, task, classes, seed):
    D, y = DATA[ds], labels(ds, task)
    h = int(hashlib.md5(f"{ds}|{task}|{seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    order = {}
    for c in classes:
        pool = np.where(np.isin(D["split"], ["train", "val"]) & (y == c))[0]
        order[c] = rng.permutation(pool)
    return order


def build(bb, k_out):
    mid, lr = BACKBONES[bb]
    kw = {"img_size": SIZE} if "dinov2" in mid else {}
    m = timm.create_model(mid, pretrained=False, num_classes=k_out, **kw)
    return m, lr, mid


def scores(lg, yt, shared_idx, binary):
    sub = lg[:, shared_idx]
    p = np.array(shared_idx)[sub.argmax(1)]
    out = {"n_test": int(len(yt)), "bal_acc": round(bal_acc(yt, p), 4),
           "macro_f1": round(macro_f1(yt, p, max(shared_idx) + 1), 4)}
    if binary:
        s = lg[:, 1] - lg[:, 0]
        n1, n0 = (yt == 1).sum(), (yt == 0).sum()
        if n1 and n0:
            r = np.argsort(np.argsort(s)) + 1
            out["auroc"] = round(float((r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)
    return out


def fewshot(spec):
    bb, task, seed = spec["backbone"], spec["task"], spec["seed"]
    for src in TASKS[task]:
        cks = glob.glob(CKPT_GLOB.format(task=task, src=src, bb=bb, seed=seed), recursive=True)
        if len(cks) != 1:
            print("checkpoint not found or ambiguous:", src, bb, seed, cks, flush=True)
            continue
        state = {kk: v.float() for kk, v in torch.load(cks[0], map_location="cpu").items()}
        ys = labels(src, task)
        src_classes = [0, 1] if task == "binary" else sorted({int(c) for c in ys[(DATA[src]["split"] == "train") & (ys >= 0)]})
        k_out = len(src_classes)
        for tgt in TASKS[task]:
            if tgt == src:
                continue
            Dt, yt_all = DATA[tgt], labels(tgt, task)
            tgt_classes = sorted({int(c) for c in yt_all[yt_all >= 0]})
            shared = [c for c in src_classes if c in tgt_classes]
            if len(shared) < 2:
                print("skip", src, tgt, "shared classes", shared, flush=True)
                continue
            shared_idx = [src_classes.index(c) for c in shared]
            te = np.where((Dt["split"] == "test") & np.isin(yt_all, shared))[0]
            yte = np.array([src_classes.index(int(c)) for c in yt_all[te]])
            order = draw(tgt, task, shared, seed)
            for k in KS:
                name = f"fs__{task}__{src}__{tgt}__{bb}__k{k}__s{seed}"
                t0 = time.time()
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                m, lr, mid = build(bb, k_out)
                m.load_state_dict(state)
                m = m.to(dev).to(memory_format=torch.channels_last)
                mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
                std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
                n_lab = 0
                if k > 0:
                    tr = np.concatenate([order[c][:k] for c in shared])
                    n_lab = len(tr)
                    ytr = {int(i): src_classes.index(int(yt_all[i])) for i in tr}
                    bs = min(BS, n_lab)
                    steps = max(FS_MIN_STEPS, math.ceil(n_lab / bs) * FS_EPOCHS)
                    head = set(id(p) for p in m.get_classifier().parameters())
                    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in head], "lr": lr},
                                             {"params": [p for p in m.parameters() if id(p) in head], "lr": lr * 10}],
                                            weight_decay=WD)
                    warm = max(1, steps // 10)
                    sched = torch.optim.lr_scheduler.LambdaLR(
                        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
                    cnt = np.bincount([ytr[int(i)] for i in tr], minlength=k_out).astype(float)
                    wts = torch.tensor(np.where(cnt > 0, cnt.sum() / (len(shared) * np.maximum(cnt, 1)), 0.0),
                                       dtype=torch.float32, device=dev)
                    scaler = torch.amp.GradScaler("cuda")
                    g = torch.Generator().manual_seed(seed)
                    m.train()
                    s = 0
                    while s < steps:
                        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
                        for i in range(0, len(perm) - bs + 1, bs):
                            j = perm[i:i + bs]
                            x = Dt["X"][j].to(dev, non_blocking=True).float().div_(255)
                            x = (augment(x) - mean) / std
                            yy = torch.tensor([ytr[int(q)] for q in j], device=dev)
                            with torch.autocast("cuda", dtype=torch.float16):
                                loss = F.cross_entropy(m(x.contiguous(memory_format=torch.channels_last)), yy, weight=wts)
                            opt.zero_grad(set_to_none=True)
                            scaler.scale(loss).backward()
                            scaler.step(opt)
                            scaler.update()
                            sched.step()
                            s += 1
                            if s >= steps:
                                break
                lg = predict(m, tgt, te, mean, std)
                res = {"run": name, "backbone": bb, "task": task, "source": src, "target": tgt, "k": k, "seed": seed,
                       "n_labelled": n_lab, "shared_classes": [FINE[c] for c in shared] if task == "fine" else ["normal", "defect"],
                       "secs": round(time.time() - t0, 1), **scores(lg, yte, shared_idx, task == "binary")}
                os.makedirs(f"{OUT}/metrics", exist_ok=True)
                os.makedirs(f"{OUT}/preds", exist_ok=True)
                json.dump(res, open(f"{OUT}/metrics/{name}.json", "w"))
                with gzip.open(f"{OUT}/preds/{name}.csv.gz", "wt", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["crop_id", "y"] + [f"logit_{c}" for c in range(k_out)])
                    for i, yy, row in zip(te, yte, lg):
                        w.writerow([Dt["ids"][i], int(yy)] + [f"{v:.4f}" for v in row])
                print(name, res["bal_acc"], res.get("auroc", ""), f"{res['secs']:.0f}s", flush=True)
                del m
                torch.cuda.empty_cache()


for spec in RUNS:
    fewshot(spec)
print("ALL DONE", flush=True)
