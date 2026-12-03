# How to run the T1 + T2 kernels (step by step)

Smoke test passed — see `SMOKE_TEST_REPORT.md`. This file explains exactly what to do next.

There are **two ways** to run. Pick ONE. The **CLI is easier** because `kernel-metadata.json`
already sets the GPU and attaches both datasets, so you don't click anything.

---

## Option A — Kaggle CLI (recommended)

### 0. One-time setup (you already have this working)
```bash
kaggle --version            # CLI present
```
Credentials already work on your machine (`kaggle.json` / access_token in `~/.kaggle`).

### 1. Owner is already set to `timelesspursuer`
All `kaggle/runs/<slug>/kernel-metadata.json` now have:
```json
"id": "timelesspursuer/<slug>",
"title": "<slug>"
```
and keep the dataset sources on the dataset owner (`adityawahyuwijanarko/coffee-shift-*`).
No edits needed — you can push straight away.

### 2. Push + monitor each kernel (run in this order)
```bash
kaggle kernels push  -p kaggle/runs/t2_C_novj
kaggle kernels status timelesspursuer/t2_C_novj        # poll until "complete"
kaggle kernels output timelesspursuer/t2_C_novj -p ./out/t2_C_novj
```
Repeat for the remaining four folders:
```
kaggle/runs/t2_D_novj
kaggle/runs/t1_A_bgcrop
kaggle/runs/t1_C_bgcrop
kaggle/runs/t1_D_bgcrop
```

> Tip: you can push all five immediately; each is a separate kernel and they queue.
> But **watch the first one** (`t2_C_novj`) finish and check its `perturb verify ... ok=True`
> line before trusting the rest.

### 3. What "success" looks like in the log
```
split ok usk_coffee: total 8000 train 5714 val 1143 test 1143
split ok gope: total 2038 train 1457 val 289 test 292
split ok ws_green_beans: total 18223 train 13524 val 3038 test 1661
split ok j4ckdev_colombia: total 582 train 415 val 83 test 84
... epN ce ... jsd ... loss ... val F1 ...
perturb verify: rows 11430/11430 ids 1143/1143 finite True range[0,1] True types ['bright','dark','noise','original'] ok=True
done ... 
ALL DONE
```
(Condition C prints `jsd 0.0000`; Condition D prints a small positive `jsd`.)

### 4. Collect outputs (for the report)
`kaggle kernels output` (step 2) downloads:
- `metrics/<run>.json`         ← per-dataset macro-F1 / balanced-acc / test_split sizes
- `preds/<run>.csv.gz`         ← logits for USK test + all other datasets
- `preds/<run>_perturb.csv.gz` ← per-image p_defect for original/dark/bright/noise (1143×10 rows)

Put them under `results/teamruns/T1/outputs/` and `results/teamruns/T2/outputs/`.

---

## Option B — Kaggle web UI (no metadata file)

1. kaggle.com → **Create → New Notebook → Script**.
2. In the editor, **replace everything** with the contents of e.g.
   `kaggle/runs/t2_C_novj/t2_C_novj.py`.
3. Right panel → **Add Input → Datasets**, add BOTH:
   - `adityawahyuwijanarko/coffee-shift-crops`
   - `adityawahyuwijanarko/coffee-shift-splits-v2`
4. Right panel → **Settings**:
   - **Accelerator = GPU T4 x2** (or T4)
   - **Internet = On**
5. **Run All**. When it finishes, open the **Output** tab to download `metrics/` and `preds/`.
6. Repeat for the other four `.py` files.

> If you forget the `coffee-shift-splits-v2` dataset, the kernel stops early at the
> `gope_v2.csv` glob — a fast, safe failure that wastes almost no GPU.

---

## Run order & budget

| # | Slug | Condition | Seeds | Views | ETA |
|---|---|---|---|---|---|
| 1 | `t2_C_novj` | C | 1,2,3 | light_noise | ~8 min |
| 2 | `t2_D_novj` | D (λ=1) | 1,2,3 | light_noise | ~8 min |
| 3 | `t1_A_bgcrop` | A | 1,2,3 | (single view) | ~7 min |
| 4 | `t1_C_bgcrop` | C | 1,2,3 | light_noise_bgcrop | ~9 min |
| 5 | `t1_D_bgcrop` | D (λ=1) | 1,2,3 | light_noise_bgcrop | ~10 min |

**Total ≈ 2 h T4.** Make sure you have ≥3 h of Kaggle GPU quota left this week.

---

## What to send back to me

For **each** run, paste:
1. The 4 `split ok ...` lines
2. Every `epN ... ce ... jsd ... loss ... val F1 ...` line (or at least the best epoch)
3. The `perturb verify ... ok=True` line
4. `done ...` and `ALL DONE`
5. If anything errors → the full traceback

Then I'll assemble `results/teamruns/T1/REPORT.md` (new) and `results/teamruns/T2/REPORT.md`
with the real results, plus the perturbation summary (Phase 12).
