# T1 + T2 Smoke Test Report

**Purpose:** verify the corrected consistency pipeline end-to-end on Kaggle before spending GPU on the full T1/T2 runs.
**Status:** ✅ **PASSED (all 3 smoke kernels)** — cleared for the full runs.
**Date run:** 2026-12-02 · **Platform:** Kaggle · **GPU:** Tesla T4 · torch 2.11.0+cu130 · timm 1.0.30
**Branch:** `exp/consistency-code`
**Datasets mounted:** `adityawahyuwijanarko/coffee-shift-crops`, `adityawahyuwijanarko/coffee-shift-splits-v2`
**Kernel folders:** `kaggle/runs/smoke_t2_D/`, `kaggle/runs/smoke_t1_D/`, `kaggle/runs/smoke_t2_C/`
(all `SMOKE=True` → 1 epoch, 224 crops/dataset, `PERTURB=False`)

---

## 1. What this smoke test proves

It exercises the corrected training pipeline (macro-F1 early stop, correct JSD, single-view A,
`--sources` guard, split assertions) on a tiny subset. Accuracy numbers are meaningless at this
size; the point is **pipeline correctness**.

| Check | Expected | Result |
|---|---|---|
| Both datasets mounted | crops + splits-v2 | ✅ `jpgs 37766` |
| USK split counts | 8000 / 5714 / 1143 / 1143 | ✅ exact |
| Gope v2 | total 2038, test 292 | ✅ exact |
| WS v2 | total 18223, test 1661 | ✅ exact |
| j4ckdev | 582 / 415 / 83 / 84 | ✅ exact |
| D loss = CE + λ·JSD | loss ≈ ce + 1·jsd | ✅ T2 D & T1 D |
| D JSD finite & positive | 0 < jsd ≪ 1 | ✅ 0.0005 (T2) / 0.0006 (T1) |
| **C does NOT compute JSD** | jsd = 0 | ✅ `jsd 0.0000` |
| Separate CE / JSD / total logging | 3 columns | ✅ |
| Early stop = Macro F1 | header `val F1` | ✅ (not balanced accuracy) |
| bgcrop 4-view path (`bean_mask`) | runs, no crash | ✅ T1 D (10 s) |
| Eval on 4 datasets, WS eval-only | no WS training | ✅ |
| `ALL DONE` | all kernels finish | ✅ ×3 |

---

## 2. Smoke T2 D (light_noise, λ=1, JSD active) — ✅ PASS

```
torch 2.11.0+cu130 timm 1.0.30 cuda: True
dataset roots .../coffee-shift-crops .../coffee-shift-splits-v2 | jpgs 37766
split ok usk_coffee: total 8000 train 5714 val 1143 test 1143
split ok gope: total 2038 train 1457 val 289 test 292
split ok ws_green_beans: total 18223 train 13524 val 3038 test 1661
split ok j4ckdev_colombia: total 582 train 415 val 83 test 84
loaded usk_coffee: 224 crops, 0.03 GB
...
consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise ep1 ce 0.633 jsd 0.0005 loss 0.634 val F1 1.0000 (8 s)
done consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise {"usk_coffee": [0.4336, 0.5], "gope": [1.0, 1.0], "ws_green_beans": [0.3672, 0.5], "j4ckdev_colombia": [0.4667, 0.5]}
ALL DONE
```
Loss decomposition: **0.634 = ce 0.633 + 1 × jsd 0.0005** → correct.

---

## 3. Smoke T1 D (light_noise_bgcrop, λ=1, JSD active, 4 views) — ✅ PASS

```
split ok usk_coffee: total 8000 train 5714 val 1143 test 1143
split ok gope: total 2038 train 1457 val 289 test 292
split ok ws_green_beans: total 18223 train 13524 val 3038 test 1661
split ok j4ckdev_colombia: total 582 train 415 val 83 test 84
...
consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise_bgcrop ep1 ce 0.633 jsd 0.0006 loss 0.633 val F1 1.0000 (10 s)
done ... {"usk_coffee": [0.4336, 0.5], "gope": [1.0, 1.0], "ws_green_beans": [0.3672, 0.5], "j4ckdev_colombia": [0.4667, 0.5]}
ALL DONE
```
4-view path (incl. background crop via Otsu bean mask) runs; JSD slightly higher than the 3-view case,
consistent with a 4-view JSD. **0.633 ≈ ce 0.633 + 1 × jsd 0.0006**.

---

## 4. Smoke T2 C (light_noise, NO JSD) — ✅ PASS

```
split ok usk_coffee: total 8000 train 5714 val 1143 test 1143
split ok gope: total 2038 train 1457 val 289 test 292
split ok ws_green_beans: total 18223 train 13524 val 3038 test 1661
split ok j4ckdev_colombia: total 582 train 415 val 83 test 84
...
consistency_C__resnet50__s1__l1.0__lr2e-04__vlight_noise ep1 ce 0.633 jsd 0.0000 loss 0.633 val F1 1.0000 (6 s)
done ... {"usk_coffee": [0.4336, 0.5], "gope": [1.0, 1.0], "ws_green_beans": [0.3672, 0.5], "j4ckdev_colombia": [0.4667, 0.5]}
ALL DONE
```
**jsd exactly 0.0000, loss = ce** → Condition C does not add JSD. This is the key contrast against D.

> Identical eval numbers across all three (e.g. usk `[0.4336, 0.5]`) are expected for a 1-epoch,
> 224-crop smoke subset and are **not** a bug; real metrics come from the full runs.

---

## 5. Not yet exercised on GPU

- **Perturbation export** (`PERTURB=False` in smoke). The first full run must show:
  `perturb verify: rows 11430/11430 ids 1143/1143 finite True range[0,1] True types ['bright','dark','noise','original'] ok=True`
- **Full-length training** (15 epochs, full 5714-train split, macro-F1 patience 3).

---

## 6. Recommendation

✅ **GO for the full runs.** Launch order (T2 first, then T1):

1. `kaggle/runs/t2_C_novj` — C, seeds 1,2,3, `light_noise`
2. `kaggle/runs/t2_D_novj` — D, seeds 1,2,3, λ=1, `light_noise`
3. `kaggle/runs/t1_A_bgcrop` — A baseline, seeds 1,2,3 (single view)
4. `kaggle/runs/t1_C_bgcrop` — C, seeds 1,2,3, `light_noise_bgcrop`
5. `kaggle/runs/t1_D_bgcrop` — D, seeds 1,2,3, λ=1, `light_noise_bgcrop`

15 runs × ~8 min ≈ **~2 h T4** (+ ~0.5 h smoke already used). See `results/teamruns/HOW_TO_RUN.md`
for the exact Kaggle steps.
