# Consistency Experiment — Task T2

## T2 · USK source · seeds 1, 2, 3 · views `light_noise` · conditions C, D

**Dataset sources:** `adityawahyuwijanarko/coffee-shift-crops` (USK, j4ckdev) + `adityawahyuwijanarko/coffee-shift-splits-v2` (Gope v2, WS v2).
**Training source:** `usk_coffee` only. **WS is never a training source** (evaluation target only).
**Binary labels:** `binary` column · 0 = normal, 1 = defect. Membership from the CSV `split` column only, never filenames.
**Split assertions (enforced at kernel startup):** USK 8000 (train 5714 / val 1143 / test 1143) · j4ckdev 582 (415/83/84) · Gope v2 2038 (test 292) · WS v2 18223 (test 1661).

**Model:** ResNet-50 (`resnet50.a1_in1k`), ImageNet-pretrained, 224 px, batch 32, AdamW (head lr 10×), weight decay 0.05,
AMP fp16 with fp32 fallback, max 15 epochs. **Learning rate 2e-4.** **λ = 1** (Condition D).

**Early stopping:** source **validation Macro F1**, patience 3 — *not* balanced accuracy. Test splits are never used for model selection.

**Loss:** A = single-view CE. C = mean CE over views, no JSD. D = mean CE + λ·JSD,
where JSD = (1/V) Σᵥ KL(pᵥ ‖ pₘ), pₘ = meanᵥ pᵥ, using log(clamp(p, 1e-7, 1)), per-image then averaged over the batch.
**Evaluation predictions use the original (unperturbed) image only.**


## Summary (mean ± std over 3 seeds)

| Condition | Views | Val Macro F1 | USK test | Gope test(292) | WS test(1661) | j4ck test(84) |
|---|---|---|---|---|---|---|
| **C** (consistency, no JSD) | `light_noise` | 0.9651 ± 0.0038 | 0.9571 ± 0.0012 | 0.5149 ± 0.3576 | 0.5448 ± 0.0464 | 0.7253 ± 0.0686 |
| **D** (consistency + λ=1 JSD) | `light_noise` | 0.9700 ± 0.0041 | 0.9560 ± 0.0062 | 0.7223 ± 0.0850 | 0.5779 ± 0.0725 | 0.7875 ± 0.1013 |

## Condition C — `light_noise` (consistency, no JSD)

| Seed | Best epoch | Val Macro F1 | USK test | Gope test(292) | WS test(1661) | j4ck test(84) |
|---|---|---|---|---|---|---|
| 1 | 11 | 0.9634 | 0.9585 | 0.7964 | 0.5944 | 0.6463 |
| 2 | 12 | 0.9695 | 0.9565 | 0.1125 | 0.5025 | 0.7597 |
| 3 | 15 | 0.9624 | 0.9563 | 0.6357 | 0.5374 | 0.7699 |
| **mean ± std** | — | **0.9651 ± 0.0038** | **0.9571 ± 0.0012** | **0.5149 ± 0.3576** | **0.5448 ± 0.0464** | **0.7253 ± 0.0686** |

## Condition D — `light_noise` (consistency + λ=1 JSD)

| Seed | Best epoch | Val Macro F1 | USK test | Gope test(292) | WS test(1661) | j4ck test(84) |
|---|---|---|---|---|---|---|
| 1 | 15 | 0.9746 | 0.9596 | 0.8128 | 0.6574 | 0.8518 |
| 2 | 12 | 0.9669 | 0.9595 | 0.6442 | 0.5606 | 0.8401 |
| 3 | 9 | 0.9684 | 0.9488 | 0.7098 | 0.5156 | 0.6707 |
| **mean ± std** | — | **0.9700 ± 0.0041** | **0.9560 ± 0.0062** | **0.7223 ± 0.0850** | **0.5779 ± 0.0725** | **0.7875 ± 0.1013** |


---

## Provenance and decisions

- **Pilot (already completed, not repeated):** λ ∈ {1, 6, 12} × lr ∈ {2e-4, 1e-4} were swept earlier on the USK
  **validation** split only. The grid was **not** rerun for these final runs.
- **λ = 1 selected** using **`light_noise_bgcrop`** views; **the same λ = 1 is reused** for T2 with **`light_noise`** views.
- **Perturbation evaluation was enabled** for every final run (USK test split, 1143 crops): original + dark
  0.8/0.6/0.4, bright 1.2/1.4/1.6, Gaussian noise σ 0.02/0.05/0.10 (fixed noise seed 0). See
  `results/teamruns/PERTURBATION_SUMMARY.md`.
- No results below are fabricated; every number is read from the run `metrics/*.json` on disk.

## Known limitations

- **Single backbone** (ResNet-50) — no backbone sweep in these final runs.
- **Seed-level cross-dataset instability**: an occasional seed collapses on a cross-dataset target (binary Macro F1 ≈ chance,
  e.g. ~0.11 on Gope where "always defect" is 88% of the data). This inflates the std and is reported in the per-seed tables.
- **Gope/WS are heavily imbalanced**; Macro F1 and balanced accuracy differ substantially on those targets.
