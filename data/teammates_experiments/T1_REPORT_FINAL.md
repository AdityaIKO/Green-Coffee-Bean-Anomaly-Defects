# Consistency Experiment — Task T1 (Final)

## T1 · USK source · seeds 1, 2, 3 · views `light_noise_bgcrop` · conditions A, C, D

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
| **A** (baseline, single view, no JSD) | `light_noise_bgcrop` | 0.9610 ± 0.0030 | 0.9504 ± 0.0073 | 0.4986 ± 0.3345 | 0.4889 ± 0.0799 | 0.6519 ± 0.1973 |
| **C** (consistency, no JSD) | `light_noise_bgcrop` | 0.9702 ± 0.0031 | 0.9563 ± 0.0040 | 0.5893 ± 0.1528 | 0.4756 ± 0.0727 | 0.8441 ± 0.0134 |
| **D** (consistency + λ=1 JSD) | `light_noise_bgcrop` | 0.9677 ± 0.0029 | 0.9549 ± 0.0065 | 0.7208 ± 0.0595 | 0.4503 ± 0.0251 | 0.8912 ± 0.0247 |

## Condition A — `light_noise_bgcrop` (baseline, single view, no JSD)

| Seed | Best epoch | Val Macro F1 | USK test | Gope test(292) | WS test(1661) | j4ck test(84) |
|---|---|---|---|---|---|---|
| 1 | 14 | 0.9641 | 0.957 | 0.1125 | 0.5319 | 0.6903 |
| 2 | 8 | 0.9581 | 0.9425 | 0.6836 | 0.5381 | 0.8271 |
| 3 | 12 | 0.9608 | 0.9516 | 0.6998 | 0.3968 | 0.4382 |
| **mean ± std** | — | **0.9610 ± 0.0030** | **0.9504 ± 0.0073** | **0.4986 ± 0.3345** | **0.4889 ± 0.0799** | **0.6519 ± 0.1973** |

## Condition C — `light_noise_bgcrop` (consistency, no JSD)

| Seed | Best epoch | Val Macro F1 | USK test | Gope test(292) | WS test(1661) | j4ck test(84) |
|---|---|---|---|---|---|---|
| 1 | 11 | 0.9732 | 0.9544 | 0.6806 | 0.5329 | 0.8518 |
| 2 | 15 | 0.9670 | 0.9536 | 0.4129 | 0.5001 | 0.8286 |
| 3 | 11 | 0.9704 | 0.9609 | 0.6743 | 0.3938 | 0.8518 |
| **mean ± std** | — | **0.9702 ± 0.0031** | **0.9563 ± 0.0040** | **0.5893 ± 0.1528** | **0.4756 ± 0.0727** | **0.8441 ± 0.0134** |

## Condition D — `light_noise_bgcrop` (consistency + λ=1 JSD)

| Seed | Best epoch | Val Macro F1 | USK test | Gope test(292) | WS test(1661) | j4ck test(84) |
|---|---|---|---|---|---|---|
| 1 | 8 | 0.9659 | 0.9485 | 0.7648 | 0.4445 | 0.899 |
| 2 | 13 | 0.9662 | 0.9615 | 0.7446 | 0.4778 | 0.8635 |
| 3 | 15 | 0.9711 | 0.9547 | 0.6531 | 0.4286 | 0.9111 |
| **mean ± std** | — | **0.9677 ± 0.0029** | **0.9549 ± 0.0065** | **0.7208 ± 0.0595** | **0.4503 ± 0.0251** | **0.8912 ± 0.0247** |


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
