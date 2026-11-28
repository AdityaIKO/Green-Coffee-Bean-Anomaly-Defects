# Plan and GPU budget: fixes for false alarms on new datasets

Written 2026-11-28, before any training. Estimates use the measured Kaggle T4 run times in this project
(results/runs/*/…log: one seed of fine-tuned DINOv2-B over the 4 binary sources took 0.81 to 0.93 h; one
seed of ResNet-50 0.39 h; docs/compute.md for throughput). Every estimate below includes a 1.3 safety factor.

| Exp. | What runs | Where | Estimate (GPU h) |
|---|---|---|---|
| E1 | Normal-only thresholds on saved scores | laptop CPU | 0 |
| E2 | Feature centring / standardisation of saved frozen embeddings, probes refit exactly as in the paper | laptop CPU | 0 |
| E3 | AdaBN: 24 CNN checkpoints (ResNet-50, EfficientNet-B0 x 3 seeds x 4 sources) x 3 targets; BN statistics from the target train split, then predict every target crop in fp32 | Kaggle T4, 1 kernel | 0.5 |
| E4 | PatchCore (WideResNet-50 and DINOv2-B patch features) per target: banks of n = 25, 50, 100, 200 normal train beans x 3 draws, scored on held-out normal train beans and the test split | Kaggle T4, 1 kernel | 0.6 |
| E5 | Leave-one-dataset-out pooled training, fine-tuned DINOv2-B: 4 held-out targets x 3 seeds (each run trains on 3 datasets, about 3x a single-source run: 3 x 0.9 h per seed) | Kaggle T4, 3 kernels | 10.5 |
| E5 | Pooled frozen DINOv2-B + linear head | laptop CPU (saved embeddings) | 0 |
| E6a | Bean-only images, fine-tuned DINOv2-B, 12 pairs x 3 seeds | already run as the "masked" factor test (results/runs/cs-fac-masked-*); scored here | 0 |
| E6b | Stronger augmentation (colour, brightness, blur, downscaling), fine-tuned DINOv2-B, 4 sources x 3 seeds | Kaggle T4, 3 kernels | 3.5 |
| **Total** | | | **15.1** |

15.1 h is below the 20 h limit, so the plan goes ahead. If a kernel fails or the weekly Kaggle quota runs out,
that experiment is skipped and recorded in REPORT.md.

Known limits fixed before running:
- Few-shot models (k = 25) were scored only on the target test split and their checkpoints were not kept, so E1
  cannot set their threshold on target train-split normals without retraining. E1 is reported for them only at
  the default threshold (k = 10, 25, 50, 200), as the brief also asks.
- Normal train-split beans: Gope 179, j4ckdev 139. Draws of n = 200 use all of them for those targets (marked).
- Normal test-split beans: Gope 37, j4ckdev 28. False-reject rates on those test splits move in steps of 2.7 and
  3.6 points, so "defect recall at 5% false reject" is coarse there.
