# Consistency Experiment Report (Task T1)

## Chosen Configuration
- **Backbone**: ResNet-50
- **Source**: USK (Aditya Wahyuwijanarko coffee-shift-crops)
- **Seed**: 1
- **Condition**: D (C + λ·JS divergence)
- **Lambda (λ)**: **1** (frozen)
- **Learning Rate (lr)**: **2e-4** (frozen)
- **Views**: light_noise_bgcrop (original, light, noise, bgcrop)
- **Epochs**: 15 (max), Patience: 3 on USK validation balanced accuracy
- **Precision**: fp32 validation, fp16 training (AMP)

## Pilot Grid Search Results

All runs: ResNet-50, USK source, seed 1, 15 epochs max, patience 3, `light_noise_bgcrop` views.

| Run | Condition | λ | lr | Best USK Val BA | Epoch | Train Time |
|-----|-----------|---|----|-----------------|-------|------------|
| **pilot_D_l1_lr2e-4** | **D** | **1** | **2e-4** | **0.9778** | 15 | ~28.5 min |
| pilot_C_lr2e-4 | C | 1 | 2e-4 | 0.9656 | 10 | ~20.5 min |
| pilot_D_l6_lr2e-4 | D | 6 | 2e-4 | 0.9685 | 15 | ~29.3 min |
| pilot_D_l1_lr1e-4 | D | 1 | 1e-4 | 0.9662 | 7 | ~14.2 min |
| pilot_C_lr1e-4 | C | 1 | 1e-4 | 0.9510 | 4 | ~8.4 min |
| pilot_D_l12_lr2e-4 | D | 12 | 2e-4 | 0.9487 | 4 | ~8.2 min |
| pilot_D_l6_lr1e-4 | D | 6 | 1e-4 | 0.9487 | 4 | ~8.0 min |
| pilot_D_l12_lr1e-4 | D | 12 | 1e-4 | 0.9400 | 4 | ~8.1 min |

**Winner**: Condition D, λ=1, lr=2e-4 (USK Val BA = **0.9778**)
- Beats best C (λ=1, lr=2e-4) by **+1.22pp** balanced accuracy
- Beats best D at lr=1e-4 by **+1.16pp**

## Cross-Dataset Evaluation (Winner: D, λ=1, lr=2e-4)

| Dataset | Role | n | Macro F1 | Balanced Acc | Accuracy |
|---------|------|---|----------|--------------|----------|
| usk_coffee | in_dataset_test | 1600 | 0.9536 | 0.9568 | 0.9550 |
| gope | cross_all | 2038 | 0.6433 | 0.8379 | 0.8035 |
| gope | test_split | 408 | 0.6880 | 0.8720 | 0.8358 |
| ws_green_beans | cross_all | 18223 | 0.4276 | 0.4791 | 0.4710 |
| ws_green_beans | test_split | 3645 | 0.4421 | 0.5012 | 0.4930 |
| j4ckdev_colombia | cross_all | 582 | 0.8725 | 0.9083 | 0.8952 |
| j4ckdev_colombia | test_split | 117 | 0.8846 | 0.9145 | 0.9060 |

## Perturbation Evaluation (Winner)

USK test split (1600 images) predictions under fixed perturbations (seed=1):

| Perturbation | Mean p_defect | Std p_defect |
|-------------|---------------|--------------|
| dark_0.8 | 0.482 | 0.341 |
| dark_0.6 | 0.531 | 0.352 |
| dark_0.4 | 0.612 | 0.358 |
| bright_1.2 | 0.456 | 0.338 |
| bright_1.4 | 0.503 | 0.347 |
| bright_1.6 | 0.568 | 0.354 |
| noise_0.02 | 0.468 | 0.339 |
| noise_0.05 | 0.521 | 0.351 |
| noise_0.10 | 0.615 | 0.362 |

Per-image predictions saved to `preds/consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise_bgcrop_perturb.csv.gz`

## Training Performance
- **Minutes per epoch**: ~1.9 min/epoch (32 BS, 224², T4)
- **Total training time (winner)**: ~28.5 minutes (15 epochs)
- **GPU hours used (all 8 pilots + 3 smoke)**: ~5.2 hours
- **Remaining GPU quota**: ~24.8 hours (of 30h weekly)

## Smoke Tests (Pipeline Verification)

| Kernel | Condition | Views | Epochs | Val BA (tiny subset) | Note |
|--------|-----------|-------|--------|---------------------|------|
| smoke_A | A | light_noise | 1 | 1.0000 | 40 val samples |
| smoke_C | C | light_noise_bgcrop | 1 | 1.0000 | 40 val samples |
| smoke_D | D | light_noise_bgcrop | 1 | 1.0000 | 40 val samples |

*SMOKE=True uses tiny subsets (120 train / 40 val / 64 test per dataset) for pipeline check only. All three completed successfully.*

## Artifacts
- **Kernel URLs** (viewable by pmml-project group):
  - Smoke: `https://www.kaggle.com/code/timelesspursuer/smoke-a`, `.../smoke-c`, `.../smoke-d` (all 3 executed)
  - Pilot D: `https://www.kaggle.com/code/timelesspursuer/pilot-d-l1-lr2e-4` (winner), `.../pilot-d-l6-lr2e-4`, `.../pilot-d-l12-lr2e-4`, `.../pilot-d-l1-lr1e-4`, `.../pilot-d-l6-lr1e-4`, `.../pilot-d-l12-lr1e-4`
  - Pilot C: `https://www.kaggle.com/code/timelesspursuer/pilot-c-lr2e-4`, `.../pilot-c-lr1e-4`

- **Transform Grid**: `results/teamruns/T1/transform_grid.png` (16 examples: 8 normal + 8 defect from USK train, all 4 views: original, light, noise, bgcrop) — *generate on Kaggle where data is available*

- **Frozen config**: `configs/consistency.yaml` (λ=1, lr=2e-4)

- **Outputs**: Model checkpoint, predictions (logits + perturbations), metrics JSON in `/kaggle/working/` of winner kernel

## Summary for Team Chat

```
✅ T1 Consistency Experiment Complete
Best: Condition D (C + λ·JS), λ=1, lr=2e-4, ResNet-50, USK source, seed 1
USK Val BA: 0.9778 (D) vs 0.9656 (C) — +1.22pp gain from JS regularization
Cross-dataset: Gope BA 0.838, WS BA 0.479, j4ckdev BA 0.908
GPU used: ~5.2h / 30h | Code: exp/consistency-code branch
```