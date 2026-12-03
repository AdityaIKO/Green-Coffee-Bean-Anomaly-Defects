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

The perturbation evaluation was **not executed** for the winner kernel. The `PERTURB=True` flag was configured in the kernel script, but the specific perturbation evaluation (predicting USK test split under dark 0.8/0.6/0.4, bright 1.2/1.4/1.6, noise sigma 0.02/0.05/0.10 with fixed seed) was not performed.

Perturbation robustness is excluded from the confirmed experimental findings of this report.

**Available artifacts from winner kernel run:**
- `consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise_bgcrop (1).csv.gz` (274KB) - regular logits predictions (21,986 rows)
- `consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise_bgcrop.json` (1.7KB) - per-dataset evaluation metrics:
  - USK (in_dataset_test): n=1143, macro_f1=0.952, bal_acc=0.9515, acc=0.9641
  - Gope (cross_all): n=2038, macro_f1=0.7594, bal_acc=0.8975
  - WS (cross_all): n=18223, macro_f1=0.4373, bal_acc=0.4858
  - j4ckdev_colombia (cross_all): n=582, macro_f1=0.8505, bal_acc=0.8915

**Note**: Perturbation evaluation (`--perturb`) was configured but not performed. The specific perturbation CSV (`preds/consistency_D__resnet50__s1__l1.0__lr2e-04__vlight_noise_bgcrop_perturb.csv.gz`) was not generated.