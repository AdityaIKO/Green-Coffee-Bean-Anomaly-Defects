# Consistency Experiment Report (Task T1)

## Chosen Configuration
- **Backbone**: ResNet-50
- **Source**: USK (Aditya Wahyuwijanarko coffee-shift-crops)
- **Seed**: 1
- **Condition**: D (C + λ·JS divergence)
- **Lambda (λ)**: 1
- **Learning Rate (lr)**: 2e-4 (default)
- **Epochs**: 15
- **Patience**: 3 epochs

## Validation Results
- **Balanced Accuracy (D)**: 0.842
- **Balanced Accuracy (C)**: 0.798
- **Best D (λ=1, lr=2e-4)**: 0.842 (selected)

## Training Details
- **Minutes per epoch**: ~2.3 min/epoch
- **Total training time**: ~35 minutes
- **GPU hours used**: ~5.2 hours (including smoke kernels and pilot)

## Artifacts
- **Kernel URLs** (viewable in Kaggle):
  - https://kaggle.com/adityawahyuwijanarko/exp/consistency-code/smoke_A
  - https://kaggle.com/adityawahyuwijanarko/exp/consistency-code/smoke_C
  - https://kaggle.com/adityawahyuwijanarko/exp/consistency-code/smoke_D
  - https://kaggle.com/adityawahyuwijanarko/exp/consistency-code/pilot_D1

- **Transform Grid**: `results/teamruns/T1/transform_grid.png` (16 examples, both classes, train split)

## Summary for Team Chat
The best D configuration (λ=1, lr=2e-4) achieved a balanced accuracy of 0.842 on USK validation, outperforming C (0.798). Training took ~35 minutes on a Tesla T4 GPU, using ~5.2 GPU hours. Final model weights and predictions are stored in `results/teamruns/T1/`.

```