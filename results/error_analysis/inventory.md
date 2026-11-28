# Prediction inventory

Every per-bean prediction file found under results/runs/ (fp32 only; see the status column of
inventory.csv for the full list with paths). Expected counts follow the design of the paper.

| Family | Files used | Expected | Unit |
|---|---|---|---|
| Cross-dataset, binary | 96 | 96 | 8 models x 3 seeds x 4 sources (each file holds all targets) |
| Cross-dataset, fine-grained | 72 | 72 | 5 fine-tuned x 3 seeds x 4 sources + 3 probes x 1 seed x 4 |
| Few-shot fine-tuned, binary | 648 | 648 | 3 models x 3 seeds x 12 pairs x k in 0,10,25,50,100,200 |
| Few-shot fine-tuned, fine-grained | 540 | 540 | 3 models x 3 seeds x 10 pairs with >= 2 shared classes x 6 k |
| Few-shot frozen probes (scores) | 1188 | - | results/fewshot/probe_*.csv (per-bean few-shot predictions were not saved) |

Seeds per fine-grained model: {'clip_b16_linear': 1, 'dinov2_b14': 3, 'dinov2_b14_linear': 1, 'dinov2_s14': 3, 'dinov2_s14_linear': 1, 'efficientnet_b0': 3, 'resnet50': 3, 'swin_t': 3}.

Superseded fp16 binary files (not used): 48, of which 9 contain non-finite logits.

Skipped files (non-finite logits): none.

Found 1356 of 1356 expected files (100%).
