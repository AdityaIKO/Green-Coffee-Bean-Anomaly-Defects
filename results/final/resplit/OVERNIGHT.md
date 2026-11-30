# Overnight log, v2 rerun

Status at 2026-12-01 06:07 WIB (rewritten by `kaggle/overnight_v2.py`).

GPU quota, account A: 21.07 h used, **8.93 h left** until 2026-12-05 00:00 UTC. At least 3.0 h is kept.

| Wave | Kernel | Status | Output check | GPU h (estimate) |
|---|---|---|---|---|
| 0 | cs2-smoke | complete | passed (gate G-C) | 0.16 |
| 1 | cs2-bin-s1 | complete | passed | 0.46 |
| 1 | cs2-fine-s1 | complete | passed | 0.36 |
| 1 | cs2-bin-s2 | complete | passed | 0.46 |
| 1 | cs2-fine-s2 | complete | passed | 0.36 |
| 1 | cs2-bin-s3 | complete | passed | 0.46 |
| 1 | cs2-fine-s3 | complete | passed | 0.36 |
| 2 | cs2-fs-bin-s1 | complete | passed | 0.81 |
| 2 | cs2-fs-fine-s1 | complete | passed | 1.00 |
| 2 | cs2-fs-bin-s2 | complete | passed | 0.81 |
| 2 | cs2-fs-bin-s3 | complete | passed | 0.81 |
| 2 | cs2-fs-fine-s2 | complete | passed | 1.00 |
| 2 | cs2-fs-fine-s3 | complete | passed | 1.00 |
| 3 | cs2-fac-border | complete | passed | 0.48 |
| 3 | cs2-fac-degrade-train | complete | passed | 0.56 |
| 3 | cs2-fac-degrade-test | complete | passed | 0.40 |
| 4 | cs2-sf-adabn | complete | passed | 1.06 |

**Pusher:** running, process 15208. **Pushing:** on

**Order of the kernels not pushed yet:** none

## Teammate branches

Last fetch 12-01 05:43: ok. Merges go to `integrate/team-runs` only.

No `exp/*` branch on GitHub yet.

## How the rules were applied

- **Already pushed and never pushed again:** cs2-smoke, cs2-bin-s1, cs2-bin-s2, cs2-fine-s1, cs2-fine-s2.
- **Order (author, 2026-12-01 01:20):** few-shot seed 1 first (cs2-fs-bin-s1, cs2-fs-fine-s1), then the remaining seeds, then waves 3 and 4. cs2-fs-bin-s1 does depend on a wave 1 output (cs2-bin-s1), which is complete and checked, so it can run now. cs2-bin-s3 and cs2-fine-s3 could not be moved behind it: they were pushed at 01:11 and 01:14, before the change. A kernel that needs other outputs waits until those passed their check.
- **"Errors twice":** an errored kernel is pushed once more. A second error stops all pushing. A failed output check or a cancelled run stops pushing at once.
- **"In-dataset score below 0.5 or NaN" (author, 2026-12-01):** clean in-dataset balanced accuracy of the main grid; few-shot runs have no in-dataset score, so only NaN applies. Factor-test kernels (cs2-fac-*) are exempt from the 0.5 rule. NaN or infinite scores still stop pushing for every kernel.
- **Quota:** a kernel is pushed only if at least 3 h would be left after all active kernels and the new one, each at estimate + 20%.
- **Old loaders** are run on the new files through a temporary folder, so `results/runs/` is not touched. For PatchCore and the pooled runs the check is on columns, beans, splits and finite scores.
- **Teammate branches:** nothing from a branch is executed. A branch is merged only if every check passes; also reported: changed old kernel files, images, checkpoints, possible keys.
- Keep the Mac awake with the lid open and online. Stop everything: `touch _private/overnight/STOP`.

## Check: cs2-bin-s1 ResNet-50 on Gope v2 (author request, 2026-12-01)

**Verdict: real, not a bug. Pushing continues.** It is a source-model failure on unfamiliar images, and not simply "everything is defective".

| Tested on | n | Predicted defect share (true) | Normal recall | Defect recall | Balanced acc. | AUROC |
|---|---|---|---|---|---|---|
| Gope v2 test (in-dataset) | 292 | 84% (87%) | 94.6 | 95.7 | **95.1** | 98.7 |
| USK | 8,000 | 100% (25%) | 0.2 | 100.0 | 50.1 | 48.2 |
| j4ckdev (same photo) | 582 | 79% (66%) | 4.1 | 69.8 | 36.9 | 7.5 |
| WS, all crops | 18,223 | 67% (27%) | 31.1 | 62.0 | 46.5 | 45.2 |

- **Label order is right.** Classes are [normal, defect], logit 1 is defect, and the labels equal the split files for all four datasets. In-dataset AUROC is 98.7 and Swin-T reads the same j4ckdev labels at AUROC 91.5.
- **Full-precision check on CPU** (`results/v2/resnet50_s1_fp32_check.csv`): the same checkpoint reproduces the Kaggle decisions for 98.97% of Gope and j4ckdev beans, 100% of 500 USK and 97.8% of 500 WS crops. j4ckdev AUROC 7.2 against 7.5. So it is not fp16.
- **It repeats.** The smoke run with the same seed gave j4ckdev AUROC 6.6. The old-split ResNet-50 seed 1 was also inverted (24.9). Seed 2 is at 48.5.
- **Mechanism on j4ckdev:** the model scores good beans far outside the range seen on Gope (mean 37, Gope maximum 15), and defect classes near 1 to 5. All good beans come from one photo, so one photo effect moves all of them.
- **Seed 1, other backbones.** USK: ResNet-50, EfficientNet-B0, DINOv2-S and DINOv2-B all reject almost everything (predicted defect share 89 to 100%, normal recall 0.2 to 13.1). Swin-T does not (34%, normal recall 80.5). WS: DINOv2-S and DINOv2-B 95 to 99%, EfficientNet-B0 80%, Swin-T 13%. The inverted AUROC on j4ckdev is ResNet-50 only. Old Gope models over-rejected in the same way (old DINOv2-B: predicted defect share 99 to 100% on USK and WS).

## Events

- 12-01 00:52 watcher started
- 12-01 00:52 cs2-bin-s1 complete, check passed
- 12-01 00:53 cs2-fine-s1 complete, check passed
- 12-01 01:10 cs2-bin-s2 complete, check passed
- 12-01 01:11 cs2-fine-s2 complete, check passed
- 12-01 01:11 cs2-bin-s3 pushed
- 12-01 01:14 cs2-fine-s3 pushed
- 12-01 01:26 watcher stopped by STOP file
- 12-01 01:29 watcher started; Kaggle status read first: 6 complete, 10 not pushed
- 12-01 01:29 order: cs2-fs-bin-s1, cs2-fs-fine-s1, cs2-fs-bin-s2, cs2-fs-bin-s3, cs2-fs-fine-s2, cs2-fs-fine-s3, cs2-fac-border, cs2-fac-degrade-train, cs2-fac-degrade-test, cs2-sf-adabn
- 12-01 01:29 cs2-bin-s3 complete, check passed
- 12-01 01:30 cs2-fine-s3 complete, check passed
- 12-01 01:30 cs2-fs-bin-s1 pushed
- 12-01 01:34 cs2-fs-fine-s1 pushed
- 12-01 02:33 cs2-fs-fine-s1 complete, check passed
- 12-01 02:33 cs2-fs-bin-s2 pushed
- 12-01 03:18 cs2-fs-bin-s1 complete, check passed
- 12-01 03:18 cs2-fs-bin-s3 pushed
- 12-01 03:23 cs2-fs-bin-s2 complete, check passed
- 12-01 03:24 cs2-fs-fine-s2 pushed
- 12-01 04:12 cs2-fs-bin-s3 complete, check passed
- 12-01 04:12 cs2-fs-fine-s3 pushed
- 12-01 04:18 cs2-fs-fine-s2 complete, check passed
- 12-01 04:18 cs2-fac-border pushed
- 12-01 04:38 cs2-fac-border complete, check passed
- 12-01 04:38 cs2-fac-degrade-train pushed
- 12-01 05:01 cs2-fac-degrade-train complete, check passed
- 12-01 05:01 cs2-fac-degrade-test pushed
- 12-01 05:06 cs2-fs-fine-s3 complete, check passed
- 12-01 05:07 cs2-sf-adabn pushed
- 12-01 05:26 cs2-fac-degrade-test complete, check passed
- 12-01 06:05 cs2-sf-adabn complete, check passed
