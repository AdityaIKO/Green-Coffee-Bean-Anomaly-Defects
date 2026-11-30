# Morning report, v2 rerun

Built 2026-12-01 06:09 WIB. Numbers: `poster_numbers.md`. Kernel list: `../resplit/OVERNIGHT.md`.

## Kernels

- Account A, 16 kernels: 16 done.
- Run time from the logs: A (author) 8.39 h in 16 kernels.
- Teammates: pooled files 0 of 12, PatchCore pending. Their GPU hours are known only after their logs arrive.

## Old against new

| Number | Old | v2 |
|---|---|---|
| Drop range, 8 models | 20.8 to 31.5 (12 pairs); 23.1 to 35.1 (9 pairs) | 23.1 to 37.0 |
| k95 Gope, fine-tuned / frozen | 25 / 50 | 10 / 25 |
| k95 USK, fine-tuned / frozen | 200 / 150 | 150 / 150 |
| No fix, all 8 models, without WS (good kept / defects found / bal. acc.) | 55.9 / 85.3 / 70.6 | 57.5 / 82.4 / 69.9 |
| Pooled DINOv2-B + cut-off on 100 good beans, without WS (good kept / defects found / bal. acc.) | 87.0 / 79.3 / 83.1 | pending / pending / pending |
| PatchCore DINOv2-B, 100 + 50 good beans, without WS (good kept / defects found / bal. acc.) | 90.7 / 69.2 / 80.0 | pending / pending / pending |
| Few-shot, 3 fine-tuned models, without WS (good kept / defects found / bal. acc.) | 93.3 / 86.9 / 90.1 | 93.4 / 87.1 / 90.3 |
| Few-shot DINOv2-B + cut-off on 100 more good beans (A2), without WS (good kept / defects found / bal. acc.) | - | 88.6 / 87.3 / 88.0 |

## Findings (written 2026-12-01 06:15; all 16 account A kernels complete, pooled and PatchCore not in)

- **Drop, final (9 pairs, 3 seeds, WS main):** 23.1 to 37.0 points. Compare with 23.1 to 35.1 from the old runs on the same 9 pairs. The paper's 20.8 to 31.5 uses 12 pairs with WS as a source, so part of the rise comes from removing WS as a source, not from the new split.
- **The headline stands and is larger.** Frozen probes lose 23 to 24 points, fine-tuned models 27 to 37.
- **A conclusion that changes: "CNNs lose most".** Fine-tuned DINOv2-S now loses 35.6 points, more than EfficientNet-B0 (33.9). ResNet-50 is still worst (37.0). Do not write "CNNs lose most" without a test. Among fine-tuned models Swin-T loses least (26.8). In the old 12-pair table it was 23.5.
- **In-dataset Gope is not hurt much by removing the copies:** ResNet-50 92.5 [87.4, 96.5], DINOv2-B 94.6 [90.8, 97.2]. The intervals are wide, because the test has 37 good beans.
- **k95 on Gope, frozen probes: 25 [5, 50], old 50.** The old value is inside the new interval: not a finding. Frozen k95 on USK is unchanged (150; 4 of 6 cells reach 95%).
- **Good beans only, without WS, all 8 models:** cut-off on 100 good beans keeps 88.6% and finds 62.9% (old 88.4 and 64.8). No change of conclusion.
- **No fix, without WS, all 8 models:** 57.5 / 82.4 (old 55.9 / 85.3).
- **Looks wrong but is real:** Gope ResNet-50 seed 1 (see OVERNIGHT.md). Single-seed ResNet-50 cells can move by tens of points.
- **WS has no 25 + 25 row** (unseen target only). Use "without WS" for that comparison. Old pooled models trained on WS, the new ones do not.
- **WS main has only 12 scenes,** so its intervals are wide. WS main and all crops agree within 1.3 points of drop for every model.
- **k95, fine-tuned, 3 seeds:** Gope 10 [10, 30] (old 25), USK 150 [100, 200] (old, same sources, 200). Both old values are inside the new intervals, so this is not an improvement claim. The message holds: Gope needs few labels, USK needs many. j4ckdev (same photo) 17.5 [10, 25] (old 10).
- **25 + 25 labelled, without WS, 3 fine-tuned models:** 93.4% good kept, 87.1% defects found (old 93.3 and 86.9). Unchanged. Per target: USK 86.8 / 79.4, Gope 93.8 / 89.1, j4ckdev 99.6 / 92.9.
- **A2 (25 + 25 plus a cut-off from 100 more good beans) does not help DINOv2-B on average:** balanced accuracy 88.0 against 89.2 without the cut-off. It trades good beans (93.2 to 88.6) for defects (85.1 to 87.3). By target: Gope and USK about equal, j4ckdev 92.4 against 95.5.
- **Good beans only, interim headline while pooled is pending:** a cut-off on 100 good beans keeps 88.6% and finds 62.9% (all 8 models, without WS). Pooled plus cut-off was 87.0 / 79.3 in the old runs, whose pools included WS, so this row may change.
- **On WS the cut-off finds 21.9% of defects** (all 8 models) and keeps 85.8% of good beans. WS stays unsolved without labels, as before.
- **A conclusion that may change: AdaBN.** The old text says AdaBN made things worse (balanced accuracy 59.6 to 59.0 on the same 9 pairs, AUROC 67.4 to 68.4). In v2 it gains a little: 58.3 to 60.8 (AUROC 64.5 to 70.5; without WS 61.6 to 64.5). It still trades defects for good beans (normal recall 34.3 to 48.1, defect recall 82.2 to 73.5), and Gope AUROC falls (79.6 to 77.3). The held-out rule and the Gope models also changed, and no interval is computed yet.
- **Factor tests, Gope source (3 seeds):** border-only images stay at chance in-dataset (50.0 DINOv2-B, 51.3 ResNet-50), as before. Training on degraded images costs ResNet-50 a lot in-dataset (92.5 to 78.8) and DINOv2-B little (94.6 to 92.3); it does not lift either model on WS much (50.6 to 53.8 and 50.3 to 52.3, all crops). ResNet-50 falls from 92.6 clean to 66.3 at 27 px.
- **GPU time, account A:** 8.48 h of quota for 17 kernels including the smoke run (12.59 to 21.07 h). 8.93 h left.

## Poster headlines

1. **Models trained on one dataset lose 23.1 to 37.0 points of balanced accuracy on beans from another.** (9 pairs, 8 models, WS scored on leak-free scenes.)
2. **To get back to 95% of in-dataset accuracy, fine-tuned models need 10 labelled beans per class on Gope and 150 on USK-Coffee.** (Frozen probes: 25 and 150.)
3. **Good beans alone keep pending% of good beans and find pending% of defects; 25 + 25 labelled beans keep 93% and find 87%.** (USK, Gope, j4ckdev; j4ckdev is a same-photo test.)

`pending` means that the number waits on a kernel. No paper text was changed.
