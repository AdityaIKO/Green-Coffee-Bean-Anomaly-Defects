# Morning report, v2 rerun

Built 2026-12-01 03:19 WIB. Numbers: `poster_numbers.md`. Kernel list: `../resplit/OVERNIGHT.md`.

## Kernels

- Account A, 16 kernels: 8 done, 2 queued or running, 6 not pushed yet.
- Run time from the logs: A (author) 3.15 h in 8 kernels.
- Teammates: pooled files 0 of 12, PatchCore pending. Their GPU hours are known only after their logs arrive.

## Old against new

| Number | Old | v2 |
|---|---|---|
| Drop range, 8 models | 20.8 to 31.5 (12 pairs); 23.1 to 35.1 (9 pairs) | 23.1 to 37.0 |
| k95 Gope, fine-tuned / frozen | 25 / 50 | pending / 25 |
| k95 USK, fine-tuned / frozen | 200 / 150 | pending / 150 |
| No fix, all 8 models, without WS (good kept / defects found / bal. acc.) | 55.9 / 85.3 / 70.6 | 57.5 / 82.4 / 69.9 |
| Pooled DINOv2-B + cut-off on 100 good beans, without WS (good kept / defects found / bal. acc.) | 87.0 / 79.3 / 83.1 | pending / pending / pending |
| PatchCore DINOv2-B, 100 + 50 good beans, without WS (good kept / defects found / bal. acc.) | 90.7 / 69.2 / 80.0 | pending / pending / pending |
| Few-shot, 3 fine-tuned models, without WS (good kept / defects found / bal. acc.) | 93.3 / 86.9 / 90.1 | pending / pending / pending |
| Few-shot DINOv2-B + cut-off on 100 more good beans (A2), without WS (good kept / defects found / bal. acc.) | - | pending / pending / pending |

## Findings (written 2026-12-01 01:45; wave 1 complete, no few-shot, pooled or PatchCore result yet)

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

## Poster headlines

1. **Models trained on one dataset lose 23.1 to 37.0 points of balanced accuracy on beans from another.** (9 pairs, 8 models, WS scored on leak-free scenes.)
2. **To get back to 95% of in-dataset accuracy, fine-tuned models need pending labelled beans per class on Gope and pending on USK-Coffee.** (Frozen probes: 25 and 150.)
3. **Good beans alone keep pending% of good beans and find pending% of defects; 25 + 25 labelled beans keep pending% and find pending%.** (USK, Gope, j4ckdev; j4ckdev is a same-photo test.)

`pending` means that the number waits on a kernel. No paper text was changed.
