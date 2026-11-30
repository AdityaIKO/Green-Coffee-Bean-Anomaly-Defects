# Gate G-A report: rotation-aware audit and Gope split v2

CPU only. Nothing sent to Kaggle or GitHub. No existing split, number or paper file changed.
Code: `src/prep/rotation_audit.py`, `src/prep/make_gope_v2.py`, `src/eval/resplit_audit.py`. Tables: this folder.

## Result
1. **Gope: the leak is confirmed and larger.** 533 of 721 test defects (74%) have a copy in train. Earlier counts: 309, then at least 486.
2. **Gope split v2 is ready and passes its checks.** 2,038 crops, one per defect bean.
3. **WS has a larger problem, not known before.** It is cut from video, and the same beans were put in train and test.
   2,211 of 2,606 test crops (85%) match a train crop directly. **Do not retrain Gope alone before deciding on WS.**
4. **The other four sets have few copies across splits.** Counts below are lower bounds.

## How
- Every pair inside each dataset was compared: 224 million pairs, every 3.75 degrees (the plan asked for 15), with and
  without mirroring. No hash, file-name or embedding filter. Pairs across datasets were not scanned.
- Method check on Gope copies named in the files: 4,577 pairs; all but 22 score 0.81 or more. The 22 involve a few
  crops that share a file name only. Four such pairs were viewed and all show different beans.
- 252 pairs near the cut-offs were judged by eye (`audit/by_eye.csv`), plus samples from Gope and WS.

## Gope
| | Old split | v2 |
|---|---|---|
| Crops | 5,295 | 2,038 |
| Defect crops | 5,043 | 1,788 (one per bean) |
| Test defects / with a copy in train | 721 / 533 | 255 / 0 |
| Black train / val / test | 789 / 157 / 158 | 303 / 61 / 61 |
| Broken | 123 / 25 / 25 | 38 / 7 / 7 |
| Sour-brown | 2,690 / 538 / 538 | 937 / 187 / 187 |
| Normal + peaberry | 179 / 36 / 37 | 179 / 34 / 37 |

- **The cut is clean.** All 56 pairs from 0.70 to 0.76 were viewed: the 7 from 0.74 up are the same bean, the other 49
  are not. The number of beans moves only from 1,786 to 1,794 for any cut between 0.70 and 0.90.
- **Check of v2:** no bean in two splits; highest score across splits 0.73. A second method found 6 possible pairs
  across splits; all 6 are different beans by eye.
- Normal train and test crops are unchanged. Two val peaberries with a copy in train were dropped. Nine peaberries are
  still listed twice inside one split.
- Seven normal or peaberry crops are the same bean as a defect crop. Both labels are kept, in one split.
- 65 of the 292 v2 test crops were in the old train or val split, so old models cannot be scored on v2 test.
- **Old models without the copied test beans** (`in_dataset_without_copies.csv`): binary balanced accuracy changes by
  +0.2 to -2.6 points; defect-type score falls by 0.10 to 0.19. Only a retrain gives the true value.
- Differences from the plan: 1,788 beans, not about 2,116; 52 broken beans, 7 in test, not about 9.
- Two links of the old audit in Gope are wrong (different beans by eye). v2 does not use them.

## WS
- 394 of the 406 photos are numbered video frames. The Roboflow export notes state mirroring and rotation up to 15
  degrees, which fits the angles found.
- **Independent check.** The scan never sees where a bean lies in the photo. For each photo pair, the matched beans must
  fit one motion of their annotated boxes. 1,048 photo pairs fit with 8 beans or more. After shuffling the boxes: 0.
  Three photo pairs were overlaid and viewed, two of them at exactly 8 beans. All are the same scene.

| WS (8 beans or more) | |
|---|---|
| Photos that share beans with another photo | 330 of 406 |
| Photo pairs on different sides of our splits | 463 of 1,048 |
| Separate scenes | 126, largest has 138 photos |
| Distinct beans | about 6,800 of 18,223 crops |
| Test crops with a direct match in train | 2,211 of 2,606 (85%) |
| Same, also requiring a surface score of 0.60 / 0.80 / 0.90 | 1,795 / 1,366 / 561 |

- **Labels disagree for the same bean.** 18% of same-bean pairs are normal in one frame and defect in the other (33%
  if labels were unrelated). The share stays at 18 to 20% for the surest pairs. This limits any model on WS and may
  explain part of its low scores. It is an explanation to test, not a result.
- **The effect on scores is unknown.** Old models score *lower* on the copied test crops (0.71 to 0.75) than on the 367
  without a match (0.80 to 0.85). Those 367 come from other scenes, so this does not show the copies are harmless.
- Distinct beans are joined through chains of frames, so that count is approximate. 29 of 3,011 chains hold two crops
  from one photo, so contain an error.
- Touched by this: WS-source models, few-shot on WS, WS test sizes and intervals, and the statement that every
  duplicate cluster is on one side. WS as a target of models not trained on WS is affected only in sample size.

## Other sets
Pairs judged the same bean by eye (`audit/by_eye.csv`). Re-photographed beans score as low as different beans here, so
these are lower bounds.

| Dataset | Same-bean pairs the old audit missed | Across splits | Test crops with a train copy |
|---|---|---|---|
| GCB | 31 | 12 | 7 of 139 |
| Himawan | 11 (17 more unsure) | 6 | 0 of 677 |
| USK | 15 | 6 | 2 of 1,143 |
| j4ckdev | none at 0.70 or above | 0 | 0 of 84 |

No mask was found for 478 Himawan and 183 WS crops; the whole crop was compared.

## Decisions for the author
1. **WS.** (a) Re-split by scene as well and retrain Gope and WS together (recommended); (b) retrain Gope only and state
   the WS leak as a limitation; (c) drop WS as a source. With (a), one scene holds 138 photos, so split sizes will be
   uneven, and the GPU plan (about 20 h) must be costed again.
2. **Gope broken:** 7 test beans. Suggest no per-class claim for it.
3. **GCB:** move the 7 test crops' groups together in the same rerun, or state it.

Note: `data/crops/gope_v2_index.csv` is named so that `index_*.csv` loaders skip it (the plan's name would have been
picked up as a seventh dataset). `paper_summaries.py` and `pack_crops.py` read every file in `splits/`, so a rerun of
either will include `gope_v2.csv`.

Update: the author chose to re-split WS too. See `WS_V2_REPORT.md`. Its scene counts (31 scenes) replace the 126 above.
