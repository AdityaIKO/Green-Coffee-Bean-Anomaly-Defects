# WS split v2 by scene, and the new rerun cost

CPU only. Nothing sent to Kaggle or GitHub. Old splits, numbers and paper files are unchanged.
Code: `src/prep/{ws_photo_links,ws_layout_links,make_ws_v2}.py`, `src/eval/{resplit_probe_preview,rerun_cost}.py`.

## Result
1. `splits/ws_green_beans_v2.csv` is ready. 18,223 crops kept, 31 scenes, no scene in two splits.
2. **WS is one big scene.** One scene holds 11,748 crops (64%) and 99.2% of the train normals. It must go to train.
3. **WS is now a weak in-dataset benchmark:** 12 test scenes, and label and scene are tied. Retraining does not fix this.
4. **The main message holds in a CPU preview** (frozen probes): the drop on unseen datasets goes from 21.7 to 22.4 points.
5. **The rerun now costs 31.8 GPU h at the old sizes**, above the 30 h week.

## How scenes were joined
| Link | Cut | Why |
|---|---|---|
| Beans on one motion of their boxes (first audit) | 6 beans | 1 photo pair by chance in 6,074 tested |
| Whole-photo keypoints, both mirror states, no boxes or crops | 7 | at 6 almost everything joins into one scene (93% of crops), so 6 is chance |
| Weak bean matches that agree on angle, mirror and layout | 5 beans | 40 of 1,567 by chance; at 4, 577 of 1,989 |

- The keypoint linker finds 99.8% of the photo pairs with 8 or more matched beans, and many more. Scenes from beans alone would still have leaked.
- A pink-paper and a cream-paper photo turned out to show the same beans under other light. It scored only 7
  keypoints, so the cut is 7, not 8.
- Joining too much costs balance. Joining too little leaks. The cuts are loose on purpose. A few joins may be wrong.
- **What can still be missed:** the same beans filmed again under other light with few keypoints. Of the 22 keypoint
  pairs of 6 or 7 across splits under the first rule, all were viewed: two were real and are now joined, the others
  could not be confirmed. The 14 layout pairs at 4 beans were viewed too: none is clearly the same scene.

## The split
| | Old crops | v2 crops | v2 normal / defect | v2 scenes |
|---|---|---|---|---|
| Train | 13,036 | 13,524 | 10,409 / 3,115 | 6 |
| Val | 2,581 | 3,038 | 1,938 / 1,100 | 13 |
| Test | 2,606 | 1,661 | 967 / 694 | 12 |

- Look-alike bean pairs across splits (surface score 0.80 or more): 6,681 in the old split, 18 in v2.
- Val is larger than planned: one scene of 2,572 crops (82% of val normals, 90% of val defects).
- 1,469 of the 1,661 v2 test crops were in old train or val, so old WS models cannot be scored on it.
- All crops are kept. The same bean appears in several frames of one scene, with 18% label conflicts. Intervals must
  resample scenes. With 12 test scenes they will be wide.
- Several scenes are almost all defect (for example 97% of a 1,000-crop train scene). A model can learn paper and light
  in place of the bean.

## Preview: frozen probes, old split against v2 (`probe_preview.csv`)
Balanced accuracy, mean of DINOv2-S, DINOv2-B and CLIP.

| | Old | v2 |
|---|---|---|
| In-dataset, 4 datasets | 88.9 | 88.4 |
| Unseen, 12 pairs | 67.1 | 66.0 |
| Drop | 21.7 | 22.4 |
| Gope in-dataset | 91.6 | 89.0 |
| WS in-dataset | 74.9 | 75.6 |
| WS to Gope | 78.2 | 62.3 |

- WS in-dataset hides a shift: normal recall falls from 84 to 88% to 57 to 68%, defect recall rises from 61 to 69% to
  86 to 88%. The test sets differ, so this is not a like-for-like change.
- WS to Gope falls by 15.9 points. WS as a source depends on which scenes are in train.
- Gope in-dataset falls by 1.1 to 5.0 points, depending on the backbone.
- This is a preview. Fine-tuned models may move differently.

## Rerun cost (`rerun_cost_old_logs.csv`, times from the old T4 logs)
| | Gope only | Gope and WS |
|---|---|---|
| Core (grids, defect type, few-shot, factor tests) | 10.8 | 21.2 |
| Shift fixes (pooled, AdaBN, augmentation) | 6.8 | 10.5 |
| **Total GPU h** | **17.5** | **31.8** |

- Not included: kernel start-up and loading (about 72 kernels in the old layout, about 4 minutes each, so about 5 h), and PatchCore (0.6 h).
- Gope train falls from 3,781 to 1,457 crops, which should cut some of this. WS train barely changes.
- Fits two weekly quotas: core first, shift fixes second. The frozen-probe rows need no GPU.

## Decision for the author
WS can stay as a target (test only) without trouble. As a **source and in-dataset benchmark** it is now weak.
- (a) Retrain Gope and WS, report WS with scene intervals and the limits above. 31.8 GPU h plus overhead.
- (b) **Recommended:** retrain Gope, and keep WS as an unseen target only. WS-source rows, WS in-dataset and few-shot
  on WS leave the main tables, with the reason stated. Close to the Gope-only cost, but pooled training without WS
  must be rerun as well. The 12-pair grid becomes 9 pairs, and the in-dataset ceiling for WS is lost.
- (c) Retrain nothing for WS and state the leak. Not recommended: the old WS numbers rest on 85% copied test crops.

Decision (2026-11-30): (b), WS as an unseen target only. See `RUN_PLAN.md`. The cost there is 14.2 GPU h, below the Gope-only figure, because pools lose WS.
