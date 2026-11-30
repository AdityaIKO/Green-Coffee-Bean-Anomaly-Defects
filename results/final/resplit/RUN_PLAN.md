# Run plan: Gope retrained, WS as an unseen target only

Author's choice, 2026-11-30: WS is kept as an unseen target only. This plan replaces `../GOPE_RESPLIT_PLAN.md`.
The split dataset is uploaded and the smoke run is done. No other kernel has been pushed. Old splits, numbers and paper files are unchanged.

## What changes in the study
| | Before | After |
|---|---|---|
| Binary sources | USK, Gope, WS, j4ckdev | USK, Gope, j4ckdev |
| Unseen pairs | 12 | 9 |
| In-dataset scores | 4 | 3 (no WS) |
| Few-shot on WS, WS as few-shot source | yes | removed |
| Gap recovered on WS | yes | removed (no in-dataset ceiling for WS) |
| Pooled models | 3 other datasets, WS in 3 of 4 pools | WS in no pool; WS is scored as a target |
| Gope | old split | `splits/gope_v2.csv` |

## WS test set
- **Main:** the v2 test split, 1,661 crops in 12 scenes. Intervals resample scenes.
- **Sensitivity:** all 18,223 crops in 31 scenes. One scene is 64% of them.
- WS cut-off and PatchCore beans come from v2 train, so no scene is shared with the test set.
- The set is fixed now, before any retrained model is scored. It was made without model scores. The frozen-probe
  preview has been seen since.
- The old grid saved predictions for all 18,223 WS crops, so USK and j4ckdev models need no new run on WS.
- The same bean can appear more than once in the WS test set, and 18% of same-bean pairs have conflicting labels. Both go into the text.

## Preview on frozen probes (`probe_preview.csv`, without WS as a source)
| | Old | v2 |
|---|---|---|
| In-dataset, 3 datasets | 93.5 | 92.7 |
| Unseen, 9 pairs | 68.4 | 68.5 |
| Drop | 25.1 | 24.2 |

## GPU time (`rerun_cost_ws_target_only.csv`)
| Part | Runs | GPU h |
|---|---|---|
| Gope binary grid, 5 backbones x 3 seeds | 15 | 1.2 |
| Gope defect-type grid | 15 | 0.9 |
| Few-shot binary, Gope with USK and j4ckdev | 216 | 2.2 |
| Few-shot defect type, Gope as source or target | 216 | 2.8 |
| Factor tests, Gope source (background, bean-only, border, degrade) | 39 | 2.5 |
| Strong augmentation, Gope | 3 | 0.4 |
| AdaBN, Gope or WS as target, and Gope as source | 42 | 0.8 |
| Pooled without WS, 4 targets x 3 seeds (estimate) | 12 | 3.0 |
| PatchCore, all targets | 1 | 0.6 |
| **Total** | | **14.2** |

Run times are from the old logs; only the pooled row is scaled by crop count, and it could reach 7.8 if early stopping
does not shorten it. Gope train is 61% smaller (3,781 to 1,457), which should cut the other rows. With runs merged into
24 kernels, start-up adds about 1.5 h. 17.4 h are left until 5 December, so the pooled runs may have to wait for the reset.

## Order and gates
1. **G-B1, upload: done 2026-11-30** (`coffee-shift-splits-v2`, private). A small private Kaggle dataset with `gope_v2.csv` and `ws_green_beans_v2.csv` only.
   No images.
2. **G-B2, kernel pushes: needs a yes.** 24 kernels are built by `src/train/make_v2_kernels.py` (list: `kaggle/runs/cs2_kernels.csv`). Estimate 14.6 h: all 9 AdaBN pairs are rerun so they share one rule.
3. **G-C, smoke run:** one Gope ResNet-50 seed. Pass if the log shows 2,038 Gope crops (1,457 train, 289 val, 292 test) and no WS in train.
   **Passed 2026-11-30**, files in `smoke/`. Kaggle quota use 0.09 h. The smoke run is one seed and one backbone: no claim from its scores.
4. Wave 1: grids, defect-type grid. Wave 2: few-shot (needs the new Gope checkpoints; USK and j4ckdev checkpoints come
   from the old kernels, so first check that those outputs are still there). Wave 3: factor tests. Wave 4: shift fixes.
5. CPU: all tables and figures into `results/v2/`; one old-against-new table for every paper number that moves.
   **Stop and show the author before any text changes.**
6. **GitHub push: needs a yes.** Pull the 4 remote README commits first, and fix the README claims.

## Also fixed in the same pass
- One ceiling (the target's in-dataset score) for every share of the gap recovered.
- AdaBN cut-off beans outside the adaptation set.
- `shift_fixes/REPORT.md` errors, since every number there changes.

## Additions (author, 2026-11-30)
- **A2 is part of wave 2.** `cs2-fs-bin-s1..3` also run few-shot DINOv2-B at k = 25 on all 6 pairs of USK, Gope and
  j4ckdev, on gope_v2. They keep the checkpoints (`ckpt_fs/`) and the scores on every normal target train bean
  (`train_normals/`), with a flag for beans used in fine-tuning. The cut-off uses 100 unflagged good beans, rejecting 10%.
  Free beans per target: Gope at least 154, j4ckdev at least 114. Extra cost 0.07 h. A2 is not run on WS targets.
- **Every kernel** stops at start unless both `gope_v2` (2,038 rows) and `ws_green_beans_v2` (18,223 rows) are attached.
- **Accounts** (`kaggle/runs/cs2_kernels.csv`). The limit is 14.4 h (17.4 left, 3 kept; used so far 12.6). A new check is
  needed before each wave; a wave waits if it would leave less than 3 h.

| Account | Kernels | GPU h | With start-up | Plus 20% |
|---|---|---|---|---|
| A (author) | 17 | 9.5 | 10.6 | 12.7 |
| B (teammate, `kaggle/account_b/`) | 7 | 5.1 | 5.6 | 6.7, up to 10.3 if pooled runs reach 7.8 |

- B kernels need no other kernel's output, because the checkpoints are in the author's private kernels.
- **Both WS test sets go in the paper:** v2 test (main) and all 18,223 crops (sensitivity). Recorded in DECISIONS.md.
- Kaggle group `pmml-project`: to be added to `coffee-shift-splits-v2` as view only, by the author in the browser (the CLI has no group option).

## Text that must change
Abstract, dataset table and crop counts, Methods (splits, audit rule, scene intervals for WS), Results 4.1 to 4.5,
Limitations (WS video frames, WS labels, Gope copies), README. GCB: 7 of 139 test crops have a train copy; state it.

## Risks
- Gope broken has 7 test beans: no per-class claim.
- Gope and WS numbers in the old tables must not be mixed with new ones.
- Old Gope checkpoints must not be scored on v2 test: 65 of its 292 crops were in their train or val.
- New weights: some Gope-source results may move by more than the preview shows.
