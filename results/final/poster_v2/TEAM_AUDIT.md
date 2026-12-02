# Audit of the teammate branches (2026-12-02)

Branches fetched from GitHub and checked without running any of their code. Both were merged only into the local branch
`integrate/team-runs` (merge commit 37cdfea), never into main. Nothing was pushed.

| Check | B1 pooled (`exp/b1-pooled-syakirah`, ee9b885) | B2 PatchCore and factor runs (`exp/b2-patchcore-nabila`, a65536c) |
|---|---|---|
| Kernels | cs2-sf-lodo-s1, -s2, -s3 | cs2-sf-patchcore, cs2-sf-aug, cs2-fac-masked, cs2-fac-bgonly |
| Kernel code identical to the package we sent | yes, all 3 | yes, all 4 |
| Both datasets attached (coffee-shift-crops, coffee-shift-splits-v2) | yes | yes |
| Private, Tesla T4 | yes | yes |
| Log shows "v2 split for gope 2038 rows" and "... ws_green_beans 18223 rows", and ALL DONE | yes, all 3 | yes, all 4 |
| WS never a training source | yes: the four pools are [Gope, j4ckdev], [USK, j4ckdev], [USK, Gope, j4ckdev], [USK, Gope] | yes: factor and augmentation runs train on Gope only; PatchCore uses no source data |
| Test sizes USK 1143, Gope 292, WS 1661, j4ckdev 84 | yes, in every prediction file | yes, in every prediction file and for every PatchCore target |
| Labels and splits equal the v2 split files; finite scores | yes | yes |
| PatchCore good beans for the bank and the cut-off from the target train split | not applicable | yes |
| Largest file | 0.3 MB | 6.4 MB (patchcore_scores.csv); no file over 50 MB |
| Images, checkpoints, keys | none | none |
| Our loaders read the files | yes (src/eval/poster_v2.py) | yes |

## Problems found (none affects a number)

- **B1 changed a file outside `results/teamruns/`:** `.gitignore` (added `*.bin`). It conflicted with our `.gitignore` in the merge; both lines were kept.
- **B2 put its files under `B2_FINAL_SUBMISSION/results/teamruns/B2/`** instead of `results/teamruns/B2/`. The pipeline reads that folder as it is. The kernel metadata there still has the placeholder owner `YOUR_KAGGLE_USERNAME`; the log and outputs show the kernels did run.
- **B2's branch starts from a GitHub main that already contains the merged `exp/consistency-code`** (pull request 5), so the merge also brought the old consistency code into `integrate/team-runs`. That code is not used: the consistency runs use the fixed version on the local branch `consistency-v2`.
- **B1's report** (in Indonesian) says its own threshold choices are not the official numbers. We recomputed all numbers from the raw predictions.
- **B1 seed 2 and 3 logs** are text copied from the Kaggle page, not the JSON log; the v2 lines and ALL DONE are in them.

## What was computed from these files

- Options ladder: pooled DINOv2-B with a cut-off on 100 good target train beans (3 seeds), and PatchCore DINOv2-B with the largest bank
  and a cut-off at the 95th percentile of the 50 held-out good beans (10 draws). Without WS, per target, 95% group-bootstrap intervals
  (`ladder.md`, `ladder_ci.csv`, `poster_table.png`, `fig_options_by_target.png`).
- B2 bean-only, background-only and strong augmentation against the wave-1 Gope v2 baseline (`factor_b2.md`).
