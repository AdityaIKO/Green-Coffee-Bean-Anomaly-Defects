# T1 + T2 Teammate Run Summary (PDF Attachment)

Confirmed: you do NOT need to run any more Kaggle kernels. All 15/15 runs are done. And yes — (a), (b), (c) are all generated as separate files, executed in order.

## Where the files are located

### (a) T1 + T2 final reports

| File | Contents |
|---|---|
| `results/teamruns/T1/REPORT_FINAL.md` | T1 A/C/D × 3 seeds: summary table + per-seed tables |
| `results/teamruns/T2/REPORT.md` | T2 C/D × 3 seeds: summary table + per-seed tables |

Both include dataset/split/model/hyperparameter/loss documentation, the `λ=1` provenance note, and known limitations. Historical `results/teamruns/T1/REPORT.md` (pilot-era) was preserved untouched — the final report is a new file.

Key T1 results (mean ± std over 3 seeds):

| Cond | Val Macro F1 | USK test | Gope test | WS test | j4ck test |
|---|---|---|---|---|---|
| A | 0.9610 ± 0.0030 | 0.9504 | 0.4986 | 0.4889 | 0.6519 |
| C | **0.9702 ± 0.0031** | **0.9563** | 0.5893 | 0.4756 | 0.8441 |
| D | 0.9677 ± 0.0029 | 0.9549 | **0.7208** | 0.4503 | **0.8912** |

T2: C `0.9651 ± 0.0038` → D `0.9700 ± 0.0041`

### (b) Perturbation robustness

| File | Contents |
|---|---|
| `results/teamruns/PERTURBATION_SUMMARY.md` | Absolute mean `p_defect` per level (3 seeds) and drift-from-original tables, for T1 A/C/D and T2 C/D |

Notable finding — C/D are far more perturbation-stable than A: Bright 1.6 drift: A `+0.259`, C `+0.102`, D `+0.109` · Noise 0.02 drift: A `+0.163`, C `+0.054`, D `+0.078`

### (c) Output duplication — analysed, nothing moved or deleted

| File | Contents |
|---|---|
| `results/teamruns/OUTPUT_LAYOUT.md` | Full diagnosis + recommended layout |
| `src/tools/consolidate_teamruns.py` | Optional safe tool, dry-run by default |

What was found: no data lost. The 3 T2-D `.pt` checkpoints are sitting in `T1/outputs/t2-d-novj/` instead of `T2/outputs/t2-d-novj/`; three folders (`t1-c-bgcrop`, `t1-d-bgcrop`, `t2-c-novj`) are byte-identical duplicates (MD5-verified). Fix is optional:

```text
py src/tools/consolidate_teamruns.py         # inspect (changes nothing)
py src/tools/consolidate_teamruns.py --apply # move 3 checkpoints, drop verified dupes
```

## Summary of all new files created

- `results/teamruns/T1/REPORT_FINAL.md` (a)
- `results/teamruns/T2/REPORT.md` (a)
- `results/teamruns/PERTURBATION_SUMMARY.md` (b)
- `results/teamruns/OUTPUT_LAYOUT.md` (c)
- `src/tools/consolidate_teamruns.py` (c)
- Plus previously: `SMOKE_TEST_REPORT.md`, `HOW_TO_RUN.md`.
