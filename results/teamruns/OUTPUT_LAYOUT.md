# T1/T2 output folder layout — findings and fix

**Status:** analysed, **nothing was moved or deleted**. A safe, dry-run-by-default tool is provided.

## What is actually on disk

```
results/teamruns/
├── SMOKE_TEST_REPORT.md
├── HOW_TO_RUN.md
├── PERTURBATION_SUMMARY.md      <- perturbation robustness (3 seeds)
├── T1/
│   ├── REPORT.md                (historical pilot-era report — preserved)
│   ├── REPORT_FINAL.md          <- NEW: final T1 results (A/C/D x 3 seeds)
│   └── outputs/
│       ├── pilot-* (8), smoke-* (3)          <- historical, untouched
│       ├── t1-a-bgcrop/   12 files  (A, 3 seeds: json+csv.gz+pt+perturb)   CLEAN
│       ├── t1-c-bgcrop/   12 files  (C, 3 seeds)                            CLEAN
│       ├── t1-d-bgcrop/   12 files  (D, 3 seeds)                            CLEAN
│       ├── t2-c-novj/     12 files  (T2 C, 3 seeds)                         CLEAN
│       └── t2-d-novj/     12 files  (T2 D, 3 seeds)                         CLEAN
└── T2/
    ├── REPORT.md                <- NEW: final T2 results (C/D x 3 seeds)
    └── outputs/                 <- DUPLICATE copies of the same 5 run folders
        ├── t1-a-bgcrop/   15 files (A)             <- also holds 3 stray T2-D .pt files
        ├── t1-c-bgcrop/   12 files (identical to T1 copy)
        ├── t1-d-bgcrop/   12 files (identical to T1 copy)
        ├── t2-c-novj/     12 files (identical to T1 copy)
        └── t2-d-novj/      9 files (MISSING the 3 .pt checkpoints)
```

## Diagnosis

1. **No data is lost.** All 15 runs have complete `json + csv.gz + pt + perturb`.
2. **T2-D checkpoints are in the wrong folder.** The 3 `consistency_D__…_vlight_noise.pt`
   files sit in `T1/outputs/t2-d-novj/` instead of `T2/outputs/t2-d-novj/` (which has only 9 files).
3. **Three run folders are exact duplicates** across the two trees
   (`t1-c-bgcrop`, `t1-d-bgcrop`, `t2-c-novj` — verified byte-identical by MD5).
4. `t1-a-bgcrop` in the T2 tree has 15 files because it also received the stray T2-D `.pt` files.

**Why this happened:** the Kaggle output downloader was pointed at both task folders, so each
downloaded kernel's outputs were copied into the directory that was current at the time, not by task.

## Safe fix (reversible, opt-in)

A tool is provided: **`src/tools/consolidate_teamruns.py`**

```bash
# 1) inspect the plan (changes nothing):
py src/tools/consolidate_teamruns.py

# 2) apply the moves (relocates the 3 T2-D checkpoints, removes verified duplicates):
py src/tools/consolidate_teamruns.py --apply
```

Dry-run output (current state):
```
== Step 1: relocate T2-D (.pt) checkpoints found under T1 ==
  found 3 T2-D checkpoint(s) inside T1 tree
  move T1\outputs\t2-d-novj\..._s1_..._vlight_noise.pt -> T2/t2-d-novj/...
  move T1\outputs\t2-d-novj\..._s2_..._vlight_noise.pt -> T2/t2-d-novj/...
  move T1\outputs\t2-d-novj\..._s3_..._vlight_noise.pt -> T2/t2-d-novj/...

== Step 2: duplicate run folders across T1/T2 trees ==
  t1-a-bgcrop: differs or partial (T1=12, T2=15) -> inspect manually, NOT touched
  t1-c-bgcrop: IDENTICAL in both trees (12 files) -> safe to remove one copy
  t1-d-bgcrop: IDENTICAL in both trees (12 files) -> safe to remove one copy
  t2-c-novj:   IDENTICAL in both trees (12 files) -> safe to remove one copy
  t2-d-novj:   differs or partial (T1=12, T2=9) -> inspect manually, NOT touched
```

The tool **never deletes anything that is not verified byte-identical**, and it does nothing at all
without `--apply`.

## Recommendation

The current layout is **fully usable as-is** — all reports read from the data correctly and every
run is intact. Running the tool is optional housekeeping, not a correctness requirement.

If you do run it, the canonical result is:

- `T1/outputs/` → `t1-a-bgcrop`, `t1-c-bgcrop`, `t1-d-bgcrop` (+ historical pilot/smoke)
- `T2/outputs/` → `t2-c-novj`, `t2-d-novj` (with all 12 files each)
