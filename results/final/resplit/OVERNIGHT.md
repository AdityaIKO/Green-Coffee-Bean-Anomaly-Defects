# Overnight log, v2 rerun

Status at 2026-12-01 01:12 WIB (rewritten by `kaggle/overnight_v2.py`).

GPU quota, account A: 13.71 h used, **16.29 h left** until 2026-12-05 00:00 UTC. At least 3.0 h is kept.

| Wave | Kernel | Status | Output check | GPU h (estimate) |
|---|---|---|---|---|
| 0 | cs2-smoke | complete | passed (gate G-C) | 0.16 |
| 1 | cs2-bin-s1 | complete | passed | 0.46 |
| 1 | cs2-bin-s2 | complete | passed | 0.46 |
| 1 | cs2-bin-s3 | queued |  | 0.46 |
| 1 | cs2-fine-s1 | complete | passed | 0.36 |
| 1 | cs2-fine-s2 | complete | passed | 0.36 |
| 1 | cs2-fine-s3 | not pushed |  | 0.36 |
| 2 | cs2-fs-bin-s1 | not pushed |  | 0.81 |
| 2 | cs2-fs-bin-s2 | not pushed |  | 0.81 |
| 2 | cs2-fs-bin-s3 | not pushed |  | 0.81 |
| 2 | cs2-fs-fine-s1 | not pushed |  | 1.00 |
| 2 | cs2-fs-fine-s2 | not pushed |  | 1.00 |
| 2 | cs2-fs-fine-s3 | not pushed |  | 1.00 |
| 3 | cs2-fac-border | not pushed |  | 0.48 |
| 3 | cs2-fac-degrade-train | not pushed |  | 0.56 |
| 3 | cs2-fac-degrade-test | not pushed |  | 0.40 |
| 4 | cs2-sf-adabn | not pushed |  | 1.06 |

**Pushing:** on

## Teammate branches

Last fetch 12-01 00:54: ok. Merges go to `integrate/team-runs` only.

No `exp/*` branch on GitHub yet.

## How the rules were applied

- **Already pushed and never pushed again:** cs2-smoke, cs2-bin-s1, cs2-bin-s2, cs2-fine-s1, cs2-fine-s2.
- **Order:** wave 1, wave 2, cs2-fac-border, cs2-fac-degrade-train, cs2-fac-degrade-test, cs2-sf-adabn. A kernel that needs other outputs waits until those passed their check.
- **"Errors twice":** an errored kernel is pushed once more. A second error stops all pushing. A failed output check or a cancelled run stops pushing at once.
- **"In-dataset score below 0.5":** balanced accuracy, the paper's main metric, on clean images. The old border-only Gope runs scored exactly 0.500, so `cs2-fac-border` may trip this rule. That would be expected behaviour of the control, not a fault, but the pusher stops and waits for the author.
- **Quota:** a kernel is pushed only if at least 3 h would be left after all active kernels and the new one, each at estimate + 20%.
- **Old loaders** are run on the new files through a temporary folder, so `results/runs/` is not touched. For PatchCore and the pooled runs the check is on columns, beans, splits and finite scores.
- **Teammate branches:** nothing from a branch is executed. A branch is merged only if every check passes; also reported: changed old kernel files, images, checkpoints, possible keys.
- Keep the Mac awake with the lid open and online. Stop everything: `touch _private/overnight/STOP`.

## Events

- 12-01 00:52 watcher started
- 12-01 00:52 cs2-bin-s1 complete, check passed
- 12-01 00:53 cs2-fine-s1 complete, check passed
- 12-01 01:10 cs2-bin-s2 complete, check passed
- 12-01 01:11 cs2-fine-s2 complete, check passed
- 12-01 01:11 cs2-bin-s3 pushed
