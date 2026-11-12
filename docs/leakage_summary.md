# Leakage audit summary

Generated from `results/leakage/summary.csv` and `thresholds.csv` (rule in `params.txt`).

| Dataset | Crops | Dup pairs | Exact | Pairs across published splits | Train-test pairs | Test crops with a train twin | % of published test | Dup pairs with different labels | Cross-dataset dup pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gcb_sca | 966 | 4 | 1 | 0 | 0 | 0 | 0.0 | 0 | 0 |
| gope | 5295 | 230 | 10 | 67 | 22 | 22 | 3.96 | 28 | 0 |
| himawan_sni | 4700 | 29 | 0 | 19 | 8 | 8 | 1.74 | 0 | 0 |
| j4ckdev_colombia | 582 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 |
| usk_coffee | 8000 | 3 | 1 | 1 | 1 | 1 | 0.06 | 0 | 0 |
| ws_green_beans | 18223 | 167 | 0 | 55 | 16 | 16 | 1.06 | 37 | 0 |

Sensitivity (duplicate pairs within each dataset by texture threshold, shape corr >= 0.90):

| Dataset | pHash<=8 candidates | >=0.80 | >=0.85 (used) | >=0.90 | >=0.95 |
| --- | --- | --- | --- | --- | --- |
| gcb_sca | 134 | 5 | 4 | 4 | 4 |
| gope | 18331 | 253 | 230 | 204 | 141 |
| himawan_sni | 42 | 34 | 29 | 19 | 5 |
| j4ckdev_colombia | 160 | 0 | 0 | 0 | 0 |
| usk_coffee | 61952 | 9 | 3 | 1 | 1 |
| ws_green_beans | 15870 | 453 | 167 | 33 | 5 |

Photo-level leak in a published split (by Roboflow source name): ws_green_beans has 44 of 406 source photos
(10.8%) exported into more than one split. j4ckdev has no published split. Amadea sets are held out and not audited here.
