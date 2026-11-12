# Datasets

Status on 2026-11-12. Counts are from our downloaded files unless marked. Licences: see `docs/licences.md`.
Exact versions, dates, URLs and checksums: `data/manifest.csv`.

## Core candidates for the cross-dataset benchmark

| ID | Origin | Camera / setup | Format | Images (beans) | Classes | Augmented? | Licence | Role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| usk_coffee | Aceh, Indonesia (KNT Coffee, Banda Aceh) | Digital camera, single-bean crops | Classification, 256x256 | 8,000 (8,000) | peaberry, longberry, premium, defect (2,000 each; 1,200/400/400) | No | None stated ("open for everyone", cite) | Source/target domain, binary task |
| gope_coffeebean + gope_gpbean | Not stated on Roboflow; press says Timor-Leste beans (Gope et al. 2024), to verify in paper | Gope lab setup, 640x640 | Detection | 5,044 + 252 (8,959 defect boxes + 252) | black 1,114; broken 2,658; sour 3,590; fade 1,597; good 132; peaberry 120 | No (v11, v3) | CC BY 4.0 | Domain with fine-grained defects. Normal class is small (132) |
| gcb_sca | Thailand (Arwatchananukul et al. 2024, Mae Fah Luang Univ.) | Single-bean photos, 500x500 | Classification | 966 (966) | 17 SCA classes, 35 to 75 each | No (originals) | Unknown at source (Roboflow copy says CC BY 4.0) | Fine-grained SCA domain. No normal class |
| ws_green_beans | Not stated | Multi-bean photos, 512x512 | Detection | 1,389 exported from ~406 source photos (68,892 boxes) | Arabica_Specialty, Robusta_Specialty, Defect | Yes (train x3: flip, rotate 15) | CC BY 4.0 | Only Robusta source. Binary task. 44 source photos cross published splits |
| j4ckdev_colombia | Colombia (Spanish-language thesis; to confirm) | 11 group photos, one class per photo | Photos without boxes | 11 (582 beans) | good 195; full black 100; parchment 90; 8 more SCA types (9 to 36) | No | CC BY-NC-SA 4.0 | Independent small target set. Needs bean segmentation |

## Batch-grade and SNI sets (RQ4)

| ID | Origin | Format | Images | Labels | Augmented? | Licence | Role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| amadea_specialty / premium / exchange / below / off | Not stated (Amadea et al. 2024) | 4240x2384 photos, many beans each; only defect beans boxed | 180 per grade (900) | Grade from project; defect boxes 138 / 581 / 900 / 1,878 / 2,097 | No | CC BY 4.0 | Real grade labels for RQ4. Normal beans are not boxed, so per-bean labels need segmentation |
| amadea_types | Same group | Photos | 80 | blackbeans 48, fungus 26, parchment 9, broken 6 | No | CC BY 4.0 | Small fine-grained extra |
| himawan_sni | Indonesia (labels in Indonesian) | 6000x4000 photos, several beans each | 700 (4,700 boxes) | kopi gelondong 2,350; biji cokelat 2,350 | No (v4) | CC BY 4.0 | SNI defect types: coffee cherry (weight 1) and brown bean (1/4). Defect classes only |

## Other candidates

| ID | Notes | Status |
| --- | --- | --- |
| ws_coffee_grade | 552 source images (exported 1,214, augmented); insect, good, break. 84 sources cross splits | Downloaded; decide at G3 |
| Kaggle sujitraarw 17 defects (original) | Original of gcb_sca, 80 MB, licence Unknown | Download via Kaggle API when credentials are set; compare with gcb_sca |
| MDPI Agriculture 2026 dual-sided set | 12 classes, 9,600 images after augmentation; hosting not found | Check the paper's data statement |

## Not suitable

| Dataset | Reason |
| --- | --- |
| Cor Jesu College green-coffee-bean-quality | Every version tiled, augmented and grayscale; quality grades, not defects |
| Kaggle "Coffee Bean Dataset" (roast levels) | No defects |
| Mendeley FTIR spectra | Not images |
| CBD, Mendeley 10.17632/52877z55vr.1 (Kerala) | Indian size and commercial grades, not defect labels |
| Kaggle ardiyanto24 coffee-bean-classification | Same four classes as USK-Coffee; likely a re-upload |
| ws-kfoki/green_beans-2 | Same images as ws_green_beans with merged classes |
| Zenodo 7085168 | Paper PDF, not a dataset |
| Roboflow byne-gudda-estate/arabica-washed (+ -v8) | Same four classes as USK with ~2,000 each; almost certainly USK re-annotated (segmentation). Not independent |
| Roboflow USK-Coffe mirrors (norak, coffee-vhnrv, bean-izhxw, ...) | Copies of USK-Coffee |
| Roboflow proyectocafeunl | Coffee leaf varieties, not beans |
| Gope et al. 2025 Bangladesh set | No data statement; skipped by decision |

## Label map issue found
The Gope Roboflow project `coffeebean` has only defect classes (black, broken, sour, fade). Normal and
peaberry beans for the Gope domain come from `g_p_bean` (same workspace, 640x640). Whether both sets
share one imaging setup must be checked visually before they are merged (G3).
GCB, Himawan and Amadea have no normal-bean class, so they enter the fine-grained task and the
defect-type error analysis, not the binary task, unless normal beans are segmented from the photos.
