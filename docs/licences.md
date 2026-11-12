# Licence log

Checked on 2026-11-12. "Release images" means whether our public package may include image files.
For every dataset we release only code, split files and the label map unless this table says yes.

| Dataset ID | Source | Licence as stated | Where it is stated | Release images? | Notes |
| --- | --- | --- | --- | --- | --- |
| usk_coffee | coffee.comvislab-usk.org (Febriana et al. 2022) | No licence stated | Project site says the dataset "is open for everyone" and asks users to cite the technical report. The README (bit.ly/USK-Coffee-README, notepad.pw) describes folders and counts only. The zips contain no README or licence file. | No | Use for experiments; release split files and image IDs only. Cite Febriana et al. 2022. Contact: Dr. Kahlil Muchtar. |
| gope_coffeebean | Roboflow Universe, hira-lal-gope/coffeebean-dwr6t v11 | CC BY 4.0 | Roboflow project metadata (uploaded by the Gope group workspace) | Allowed by licence; we still release split files only to keep the package small | Attribute Gope et al. 2024. |
| gope_gpbean | Roboflow Universe, hira-lal-gope/g_p_bean v3 | CC BY 4.0 | Roboflow project metadata | As above | Same workspace as gope_coffeebean. |
| gcb_sca | Roboflow Universe, green-coffee-bean-defects/gcb-defect-detection | Roboflow page says CC BY 4.0, but the upload is a third-party copy. The original is Kaggle "Coffee Green Bean with 17 Defects (original)" by Sujitra.arw (Arwatchananukul et al. 2024, Mae Fah Luang University), where the licence is "Unknown". | Roboflow metadata; Kaggle dataset API | No | Treat as licence unknown. Cite Arwatchananukul et al. 2024 as the data source. Prefer the Kaggle original once Kaggle access is set up. |
| ws_green_beans | Roboflow Universe, ws-kfoki/green_beans-9dpn9 v1 | CC BY 4.0 | Roboflow project metadata | Allowed by licence; split files only | Origin and camera not stated. Uploader-asserted licence. |
| ws_coffee_grade | Roboflow Universe, ws-kfoki/coffee-grade-h3okf v1 | CC BY 4.0 | Roboflow project metadata | Split files only | Candidate only. |
| amadea_* (5 grade sets + types) | Roboflow Universe, vania-amadea-bjyua/* | CC BY 4.0 | Roboflow project metadata | Split files only (large photos) | Linked to Amadea et al. 2024. |
| himawan_sni | Roboflow Universe, nur-muhammad-himawan/arabica-green-coffee-bean-defect v4 | CC BY 4.0 | Roboflow project metadata | Split files only | Indonesian labels (kopi gelondong, biji cokelat). |
| j4ckdev_colombia | GitHub J4ckDev/GreenCoffeeBeansDataset (commit dbf38e4) | CC BY-NC-SA 4.0 | LICENSE file and README in the repository | No | Non-commercial, share-alike. Fine for academic experiments. Do not redistribute images in a package under a different licence. |
| cor_jesu_quality | Roboflow Universe, cor-jesu-college/green-coffee-bean-quality | CC BY 4.0 | Roboflow metadata | Not downloaded | Excluded: every version is tiled, augmented and grayscale. No raw version. |
| gope_bangladesh | Gope et al. 2025, AIMS Agric. Food | No data statement | Article page | Not used | Skipped by Aditya's decision on 2026-11-12. No email to be sent. |

Uploader-asserted licences on Roboflow are recorded as stated. Where we know the original author is
different from the uploader (gcb_sca), the original source's terms take priority.
