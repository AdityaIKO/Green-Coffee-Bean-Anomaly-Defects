# Fine-grained task: which defect classes survive a change of dataset

Models: best fine-tuned = Swin-T, best frozen = CLIP ViT-B/16 (frozen + linear) (highest mean shared-class macro F1
on unseen datasets; fine_model_choice.csv). Classes scored on the classes shared by the source model and
the target, argmax over the shared classes, as in the paper. Recall is the share of beans of a class that
the model puts in that class.

## Swin-T: classes from most to least robust (mean recall on unseen datasets)

| Class | Recall in-dataset | Recall unseen | Drop (points) | Unseen cells | Beans scored |
|---|---|---|---|---|---|
| Dried cherry | 99.0 | 64.7 | 34.3 | 6 | 4,826 |
| Other defect | 81.4 | 63.5 | 17.9 | 2 | 725 |
| Normal | 81.0 | 60.7 | 20.2 | 2 | 327 |
| Sour or brown | 91.4 | 56.9 | 34.5 | 10 | 12,817 |
| Black | 93.2 | 54.2 | 39.0 | 6 | 2,620 |
| Broken | 79.7 | 41.6 | 38.1 | 6 | 674 |

Main confusions on unseen datasets (largest wrong share per true class and pair, 20% or more):

- Gope to j4ckdev: sour or brown beans are called black in 84% of cases.
- Gope to GCB: broken beans are called sour or brown in 72% of cases.
- GCB to j4ckdev: dried cherry beans are called black in 67% of cases.
- GCB to j4ckdev: broken beans are called other defect in 66% of cases.
- j4ckdev to Gope: sour or brown beans are called broken in 64% of cases.
- j4ckdev to Gope: black beans are called sour or brown in 60% of cases.
- j4ckdev to GCB: sour or brown beans are called other defect in 59% of cases.
- GCB to j4ckdev: sour or brown beans are called other defect in 48% of cases.
- j4ckdev to GCB: black beans are called other defect in 48% of cases.
- j4ckdev to Himawan: dried cherry beans are called sour or brown in 46% of cases.
- j4ckdev to GCB: broken beans are called other defect in 46% of cases.
- GCB to Gope: broken beans are called sour or brown in 45% of cases.

## CLIP ViT-B/16 (frozen + linear): classes from most to least robust (mean recall on unseen datasets)

| Class | Recall in-dataset | Recall unseen | Drop (points) | Unseen cells | Beans scored |
|---|---|---|---|---|---|
| Dried cherry | 98.8 | 80.2 | 18.7 | 6 | 4,826 |
| Other defect | 81.8 | 59.6 | 22.3 | 2 | 725 |
| Black | 88.7 | 50.4 | 38.3 | 6 | 2,620 |
| Normal | 83.3 | 50.2 | 33.1 | 2 | 327 |
| Sour or brown | 75.5 | 49.5 | 26.1 | 10 | 12,817 |
| Broken | 73.5 | 21.9 | 51.5 | 6 | 674 |

Main confusions on unseen datasets (largest wrong share per true class and pair, 20% or more):

- j4ckdev to GCB: broken beans are called other defect in 97% of cases.
- j4ckdev to GCB: sour or brown beans are called other defect in 94% of cases.
- j4ckdev to GCB: black beans are called other defect in 89% of cases.
- Gope to GCB: broken beans are called sour or brown in 84% of cases.
- Gope to j4ckdev: sour or brown beans are called black in 83% of cases.
- j4ckdev to Gope: black beans are called normal in 78% of cases.
- GCB to j4ckdev: sour or brown beans are called black in 75% of cases.
- Gope to j4ckdev: broken beans are called sour or brown in 75% of cases.
- GCB to Gope: broken beans are called sour or brown in 73% of cases.
- j4ckdev to Gope: broken beans are called normal in 56% of cases.
- j4ckdev to Gope: sour or brown beans are called normal in 51% of cases.
- Gope to j4ckdev: normal beans are called black in 51% of cases.

## Pairs chosen for the paper

- Close pair (smallest drop): GCB to Himawan, 2 shared classes, chance-corrected balanced accuracy 0.76 (drop 0.07 from the source's in-dataset score).
- Distant pair (largest drop): j4ckdev to GCB, 5 shared classes, chance-corrected balanced accuracy 0.28 (drop 0.65 from the source's in-dataset score).
- Label-definition shift (Gope pair): j4ckdev to Gope, 4 shared classes, chance-corrected balanced accuracy 0.17 (drop 0.77 from the source's in-dataset score).
