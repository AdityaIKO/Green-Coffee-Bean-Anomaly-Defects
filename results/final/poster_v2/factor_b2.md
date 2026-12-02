# B2 factor runs against the wave-1 Gope baseline

Gope v2 source, same backbone and seeds (1-3). In-dataset: Gope v2 test (37 good, 255 defects). Unseen: mean over USK and j4ckdev (all beans)
and WS (v2 test scenes). Differences are paired: both sides use the same 2,000 group-bootstrap draws. Balanced accuracy in %.

| Variant | Model | In-dataset (baseline) | Difference [95% CI] | Unseen (baseline) | Difference [95% CI] | Unseen good kept, change | Unseen defects found, change |
|---|---|---|---|---|---|---|---|
| Bean-only images | DINOv2-B | 94.1 (94.6) | -0.5 [-2.8, +1.9] | 58.9 (52.8) | +6.1 [+5.2, +6.9] | +16.3 [+14.5, +17.8] | -4.2 [-5.0, -3.5] |
| Bean-only images | ResNet-50 | 94.5 (92.5) | +2.0 [-1.2, +6.0] | 57.6 (49.3) | +8.3 [+5.0, +10.0] | +7.1 [+0.3, +9.5] | +9.6 [+5.6, +13.0] |
| Background-only images | DINOv2-B | 57.9 (94.6) | -36.6 [-42.1, -30.7] | 55.6 (52.8) | +2.8 [+1.0, +4.9] | +17.1 [+12.6, +20.7] | -11.4 [-14.0, -8.8] |
| Background-only images | ResNet-50 | 67.4 (92.5) | -25.1 [-32.0, -18.0] | 51.3 (49.3) | +2.1 [-1.4, +3.9] | -11.2 [-17.7, -9.0] | +15.3 [+11.3, +18.8] |
| Strong augmentation | DINOv2-B | 93.1 (94.6) | -1.4 [-3.8, +0.7] | 57.0 (52.8) | +4.2 [+3.5, +4.8] | +10.4 [+9.3, +11.6] | -2.0 [-2.6, -1.5] |

The intervals cover test-bean sampling only, not training seeds. Strong augmentation was run for DINOv2-B only.
