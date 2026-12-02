# Perturbation robustness summary

USK **test** split (1143 crops), evaluated on the original image and under 9 fixed perturbations.
`p_defect` is the model’s defect probability; numbers are the **mean over 3 seeds** (std in parentheses).
Perturbations: dark ×0.8/0.6/0.4 · bright ×1.2/1.4/1.6 · Gaussian noise σ 0.02/0.05/0.10 (fixed seed 0).

Reading guide: **lower mean p_defect under dark/bright** is not inherently better — what matters is how far the
mean drifts from the `original` value (a stable model keeps predictions similar). Compare each row to its own `original` row.

## T1

| Perturbation | A (light_noise_bgcrop) | C (light_noise_bgcrop) | D (light_noise_bgcrop) |
|---|---|---|---|
| original | 0.265 (0.008) | 0.240 (0.005) | 0.252 (0.002) |
| dark 0.8 | 0.243 (0.008) | 0.231 (0.008) | 0.242 (0.005) |
| dark 0.6 | 0.208 (0.022) | 0.218 (0.011) | 0.231 (0.010) |
| dark 0.4 | 0.161 (0.025) | 0.183 (0.007) | 0.202 (0.025) |
| bright 1.2 | 0.477 (0.441) | 0.320 (0.434) | 0.348 (0.526) |
| bright 1.4 | 0.507 (0.463) | 0.333 (0.446) | 0.356 (0.535) |
| bright 1.6 | 0.523 (0.474) | 0.342 (0.452) | 0.361 (0.539) |
| noise 0.02 | 0.427 (0.403) | 0.294 (0.406) | 0.330 (0.504) |
| noise 0.05 | 0.422 (0.395) | 0.296 (0.406) | 0.330 (0.503) |
| noise 0.1 | 0.408 (0.374) | 0.302 (0.404) | 0.324 (0.487) |

**T1 drift from original (mean Δp_defect over seeds):**

| Perturbation | A | C | D |
|---|---|---|---|
| dark 0.8 | -0.022 | -0.010 | -0.010 |
| dark 0.6 | -0.057 | -0.023 | -0.021 |
| dark 0.4 | -0.104 | -0.057 | -0.051 |
| bright 1.2 | +0.213 | +0.080 | +0.095 |
| bright 1.4 | +0.243 | +0.093 | +0.104 |
| bright 1.6 | +0.259 | +0.102 | +0.109 |
| noise 0.02 | +0.163 | +0.054 | +0.078 |
| noise 0.05 | +0.158 | +0.056 | +0.077 |
| noise 0.1 | +0.143 | +0.062 | +0.071 |

## T2

| Perturbation | C (light_noise) | D (light_noise) |
|---|---|---|
| original | 0.251 (0.012) | 0.252 (0.012) |
| dark 0.8 | 0.241 (0.012) | 0.243 (0.017) |
| dark 0.6 | 0.233 (0.020) | 0.293 (0.126) |
| dark 0.4 | 0.235 (0.034) | 0.296 (0.217) |
| bright 1.2 | 0.358 (0.411) | 0.718 (0.248) |
| bright 1.4 | 0.362 (0.413) | 0.738 (0.231) |
| bright 1.6 | 0.363 (0.416) | 0.752 (0.218) |
| noise 0.02 | 0.355 (0.406) | 0.693 (0.269) |
| noise 0.05 | 0.361 (0.402) | 0.703 (0.260) |
| noise 0.1 | 0.379 (0.390) | 0.726 (0.237) |

**T2 drift from original (mean Δp_defect over seeds):**

| Perturbation | C | D |
|---|---|---|
| dark 0.8 | -0.010 | -0.009 |
| dark 0.6 | -0.018 | +0.041 |
| dark 0.4 | -0.016 | +0.044 |
| bright 1.2 | +0.107 | +0.466 |
| bright 1.4 | +0.111 | +0.485 |
| bright 1.6 | +0.113 | +0.500 |
| noise 0.02 | +0.105 | +0.441 |
| noise 0.05 | +0.110 | +0.451 |
| noise 0.1 | +0.128 | +0.474 |

---

## Notes
- Files: `results/teamruns/*/outputs/*/<run>_perturb.csv.gz` (long format: `crop_id, dataset, split, perturb_type, level, p_defect`).
- Every run contributes exactly 1143 × 10 = 11,430 rows; all values finite and within [0, 1] (verified).
- `p_defect` = sigmoid(logit_defect − logit_normal) from the model's original-image pipeline, applied to each perturbed image.
- No test data was used for training or model selection.
