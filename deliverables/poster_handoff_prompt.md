# Standalone Handoff Prompt: A1 Minimalist Academic Poster Design

Copy and paste the entire prompt below into a fresh chat session to generate the A1 academic poster layout, copy, and print-ready assets.

---

```markdown
You are tasked with designing and building a **publication-grade A1 academic poster** (594 mm × 841 mm portrait or 841 mm × 594 mm landscape — recommend portrait 3-column grid unless data density favors landscape) with a **minimalist, high-contrast scientific aesthetic** for the research project:

**Project Title:** Green Coffee Bean Defect Classification Under Cross-Dataset Shift

## 1. Mandatory Files & Git Context to Inspect First

Before writing any poster copy or generating layout files, read the following local files inside the repository root (`Green Coffee Bean Defect Detection Under Dataset Shift/`):

1. **Git baseline & commit context:**
   - Local `main` is at commit **`3bfd748`** (*"Consistency panel: per-seed table, seed-paired signs, single seeds on the figure"*). Verify via `git show --stat 3bfd748`.
   - Note that `integrate/team-runs` (`37cdfea`) holds audited teammate B1/B2 runs, `consistency-v2` (`a1a94ad`) holds the v2 consistency supplement worktree, and `origin/exp/consistency-code` (`7d02313`) holds teammate T1/T2 consistency/perturbation reports.

2. **Consistency supplement & multi-seed stability (commit `3bfd748`):**
   - `results/final/consistency/consistency_panel.md`
   - `results/final/consistency/consistency_seeds.csv`
   - `results/final/consistency/consistency_panel.csv`
   - `results/final/consistency/consistency_differences.csv`
   - `results/final/consistency/poster_consistency.png` (and `.pdf`)

3. **v2 Main Benchmark, Factor Studies & Options Ladder:**
   - `results/final/poster_v2/REPORT.md`
   - `results/final/poster_v2/FINDINGS.md`
   - `results/final/poster_v2/TEAM_AUDIT.md`
   - `results/final/poster_v2/factor_b2.md`
   - `results/final/poster_v2/ladder.md`
   - `results/final/poster_v2/poster_numbers.md`
   - `results/final/poster_v2/fig_options_by_target.png`
   - `results/final/poster_v2/poster_table.png`

4. **Teammate Experiment Reports (`./data/teammates_experiments/`):**
   - `data/teammates_experiments/B1_REPORT_3seeds.md` (B1 pooled LODO DINOv2-B/14 across 3 seeds)
   - `data/teammates_experiments/B2_REPORT_integrated.md` (B2 background-only, masked, strongaug, and PatchCore P95)
   - `data/teammates_experiments/T1_REPORT_FINAL.md` (T1 `light_noise_bgcrop`, A/C/D × 3 seeds)
   - `data/teammates_experiments/T2_REPORT.md` (T2 `light_noise`, C/D × 3 seeds)
   - `data/teammates_experiments/PERTURBATION_SUMMARY.md` (USK test perturbation drift across dark/bright/noise)
   - `data/teammates_experiments/SMOKE_TEST_REPORT.md` & `TEAMRUNS_EXECUTION_SUMMARY.md`

5. **Synthesized Deliverables:**
   - `deliverables/thesis_report.docx`
   - `deliverables/experiment_synthesis.ipynb`

---

## 2. Minimalist A1 Poster Structure & Design Rules

Enforce strict minimalist academic poster principles:
- **Word budget:** Keep total body text under **350–450 words**. Replace paragraphs with punchy 1-line bullet points (max 10–14 words per bullet) and bold headline takeaways.
- **Typography & Spacing (A1 @ 300 DPI or vector PDF/SVG/HTML→PDF):**
  - Title: 72–88 pt bold sans-serif; Subtitle / Authors / Affiliation: 32–38 pt.
  - Section headers: 36–42 pt; Body bullets & figure captions: 22–26 pt; Footnotes / table captions: 18–20 pt.
  - Leave **≥ 30% whitespace** (generous margins ≥ 25 mm, clear column gutters ≥ 18 mm, zero cramped borders).
- **Color Palette:** Clean off-white/white canvas (`#FFFFFF` / `#F8F9FA`), deep espresso/charcoal ink (`#1B1F23`), muted slate secondary text (`#4A5568`), and at most **one** restrained accent color (e.g., roasted coffee amber `#9C5A25` or forest green `#1F5E3B`) — ensuring embedded black-and-white figures (`poster_consistency.png`, `poster_table.png`) integrate seamlessly.
- **3-Column Flow (Top Banner → 3 Columns → Bottom Takeaway Strip):**
  - **Top Banner:** Title, research question tags (RQ1 Shift Magnitude · RQ2 Shift Factors · RQ3 Label-Free & Few-Shot Adaptation), 3 giant KPI callouts (`23–37 pp` shift drop · `90% / 75%` good/defect with 0 defect labels · `2.0 pp` seed range with AugMix+JSD).
  - **Column 1 — The Problem & Shift Diagnosis (RQ1 & RQ2):**
    - Headline: Single-source models lose **23.1–37.0 pp** balanced accuracy on unseen farms (9 pairs, 8 models; WS kept strictly unseen).
    - Bullet summary of **B2 Factor Analysis** (Gope v2 source, 3 seeds): bean-only masking improves unseen BA (**+6.1 pp** DINOv2-B, **+8.3 pp** ResNet-50), yet leaves a **34.7–37.2 pp** gap; background-only retains above-chance Gope signal (**67.4%** ResNet-50, **57.9%** DINOv2-B), while logit margins shift positive across domains (causing defect over-prediction).
  - **Column 2 — Adaptation Options Ladder (RQ3: B1 Pooled + B2 PatchCore + Few-Shot):**
    - Embed **`results/final/poster_v2/fig_options_by_target.png`** and/or **`results/final/poster_v2/poster_table.png`** as the centerpiece visual.
    - Contrast the three practical regimes (without WS):
      1. *No adaptation:* 57.5% good kept / 82.4% defects found.
      2. *Good beans only (0 defect labels):* **Pooled DINOv2-B (B1) + P90 good-bean cut-off (100 good beans)** → **89.6% good kept / 75.2% defects found (82.4% BA)**; **PatchCore DINOv2-B (B2, P95)** → **96.2% good kept / 61.5% defects found (78.8% BA)**, though WS remains hard (**59.6% BA**).
      3. *25 + 25 labeled beans:* **93.4% good kept / 87.1% defects found (90.3% BA)**; `k95` label requirement varies 15× by target (**10** beans/class on Gope vs **150** on USK).
  - **Column 3 — Consistency Regularization & Seed Stability (`3bfd748` + T1/T2):**
    - Embed **`results/final/consistency/poster_consistency.png`** prominently.
    - Highlight the 4-condition progression (ResNet-50, USK source, 3 seeds):
      - `A` (1 view): **63.5%** unseen BA (seed range **17.0** pp)
      - `C` (3 views): **68.8%** unseen BA (range **12.5** pp)
      - `D` (3 views + JSD λ=1): **72.3%** unseen BA (range **15.3** pp)
      - `B` (AugMix + JSD λ=12): **74.2%** unseen BA (**2.0** pp range; perturbation flips cut from ~18–20% to **7.9%**)
    - **Mandatory Statistical Caveat Callout Box:**
      - Explicitly distinguish **test-bean bootstrap 95% CIs** from **training-seed variance**: although bean-bootstrap CIs for `D − C`, `C − A`, and `B − C` exclude zero, **only `D − A` keeps a positive sign across all 3 seeds (`+7.6`, `+13.0`, `+5.8`)**, whereas `D − C` (`−12.8, +13.0, +10.4`), `C − A` (`+20.4, −0.0, −4.6`), and `B − C` (`−1.4, +12.1, +5.5`) flip signs.
      - Use strictly cautious framing: describe consistency loss as **"promising"** rather than definitively proven with `n = 3` seeds.

---

## 3. Deliverables Expected from the Poster Session

1. A print-ready A1 poster (vector PDF + high-DPI PNG preview) built via HTML/CSS→WeasyPrint/Playwright or ReportLab/Matplotlib with exact embedded figures (`poster_consistency.png`, `fig_options_by_target.png`, `poster_table.png`).
2. Visual self-inspection of the rendered PNG to confirm zero overlapping labels, legible A1 font hierarchy, aligned columns, and exact numerical consistency with `consistency_seeds.csv`, `REPORT.md`, and `TEAM_AUDIT.md`.
```
