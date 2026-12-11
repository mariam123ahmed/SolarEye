# Work Package M04 — Member 4: Segmentation/Morphology Ablations & Test Failure Analysis

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 3 Passes)**
> **Phase / Milestone:** Phase 3 — Milestone 4 (Results Frozen & Final Submission — Weeks 13–14)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 4 complete until Gate 3 (`m3-stages-working`) passes. Run all 5 segmentation/morphology ablations **strictly on `data/splits/dev_manifest.csv` BEFORE the Member 1 freeze**, and run the `>= 20`-image Failure Analysis **ONLY AFTER Member 1 freezes configs and generates held-out `test_manifest.csv` predictions**!
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = 1,000 train; `test_manifest.csv` = 500 held-out test).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 3 (`m3-stages-working`) passes and branch `feature/m04-seg-morph-ablations` using `dev_manifest.csv` (1,000 official MSPS train) only.
- [ ] **(Planned — Future Phase)** Run Global vs `otsu_threshold_numpy` vs Adaptive thresholding ablation in `experiments/ablation_seg_morph.py`.
- [ ] **(Planned — Future Phase)** Run 3 SE sizes (`3x3, 5x5, 7x7`) $\times$ 2 SE shapes (`rect, ellipse`) grid using pure NumPy `binary_erosion_numpy` & `binary_dilation_numpy`.
- [ ] **(Planned — Future Phase)** Run with-vs-without morphology, `Opening->Closing` vs `Closing->Opening`, and busbar line-suppression vs crack preservation ablations.
- [ ] **(Planned — Future Phase)** Verify `python -m unittest tests/test_segmentation.py tests/test_morphology.py -v` and log dev ablations to `experiments/experiment_log.csv` before Member 1 freeze.
- [ ] **(Planned — Future Phase)** After Member 1 tags `m4-config-frozen` and produces test predictions, branch `feature/m04-failure-analysis`.
- [ ] **(Planned — Future Phase)** Implement `export_worst_failures` in `src/evaluate.py` on `>= 20` worst `test_manifest.csv` (500 test) images with intermediate stage montages.
- [ ] **(Planned — Future Phase)** Categorize failures, name the single most frequent failing stage, and document 1 concrete fix proposal (strictly separate from frozen score).
- [ ] **(Planned — Future Phase)** Draft Segmentation, Morphology & Failure Analysis IEEE sections (`report/sections/seg_morph_failures.md`).
- [ ] **(Planned — Future Phase)** Open PRs and obtain peer approval from **Member 1** (Primary) & **Member 2** (Secondary).

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 4 |
| **Role** | Segmentation/Morphology Ablations, Held-Out Test Failure Analysis & Report Authoring |
| **Primary Deliverables (M4)** | 5 dev-set segmentation/morphology ablations, `src/evaluate.py` failure analysis on `>= 20` worst test images grouped by failure category with intermediate-stage montages, 1 post-freeze concrete fix proposal (reported strictly separately from frozen score), Segmentation/Morphology/Failure Analysis IEEE sections |
| **Peer Reviewers** | Member 1 (Primary — freeze integrity & separate fix reporting), Member 2 (Secondary — upstream noise/restoration failure attribution) |

---

## 2. Milestone Objectives

Milestone 4 locks down the best segmentation & morphology pipeline on dev data before freeze, then performs deep, honest scientific failure analysis on the frozen held-out test set:
1. Run **5 mandatory dev-set ablations** prior to config freeze:
   - **3 thresholding methods:** Global vs Otsu vs Adaptive thresholding.
   - **3 SE sizes (`3x3, 5x5, 7x7`) $\times$ 2 SE shapes (`rect`, `ellipse`)** morphology grid.
   - **With vs without morphology** ablation on Pipeline C.
   - **Opening $\to$ Closing vs Closing $\to$ Opening** order ablation.
   - **Busbar/finger line-suppression vs crack preservation** ablation (Hough/directional line masking).
2. Recommend final segmentation, morphology, and decision-rule settings to Member 1 before `m4-config-frozen`.
3. **Post-Freeze Failure Analysis (`src/evaluate.py`):** On the frozen held-out test set outputs:
   - Extract **$\ge 20$ worst test images** (lowest IoU / highest count or area error).
   - Group failures into explicit **failure categories** with intermediate-stage visual grids (Input -> Enhanced -> Restored -> Raw Seg -> Morphology -> Prediction vs GT).
   - Name the **single most frequent failing stage** quantitatively.
   - Propose (and optionally prototype on dev/test as a clearly labeled *Unfrozen Diagnostic Experiment*) **1 concrete classical DIP fix**, keeping it strictly separate from the frozen Pipeline C score.
4. Draft **Segmentation, Morphology, Measurement & Failure Analysis** sections of the IEEE report.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M4 (Member 4) |
| :--- | :--- | :--- |
| **Page 1** | Classical DIP Constraint | Pure classical ablations and failure remediation; zero ML/DL fallback. |
| **Page 6** | Segmentation, Morphology & Measurement | Thresholding, SE size/shape sensitivity, opening/closing order, busbar separation, CC measurements. |
| **Page 8** | Ablation Studies & Failure Analysis | Mandatory ablations on dev set; `>= 20` worst test cases categorized with stage visuals, root failing stage, and 1 proposed fix (kept separate from frozen score!). |
| **Page 9** | Technical Report | Honest error analysis & limitations section inside 8–10 page IEEE PDF. |
| **Page 10** | Pitch & Defense | Present concrete worst-case failure examples and scientific explanation during pitch/defense. |
| **Page 11** | Grading Rubric | Segmentation & Morphology (20%), Failure Analysis & Scientific Rigor (15%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 3 Passed (`m3-stages-working`) | All | Milestone 3 | `src/segmentation.py` and `src/morphology.py` complete with all 4 NumPy ops passing tests. |
| Pre-Freeze Window | Member 1 | Early Week 13 | All 5 dev-set ablations MUST merge before `m4-config-frozen`. |
| Frozen Test Predictions | Member 1 | Mid Week 13 | Failure analysis (`>= 20` worst images) runs strictly on frozen Pipeline C test outputs. |

---

## 5. Detailed Implementation Tasks

1. **Five Pre-Freeze Dev-Set Ablations (`experiments/ablation_seg_morph.py`):**
   - **Ablation 1 (Thresholding):** Global ($T=127$) vs `otsu_threshold_numpy` vs `adaptive_threshold` on dev set.
   - **Ablation 2 (SE Grid $3 \times 2$):** `ksize in {3, 5, 7}` $\times$ `shape in {"rect", "ellipse"}` on dev set.
   - **Ablation 3 (With vs Without Morphology):** Raw Pipeline C segmentation vs tuned morphology (`opening`, `closing`, `fill_holes`, `remove_small_objects`).
   - **Ablation 4 (Order Study):** `Opening -> Closing` vs `Closing -> Opening` (quantify false-speck merging vs broken-crack bridging via IoU & Count Error).
   - **Ablation 5 (Busbar Suppression):** With vs without `suppress_busbars_hough` / directional line suppression (False-Positive Rate on conductive busbars vs Recall on hairline cracks).
2. **Post-Freeze Held-Out Failure Analysis (`src/evaluate.py`):**
   - Rank all test images by ascending IoU (and flag large Count Error / Area Error outliers); select the **$\ge 20$ worst test images**.
   - Export multi-stage visual montages for all $\ge 20$ images into `experiments/figures/failure_analysis/`.
   - Classify each failure into a taxonomy (e.g., *Cat A: Busbar/Finger Misclassification*, *Cat B: Uneven Illumination Shadow*, *Cat C: Hairline Crack Missed / Over-Eroded*, *Cat D: Broken Crack Over-Counted*, *Cat E: Border/Cell-Margin Artifact*) and count which pipeline stage (`Enhancement`, `Restoration`, `Segmentation`, `Morphology`) caused the primary error most frequently.
   - Formulate **1 concrete classical fix** (e.g., multi-scale directional closing or cell-ROI border masking), optionally evaluate it in a clearly labeled `unfrozen_fix_proposal` table **strictly separate** from the frozen score.

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Create** | `experiments/ablation_seg_morph.py` | Reproducible dev-set scripts for all 5 segmentation/morphology ablations. |
| **Create** | `experiments/results/m04_seg_morph_ablations.csv` | Aggregated 5-ablation summary table. |
| **Implement / Update** | `src/evaluate.py` (failure analysis hooks) | `export_worst_failures(...)` generating `>= 20` multi-stage failure montages & failure CSV. |
| **Create** | `experiments/results/failure_analysis_top20.csv` | Tabulated >=20 worst test images, IoU, count error, failure category, primary failing stage. |
| **Update (Append)** | `experiments/experiment_log.csv` | Log all 5 dev-set ablations + separate post-freeze diagnostic run (if tested). |
| **Draft** | `report/sections/seg_morph_failures.md` (or `.tex`) | Draft Segmentation, Morphology, Measurement & Failure Analysis IEEE sections. |

---

## 7. Proposed Function Signatures

```python
# experiments/ablation_seg_morph.py
def run_threshold_ablation(dev_manifest: Path, base_cfg: dict) -> pd.DataFrame: ...
def run_se_grid_ablation(
    dev_manifest: Path,
    base_cfg: dict,
    sizes: tuple[int, ...] = (3, 5, 7),
    shapes: tuple[str, ...] = ("rect", "ellipse"),
) -> pd.DataFrame: ...
def run_morphology_presence_and_order_ablation(
    dev_manifest: Path, base_cfg: dict
) -> pd.DataFrame: ...
def run_busbar_suppression_ablation(dev_manifest: Path, base_cfg: dict) -> pd.DataFrame: ...

# src/evaluate.py (failure analysis)
def export_worst_failures(
    per_image_df: pd.DataFrame,
    stages_by_id: dict[str, dict],
    output_dir: Path,
    top_k: int = 20,
) -> pd.DataFrame: ...
```

---

## 8. Input / Output Contracts

| Artifact / Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| `experiments/ablation_seg_morph.py` | `dev_manifest.csv` ONLY (`uint8 [0,255]` images, `uint8 {0,1}` masks) | `DataFrame` + appended rows in `experiments/experiment_log.csv`. |
| `export_worst_failures` | Frozen `test_manifest.csv` per-image DataFrame (`top_k >= 20`) | `failure_analysis_top20.csv` + `top_k` stage-montage PNGs (RGB converted). |

---

## 9. Mathematical Background

1. **Morphological Opening vs Closing Order Trade-off:**
   - **Opening $\to$ Closing:** $(A \circ B) \bullet B$ first removes isolated small foreground noise specks (`< B`), preventing them from fusing during subsequent closing, then bridges narrow crack breaks.
   - **Closing $\to$ Opening:** $(A \bullet B) \circ B$ first merges nearby specks into larger blobs, which then survive opening as false positives!
2. **Segmentation & Count Metrics:**
   $$\text{IoU} = \frac{|A \cap B|}{|A \cup B|}, \quad \text{Dice} = \frac{2|A \cap B|}{|A| + |B|}, \quad \text{Area Error} = \frac{|N_{\text{pred}} - N_{\text{gt}}|}{N_{\text{gt}} + \epsilon}, \quad \text{Count Error} = |C_{\text{pred}} - C_{\text{gt}}|$$

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for export_worst_failures
def export_worst_failures(per_image_df, stages_by_id, output_dir, top_k=20):
    assert top_k >= 20
    worst = per_image_df.sort_values(by=["iou", "dice"], ascending=[True, True]).head(top_k)
    output_dir.mkdir(parents=True, exist_ok=True)
    for _, row in worst.iterrows():
        img_id = row["image_id"]
        stages = stages_by_id[img_id]
        # Plot 2x3 grid: Raw, Enhanced, Restored, Raw Seg, Refined Morph, Overlay vs GT
        # Save to output_dir / f"fail_{img_id}_iou_{row['iou']:.3f}.png"
    return worst
```

---

## 11. NumPy Implementation Requirements

Member 4 retains and exercises all 4 pure NumPy implementations from M3 (`otsu_threshold_numpy`, `sobel_gradients_numpy`, `binary_erosion_numpy`, `binary_dilation_numpy`) across the 5 dev-set ablations (specifically across $3\times 3, 5\times 5, 7\times 7$ `rect` and `ellipse` SEs!).

---

## 12. Library Equivalence Checks

- Verify `binary_erosion_numpy` and `binary_dilation_numpy` maintain exact `np.array_equal` parity against `cv2.erode`/`cv2.dilate` (`BORDER_CONSTANT, borderValue=0`) and `skimage.morphology` across **all 6 SE grid combinations** (`{3, 5, 7} x {"rect", "ellipse"}`).
- Verify `otsu_threshold_numpy` and `sobel_gradients_numpy` continue passing `cv2` equivalence checks.

---

## 13. Hand-Calculation Examples

### Example A: Opening->Closing vs Closing->Opening on a 5x5 Mask + Size & IoU Math
- Using a $5 \times 5$ binary mask ($N=5$) and a $3 \times 3$ SE ($F=3$, padding $P=1$, stride $S=1$):
  $$\text{Output size} = \frac{5 - 3 + 2(1)}{1} + 1 = 5.$$
- Consider a $5 \times 5$ mask containing a 1-pixel noise speck at `(1, 1)` adjacent to a 1-pixel gap before a $2 \times 2$ crack block, and ground truth $B$ consisting only of the $2 \times 2$ block plus 1 missing bridge pixel ($|B| = 5$):
  - **Without morphology:** $|A| = 5$ (4 crack + 1 speck), $|A \cap B| = 4 \implies \text{IoU} = \frac{4}{5 + 5 - 4} = \frac{4}{6} = 0.6667$, `defect_count = 2` (`Count Error = 1`).
  - **Closing $\to$ Opening:** Closing bridges the speck `(1,1)` to the crack block, creating a false 6-pixel blob that survives opening: $|A| = 6, |A \cap B| = 5 \implies \text{IoU} = \frac{5}{6} = 0.8333$.
  - **Opening $\to$ Closing:** Opening erases the isolated 1-pixel speck `(1,1)` first, leaving the clean crack region (`4` pixels): $|A| = 4, |A \cap B| = 4 \implies \text{IoU} = \frac{4}{5} = 0.8000$, `defect_count = 1` (`Count Error = 0`!).
- **PSNR link:** Upstream restoration with $\text{MSE} = 10.0$ ($\text{PSNR} = 10\log_{10}(255^2 / 10) = 38.1308\text{ dB}$) reduces isolated speckles before thresholding, lowering the load on morphological opening.

---

## 14. Required Experiments

1. **Thresholding Method Ablation (E-M4-4A):** Global ($127$) vs Otsu vs Adaptive on dev set.
2. **Morphology SE Size $\times$ Shape Grid (E-M4-4B):** `3x3, 5x5, 7x7` $\times$ `rect, ellipse` on dev set.
3. **With vs Without Morphology Ablation (E-M4-4C):** Pipeline C raw mask vs morphological refinement on dev set.
4. **Opening $\to$ Closing vs Closing $\to$ Opening Order Ablation (E-M4-4D):** Compare IoU & Count Error on dev set.
5. **Busbar Suppression vs Crack Preservation Ablation (E-M4-4E):** With vs without Hough/directional line suppression on dev set.
6. **Post-Freeze Failure Analysis (E-M4-4F):** Inspect $\ge 20$ worst held-out test images, group by category, name most frequent failing stage, and propose + optionally test 1 concrete fix (kept strictly separate from frozen test score).

---

## 15. Required Tables & Visualizations

1. **Table M4-4.1:** Five-Ablation Summary Table (Thresholding, SE $3\times 2$ Grid, Morph On/Off, Order Study, Busbar Suppression).
2. **Table M4-4.2:** Post-Freeze Failure Taxonomy Table ($\ge 20$ worst test images grouped by category + count per failing stage).
3. **Table M4-4.3:** *(Separate Box/Table)* Frozen Test Score vs Unfrozen Proposed Fix Diagnostic Comparison.
4. **Figure M4-4.1:** Multi-Stage Failure Montages (`>= 20` worst test cases saved in `experiments/figures/failure_analysis/`, top 4–6 representative categories shown in IEEE report).

---

## 16. Unit Tests & Acceptance Criteria

- All M3 `tests/test_segmentation.py` and `tests/test_morphology.py` pass across all $3\times 2$ SE combinations.
- Failure analysis script verifies `len(worst_df) >= 20` and saves all intermediate stage montages with valid RGB rendering.
- Frozen test CSV and report tables remain completely unmodified by any post-freeze fix diagnostic run.

---

## 17. Expected GitHub Branch Names

- `feature/m04-seg-morph-ablations`
- `feature/m04-failure-analysis`

---

## 18. Suggested Meaningful Commit Messages

- `exp(m04): run thresholding, SE grid, order, and busbar ablations on dev`
- `feat(evaluate): add export_worst_failures >=20 test failure analyzer`
- `exp(m04): generate categorized >=20 worst test failure montages`
- `docs(report): draft segmentation, morphology, and failure analysis sections`

---

## 19. Pull Request Checklist

- [ ] All 5 dev ablations ran strictly on `dev_manifest.csv` BEFORE Member 1 config freeze.
- [ ] Failure analysis inspects `>= 20` worst held-out test images with stage-by-stage visuals.
- [ ] Single most frequent failing stage is explicitly named and backed by failure counts.
- [ ] Proposed concrete fix (if tested) is strictly separated from the frozen test score table.
- [ ] Lines `<= 95` chars; reviewed by Member 1 and Member 2.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 1 (verifies pre-freeze timing of 5 ablations and strict separation between frozen score and post-freeze fix proposal).
- **Secondary Reviewer:** Member 2 (audits failure attribution between Restoration/Frequency vs Segmentation/Morphology).

---

## 21. Report-Section Responsibilities

In Milestone 4, Member 4 finalizes:
- **Section III-D (Segmentation, Busbar Suppression, Morphology & Measurement)**
- **Section V-C (Segmentation & Morphology Ablation Studies)**
- **Section V-D (Held-Out Failure Analysis on $\ge 20$ Worst Cases & Concrete Future Fix)**

---

## 22. Common Implementation Mistakes

1. **Overwriting the frozen test score with the proposed fix:** The #1 scientific integrity violation in Milestone 4! Always keep the frozen Pipeline C score intact and report any post-failure-analysis fix in a clearly marked *Diagnostic / Future Work* comparison.
2. **Listing fewer than 20 worst cases or skipping intermediate stages:** The spec/plan requires `>= 20` worst test cases with intermediate stage images so you can prove *which* stage failed (e.g., adaptive threshold lost a hairline crack vs morphology over-eroded it).
3. **Using a `7x7` opening on 1–2 pixel wide cracks:** A `7x7` opening annihilates thin EL cracks! Document why smaller opening (`3x3`) + directional/moderate closing preserves cracks while removing speckle noise.
4. **Conflating cell-region denominator vs full-image denominator in area %:** Keep denominator definition identical across all experiments.

---

## 23. Likely Individual Defense Questions

1. *Own work:* Walk through your `>= 20` worst test failures—which failure category occurred most often, and which exact stage caused it?
2. *Own work:* Explain why `Opening -> Closing` behaved differently from `Closing -> Opening` on noisy EL defect masks.
3. *Own work:* Describe your 1 concrete post-freeze fix proposal and why it is reported separately from the frozen test score.
4. *Full pipeline:* How do Member 3's contrast enhancement and Member 2's restoration directly affect your adaptive threshold `C` offset and morphological small-object removal?

---

## 24. Definition of Done

- [ ] Gate 3 verified passed prior to M4 work.
- [ ] All 5 dev-set segmentation/morphology ablations completed and logged before Member 1 config freeze.
- [ ] Frozen segmentation/morphology parameters locked in `configs/pipeline_c.yaml`.
- [ ] Held-out failure analysis completed on `>= 20` worst test images with categorized montages, named top failing stage, and 1 concrete fix proposal (strictly separated from frozen score).
- [ ] Segmentation, Morphology & Failure Analysis report sections drafted and integrated.
- [ ] PRs reviewed by Member 1 & Member 2 and merged to `main`.
