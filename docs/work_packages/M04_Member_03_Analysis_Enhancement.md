# Work Package M04 — Member 3: Enhancement Ablations, Reproducible Figures & Report Sections

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 3 Passes)**
> **Phase / Milestone:** Phase 3 — Milestone 4 (Results Frozen & Final Submission — Weeks 13–14)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 4 complete until Gate 3 (`m3-stages-working`) passes. All enhancement parameter sweeps MUST run **strictly on `data/splits/dev_manifest.csv` BEFORE Member 1 freezes configs**!
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = 1,000 train; `test_manifest.csv` = 500 held-out test).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 3 (`m3-stages-working`) passes and work strictly on `dev_manifest.csv` (1,000 official MSPS train) before Member 1's freeze.
- [ ] **(Planned — Future Phase)** Branch `feature/m04-enhancement-ablations` from `main`.
- [ ] **(Planned — Future Phase)** Run 3 smoothing kernel sizes (`3x3, 5x5, 7x7`) study via pure NumPy `convolve2d_numpy` in `experiments/ablation_enhancement.py`.
- [ ] **(Planned — Future Phase)** Run gamma ($\{0.5, 0.7, 1.0, 1.4\}$) / contrast-stretching sweep vs `histogram_equalization_numpy` on `dev_manifest.csv`.
- [ ] **(Planned — Future Phase)** Run Pipeline C with-vs-without contrast enhancement ablation and log all results to `experiments/experiment_log.csv`.
- [ ] **(Planned — Future Phase)** Verify `python -m unittest tests/test_enhancement.py -v` and submit recommended enhancement config to Member 1 before freeze.
- [ ] **(Planned — Future Phase)** Branch `feature/m04-results-notebook` after Member 1 generates frozen test CSVs.
- [ ] **(Planned — Future Phase)** Populate `notebooks/02_results.ipynb` (`Restart & Run All` clean) exporting 300-DPI IEEE figures into `experiments/figures/`.
- [ ] **(Planned — Future Phase)** Draft Image Analysis & Spatial Enhancement IEEE sections (`report/sections/analysis_enhancement.md`).
- [ ] **(Planned — Future Phase)** Open PRs and obtain peer approval from **Member 1** (Primary) & **Member 4** (Secondary).

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 3 |
| **Role** | Spatial Enhancement Parameter Studies, Reproducible Figure Generation & Report Authoring |
| **Primary Deliverables (M4)** | Dev-set enhancement ablations (3 kernel sizes, gamma/contrast sweeps, with-vs-without contrast enhancement), populated `notebooks/02_results.ipynb` exporting 300-DPI IEEE figures, Image Analysis & Spatial Enhancement IEEE report sections |
| **Peer Reviewers** | Member 1 (Primary — config freeze & figure reproducibility), Member 4 (Secondary — enhancement impact on segmentation IoU) |

---

## 2. Milestone Objectives

Milestone 4 empirically justifies SolarEye's spatial enhancement choices on the dev set prior to the freeze and automates every publication figure in `notebooks/02_results.ipynb`:
1. Execute **3 dev-set enhancement parameter & ablation studies** before the test freeze:
   - **3 smoothing kernel sizes** (`3x3, 5x5, 7x7`) for Gaussian/mean smoothing (measuring PSNR/edge sharpness vs downstream segmentation IoU).
   - **Gamma & contrast-stretching parameter sweep** (e.g., $\gamma \in \{0.5, 0.7, 1.0, 1.4\}$ and percentile bounds `(1, 99)`, `(2, 98)`, `(5, 95)`).
   - **Ablation: Pipeline C with vs without contrast enhancement** (quantifying exact IoU/Dice gain from enhancement before restoration/segmentation).
2. Populate `notebooks/02_results.ipynb` as a clean, end-to-end reproducible figure script reading frozen CSVs (`experiments/experiment_log.csv`, `experiments/results/*.csv`) and exporting all IEEE-quality figures to `experiments/figures/`.
3. Draft the **Exploratory Image Analysis & Spatial Enhancement** sections of the 8–10 page IEEE report and prepare corresponding pitch/defense slides.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M4 (Member 3) |
| :--- | :--- | :--- |
| **Page 1** | Classical DIP Constraint | Pure spatial intensity transforms and linear filtering; zero learned enhancers. |
| **Page 4** | Image Analysis & Enhancement | Quantitative justification of smoothing kernel sizes, gamma/contrast parameters, and histogram transforms. |
| **Page 8** | Ablation Studies & Split Hygiene | Dev-only parameter tuning; with-vs-without component ablation; reproducible figure scripts. |
| **Page 9** | Technical Report & Notebooks | Publication-ready IEEE figures (300 DPI, readable fonts, BGR->RGB verified) & reproducible `02_results.ipynb`. |
| **Page 10** | Pitch & Defense | Present dataset visual insights and enhancement ablation evidence clearly. |
| **Page 11** | Grading Rubric | Experimental Rigor (15%), Technical Report & Visuals (10%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 3 Passed (`m3-stages-working`) | All | Milestone 3 | `src/enhancement.py` (`convolve2d_numpy`, `histogram_equalization_numpy`, `gamma_transform`, `contrast_stretching`) verified. |
| Pre-Freeze Window | Member 1 | Early Week 13 | Dev-set enhancement sweeps must finish BEFORE `m4-config-frozen` tag. |
| Frozen Test CSVs (`experiments/results/*.csv`) | Member 1 | Mid Week 13 | `notebooks/02_results.ipynb` final report figures read frozen test outputs once available. |

---

## 5. Detailed Implementation Tasks

1. **Smoothing Kernel Size Study (Dev Set Only):**
   - Sweep `ksize in {3, 5, 7}` for `mean_smooth` and `gaussian_smooth` inside Pipeline C (or standalone + Otsu/Adaptive). Quantify trade-off between background grain smoothing and hairline crack blurring (IoU, Dice, Recall).
2. **Gamma & Contrast-Stretching Parameter Sweep (Dev Set Only):**
   - Sweep `gamma in {0.5, 0.7, 1.0, 1.4}` and `contrast_stretching` percentiles `{(1, 99), (2, 98), (5, 95)}` plus `histogram_equalization_numpy`.
   - Compare histogram spread and downstream Pipeline A / Pipeline C dev IoU; recommend the single best enhancement config for Member 1's freeze.
3. **With vs Without Contrast Enhancement Ablation (Dev Set Only):**
   - Run full Pipeline C on `dev_manifest.csv` with `enhancement: none` vs `enhancement: <best_method>`, logging exact delta in IoU, Dice, Precision, Recall, Area Error, and Count Error.
4. **Reproducible Figure Notebook (`notebooks/02_results.ipynb`):**
   - Clean, deterministic notebook (zero hard-coded local paths; uses `Path.cwd()` / repo root discovery) generating:
     * Baseline 0/1 vs Pipelines A, B, C bar chart (IoU, Dice).
     * Enhancement parameter sweep & with-vs-without ablation chart.
     * Before/after EL histograms & stage-by-stage visual grids (strictly converting BGR -> RGB).
     * Robustness error-bar plots from Member 1's `robustness_3x3.csv`.
   - Export all figures at 300 DPI (`bbox_inches="tight"`) to `experiments/figures/`.

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Create** | `experiments/ablation_enhancement.py` | Reproducible dev-set scripts for 3 kernel sizes, gamma/contrast sweep, and with/without contrast ablation. |
| **Create** | `experiments/results/m04_enhancement_ablations.csv` | Summary table for report and `notebooks/02_results.ipynb`. |
| **Update / Complete** | `notebooks/02_results.ipynb` | Executable reproducible notebook generating all IEEE figures into `experiments/figures/`. |
| **Update (Append)** | `experiments/experiment_log.csv` | Log all M4 dev-set enhancement ablation runs. |
| **Draft** | `report/sections/analysis_enhancement.md` (or `.tex`) | Draft Image Analysis (M2) + Spatial Enhancement (M3/M4) IEEE sections. |

---

## 7. Proposed Function Signatures

```python
# experiments/ablation_enhancement.py
def run_kernel_size_study(
    dev_manifest: Path,
    base_config: dict,
    kernel_sizes: tuple[int, ...] = (3, 5, 7),
) -> pd.DataFrame: ...

def run_gamma_contrast_sweep(
    dev_manifest: Path,
    base_config: dict,
    gammas: tuple[float, ...] = (0.5, 0.7, 1.0, 1.4),
    stretch_bounds: tuple[tuple[float, float], ...] = ((1.0, 99.0), (2.0, 98.0), (5.0, 95.0)),
) -> pd.DataFrame: ...

def run_contrast_ablation(dev_manifest: Path, frozen_dev_config: dict) -> pd.DataFrame: ...
```

---

## 8. Input / Output Contracts

| Artifact / Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| `experiments/ablation_enhancement.py` | `dev_manifest.csv` ONLY (`uint8 [0, 255]` EL images, `uint8 {0, 1}` masks) | `DataFrame` + appended rows in `experiments/experiment_log.csv`. |
| `notebooks/02_results.ipynb` | Reads `experiments/experiment_log.csv` and `experiments/results/*.csv` | Exports 300-DPI `.png` / `.pdf` figures into `experiments/figures/` with zero hard-coded paths. |

---

## 9. Mathematical Background

1. **2D Convolution Output Geometry Across Kernel Sizes ($F \in \{3, 5, 7\}$):**
   $$H_{\text{out}} = \left\lfloor \frac{N - F + 2P}{S} \right\rfloor + 1, \qquad P = \frac{F - 1}{2} \implies H_{\text{out}} = N \text{ for } S = 1$$
2. **Power-Law & Piecewise Contrast Normalization:**
   $$s_{\gamma}(r) = 255 \left(\frac{r}{255}\right)^\gamma, \qquad s_{\text{stretch}}(r) = \text{clip}\!\left(\frac{r - r_{p_{\text{low}}}}{r_{p_{\text{high}}} - r_{p_{\text{low}}}} \cdot 255,\, 0,\, 255\right)$$
3. **Ablation Delta:**
   $$\Delta \text{IoU} = \text{IoU}_{\text{with enhancement}} - \text{IoU}_{\text{without enhancement}}$$

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for with-vs-without contrast enhancement ablation
for mode in ("none", "gamma_0.7", "contrast_stretch_2_98", "hist_eq"):
    cfg = deepcopy(base_pipeline_c_cfg)
    cfg["enhancement"]["method"] = mode
    scores = []
    for img_path, mask_path in dev_items:
        img = load_image(img_path, grayscale=True)
        gt = load_mask(mask_path)
        res = run_pipeline_c(img, cfg)
        scores.append(compute_iou(res["mask"], gt))
    summary.append({"enhancement": mode, "mean_iou": np.mean(scores), "std_iou": np.std(scores, ddof=1)})
```

---

## 11. NumPy Implementation Requirements

Member 3 verifies and uses M3's pure NumPy `convolve2d_numpy` (tested across $3\times 3, 5\times 5, 7\times 7$ kernels) and `histogram_equalization_numpy` throughout the M4 parameter studies, ensuring zero ML/DL or unverified black-box enhancement calls.

---

## 12. Library Equivalence Checks

- Confirm `convolve2d_numpy` matches `scipy.ndimage.convolve(..., mode="mirror")` / `cv2.filter2D` (`BORDER_REFLECT_101`, flipped kernel) within `1e-10` for all three tested kernel sizes ($F \in \{3, 5, 7\}$).
- Confirm `histogram_equalization_numpy` matches `cv2.equalizeHist` (`np.array_equal` / diff `<= 1`) during histogram-equalization vs contrast-stretching ablation.

---

## 13. Hand-Calculation Examples

### Example A: Kernel Size Geometry ($N=7, F \in \{3, 5, 7\}$) + PSNR & IoU Ablation Impact
- With `reflect` padding $P = \lfloor F/2 \rfloor$ and stride $S=1$ on a $7 \times 7$ patch:
  - $F=3, P=1$: $\frac{7 - 3 + 2(1)}{1} + 1 = 7$.
  - $F=5, P=2$: $\frac{7 - 5 + 2(2)}{1} + 1 = 7$.
  - $F=7, P=3$: $\frac{7 - 7 + 2(3)}{1} + 1 = 7$.
- Suppose a $3 \times 3$ dark-crack neighborhood has healthy silicon at `120` and a thin dark crack at `60` (contrast gap $= 60$).
  - Applying `gamma = 0.7`: $s(120) = 255 (120/255)^{0.7} = 150$, $s(60) = 255 (60/255)^{0.7} = 93$ (gap $= 57$, boosts dark dynamic range); whereas `contrast_stretching` with $[r_{\text{low}}, r_{\text{high}}] = [50, 130]$ maps $60 \to \frac{10}{80}\times 255 = 32$ and $120 \to \frac{70}{80}\times 255 = 223$ (gap widens from `60` to `191`!).
  - **PSNR & IoU check:** If widening contrast recovers 2 missed crack pixels on a $4 \times 4$ GT mask $B$ (`|B| = 6`):
    - Without enhancement: $|A|=4, |A \cap B|=4 \implies \text{IoU} = \frac{4}{6} = 0.6667$.
    - With contrast stretching: $|A|=6, |A \cap B|=6 \implies \text{IoU} = \frac{6}{6} = 1.0000$ ($\Delta \text{IoU} = +0.3333$).
    - Note that enhancement intentionally alters pixel brightness relative to raw input (so MSE/PSNR is measured in restoration against clean uncorrupted images, e.g., $\text{MSE}=16.0 \implies \text{PSNR}=10\log_{10}(255^2/16)=36.0897\text{ dB}$, whereas enhancement is judged by downstream segmentation IoU!).

---

## 14. Required Experiments

1. **Smoothing Kernel Size Study (E-M4-3A):** $3\times 3$ vs $5\times 5$ vs $7\times 7$ Gaussian/mean smoothing on dev set.
2. **Gamma & Contrast Parameter Sweep (E-M4-3B):** $\gamma \in \{0.5, 0.7, 1.0, 1.4\}$ vs percentile stretch `{(1,99), (2,98), (5,95)}` vs `histogram_equalization_numpy`.
3. **With vs Without Contrast Enhancement Ablation (E-M4-3C):** Pipeline C without enhancement vs with selected enhancement on `dev_manifest.csv`.

---

## 15. Required Tables & Visualizations

1. **Table M4-3.1:** Kernel Size ($3\times 3, 5\times 5, 7\times 7$) & Gamma/Contrast Dev Sweep Table (IoU, Dice, Recall, ms/image).
2. **Table M4-3.2:** With vs Without Contrast Enhancement Ablation Table ($\Delta$IoU, $\Delta$Dice, $\Delta$Area Error).
3. **Figure M4-3.1:** Reproducible IEEE Plot — Pipeline Comparison & Ablation Bar Charts (from `notebooks/02_results.ipynb`).
4. **Figure M4-3.2:** Qualitative Before/After Enhancement + Histogram Shift on Difficult Low-Contrast EL Image.

---

## 16. Unit Tests & Acceptance Criteria

- All M3 `tests/test_enhancement.py` tests pass across $3\times 3, 5\times 5, 7\times 7$ kernels.
- `notebooks/02_results.ipynb` executes cleanly top-to-bottom (`Restart & Run All`) on Colab/local Python with relative paths and outputs all expected figures in `experiments/figures/`.
- Zero test-set usage in enhancement tuning scripts.

---

## 17. Expected GitHub Branch Names

- `feature/m04-enhancement-ablations`
- `feature/m04-results-notebook`

---

## 18. Suggested Meaningful Commit Messages

- `exp(m04): run kernel size and gamma/contrast sweeps on dev set`
- `exp(m04): add with-vs-without contrast enhancement ablation`
- `feat(notebooks): complete 02_results.ipynb reproducible IEEE figure generation`
- `docs(report): draft image analysis and spatial enhancement IEEE sections`

---

## 19. Pull Request Checklist

- [ ] All enhancement sweeps executed on `dev_manifest.csv` before Member 1 config freeze.
- [ ] `notebooks/02_results.ipynb` runs cleanly top-to-bottom with zero hard-coded paths.
- [ ] All exported figures use RGB ordering (`bgr_to_rgb`), clear axes/units, and 300-DPI legibility.
- [ ] `experiments/experiment_log.csv` updated with valid 16-column rows.
- [ ] Reviewed and approved by Member 1 and Member 4.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 1 (verifies `02_results.ipynb` reads frozen CSVs cleanly and figures match report numbers).
- **Secondary Reviewer:** Member 4 (verifies enhancement ablation conclusions align with segmentation & morphology behavior).

---

## 21. Report-Section Responsibilities

In Milestone 4, Member 3 finalizes:
- **Section II-C (Exploratory Image Analysis & Quantization Findings)** — summarizing M2's intensity/spectra/resolution/gray-level findings.
- **Section III-A (Spatial Enhancement Methodology)**
- **Section V-A (Enhancement Ablations & Publication Visualizations)**

---

## 22. Common Implementation Mistakes

1. **Evaluating enhancement using PSNR against raw input:** Contrast stretching and histogram equalization *intentionally* remap intensities, so low PSNR vs raw input is expected and meaningless—evaluate enhancement by downstream segmentation IoU/Dice and histogram separability!
2. **Hard-coding machine paths or missing figures in `02_results.ipynb`:** Always resolve repo root dynamically and write figures into `experiments/figures/`.
3. **Tiny unreadable font sizes in 2-column IEEE plots:** Configure Matplotlib `fontsize >= 10` and `dpi=300` so subfigure legends remain crisp inside an 8–10 page IEEE double-column PDF.
4. **Over-smoothing hairline cracks with $7 \times 7$ kernels:** Document quantitatively why larger smoothing kernels blur 1–2 pixel EL cracks and drop Recall.

---

## 23. Likely Individual Defense Questions

1. *Own work:* Why did `contrast_stretching` (or `gamma`) outperform or underperform global `histogram_equalization_numpy` in your with-vs-without ablation?
2. *Own work:* Show how increasing the Gaussian smoothing kernel from $3 \times 3$ to $7 \times 7$ affected crack Recall vs false-positive speck rate.
3. *Own work:* Why do we measure enhancement efficacy via downstream IoU rather than PSNR against the raw image?
4. *Full pipeline:* Walk through how `notebooks/02_results.ipynb` reproduces every figure in the IEEE report from raw experiment logs.

---

## 24. Definition of Done

- [ ] Gate 3 verified passed prior to M4 work.
- [ ] All 3 dev-set enhancement ablations completed and logged before Member 1 config freeze.
- [ ] Optimal enhancement parameters locked in `configs/pipeline_{a,c}.yaml`.
- [ ] `notebooks/02_results.ipynb` verified runnable top-to-bottom and exports all IEEE figures cleanly.
- [ ] Image Analysis & Spatial Enhancement report sections drafted and integrated.
- [ ] PRs reviewed by Member 1 & Member 4 and merged to `main`.
