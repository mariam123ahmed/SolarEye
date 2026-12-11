# SolarEye Technical Report Outline (IEEE Format, 8–10 Pages)

> **Target Length:** 8–10 pages IEEE double-column PDF (excluding References & Appendix)  
> **Status:** Milestone 1/2 Outline (Experimental tables & figures remain TBD until M2–M4 runs)

---

## 1. 10-Section IEEE Report Structure & Authorship

| Section | Title | Primary Owner(s) | Key Contents |
| :---: | :--- | :--- | :--- |
| **0** | **Abstract** | Member 1 | Classical DIP scope (no ML/DL), MSPS EL dataset, Pipeline C gains over Baselines 0/1, runtime. |
| **I** | **Introduction & Problem Formulation** | Member 1 | PV EL imaging physics, dark-defect polarity, research question, testable hypotheses, contributions. |
| **II** | **Dataset Validation & Split Hygiene** | Member 2 | MSPS metadata vs local validation audit, 70/30 leakage-free `seed=42` split, Kaggle M4 check. |
| **III** | **Exploratory Image Analysis** | Member 3 | Intensity histograms, centered 2D FFT spectra, resolution reduction & quantization bit-depth study. |
| **IV** | **Baseline Methods & Polarity Contract** | Member 4 & Member 1 | Pure Baseline 0 (`raw < 127`), Baseline 1 (Otsu + `3x3` opening), `uint8 {0,1}` mask contract. |
| **V** | **Noise Modeling & Restoration / Frequency Filtering** | Member 2 & Member 1 | Gaussian/S&P/Speckle/Poisson synthesis, spatial vs Wiener/Butterworth/ideal masks, $D_0$ ringing. |
| **VI** | **Illumination Normalization & Spatial Enhancement** | Member 3 | `convolve2d_numpy`, `histogram_equalization_numpy`, CLAHE, gamma, unsharp, background flattening. |
| **VII** | **Segmentation, Morphology & Quantification** | Member 4 | Otsu/Sauvola/Sobel/Hough busbar separation, opening/closing ablations, CC measurement & triage rule. |
| **VIII** | **Experimental Evaluation, Ablations & Failure Analysis** | All (Lead: M1 & M4) | Frozen test results, 3-level x 3-seed robustness, Colab CPU runtime (`<10 min`), >=20 worst failure cases. |
| **IX** | **Deployment Prototype & Team Contributions** | Member 1 | 6-module Streamlit prototype, academic disclaimer, 4-member contribution matrix. |
| **X** | **Conclusion & Future Classical Improvements** | Member 1 | Key findings, classical DIP limitations on hairline/low-contrast cracks, concrete next steps. |

---

## 2. Planned Figures & Tables Inventory

| ID | Type | Planned Description | Source Script / Notebook | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Fig. 1** | Diagram | SolarEye end-to-end architecture & intermediate dtypes (`uint8` / `float64` / `{0,1}`) | `docs/PROJECT_MASTER_PLAN.md` | Drafted |
| **Fig. 2** | Plot | Typical vs difficult EL histograms + centered 2D FFT log-magnitude spectra | `notebooks/01_image_analysis.ipynb` | Planned (M2) |
| **Fig. 3** | Plot | Spatial resolution (`1x..1/8x`) & gray-level quantization (`256..4`) degradation curves | `notebooks/01_image_analysis.ipynb` | Planned (M2) |
| **Fig. 4** | Montage | Restoration comparison (Mean, Median, Alpha-Trimmed, Bilateral, Butterworth LP) | `notebooks/02_results.ipynb` | Planned (M3/M4) |
| **Fig. 5** | Montage | Stage-by-stage Pipeline C progression (`Raw -> Restored -> Enhanced -> Mask -> Overlay`) | `notebooks/02_results.ipynb` | Planned (M3/M4) |
| **Fig. 6** | Plot | Noise robustness curves (3 noise levels x 3 seeds: mean +/- std IoU & PSNR) | `notebooks/02_results.ipynb` | Planned (M4) |
| **Fig. 7** | Montage | Top-20 worst test failure cases grouped by failure taxonomy | `src/evaluate.py` | Planned (M4) |
| **Table I** | Table | Dataset validation audit & dev/test split statistics | `data/validate_dataset.py` | Planned (M2) |
| **Table II** | Table | Findings -> Classical DIP Design Decisions mapping | `notebooks/01_image_analysis.ipynb` | Planned (M2) |
| **Table III** | Table | Restoration MSE / PSNR across noise types & severities | `experiments/experiment_log.csv` | Planned (M3/M4) |
| **Table IV** | Table | Frozen Test Comparison: Baseline 0 vs Baseline 1 vs Pipelines A, B, C + CPU runtime | `experiments/experiment_log.csv` | Planned (M4) |

---

## 3. AI-Assistance Disclosure Template (Mandatory Appendix / Ethics Statement)

```text
AI-ASSISTANCE DISCLOSURE (CSE281 Academic Integrity):
- Tools used: [List AI assistants used, e.g., repository scaffolding / documentation review].
- Scope of assistance: Used strictly for project skeleton scaffolding, contract checklists,
  and formatting verification. All core NumPy algorithms, hand-worked derivations,
  experimental runs, parameter ablations, and failure analyses were authored, executed,
  and verified independently by the 4 team members.
- Verification performed: Every formula, test case, and metric output was checked against
  hand-worked numerical examples, library references, and automated unit tests.
```
