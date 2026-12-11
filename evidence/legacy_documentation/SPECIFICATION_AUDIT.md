# CSE281 Course Project Specification Audit — SolarEye

**Course:** CSE281 Digital Image Processing (Alamein International University)  
**Project Title:** SolarEye — Explainable Photovoltaic (PV) Defect Detection & Quantification using Classical Digital Image Processing  
**Audit Date:** 2026-11-25  
**Status:** `In progress` (Team-size exception to 4 members pending instructor approval; dataset archive checks pending local inspection)

---

## 1. Executive Summary & Core Constraints

This document audits the official **CSE281 Course Project Specification** (Pages 1–11, Sections 1–8) against the **SolarEye** execution plan. Every project constraint, deliverable, grading rule, and potential schedule or technical conflict is mapped here so no requirement is missed between Week 9 and Week 14.

### Hard Non-Negotiable Rules
| Constraint | Official Specification Requirement | SolarEye Compliance Policy |
| :--- | :--- | :--- |
| **Algorithmic Scope** | **100% Classical DIP only** — strictly **no** Machine Learning, Deep Learning, neural networks, or pretrained weights. | All 3 proposed pipelines + 2 baselines use classical spatial, frequency, morphological, restoration, and thresholding operators only (`numpy`, `opencv-python`, `scikit-image`, `scipy`). |
| **NumPy Depth** | Every team member must implement core DIP operations directly in NumPy and verify equivalence against library functions. | Each of the 4 members implements $\ge 2$ core NumPy algorithms, verified with `np.array_equal` / `max_abs_diff` and border parity checks, plus hand-worked numerical examples. |
| **Compute Target** | Reproducible execution on **Google Colab CPU in $< 10$ minutes**. | Single deterministic CLI (`src/run_pipeline.py`), fixed `seed=42`, vectorized NumPy/OpenCV routines, runtime logged in `experiments/experiment_log.csv`. |
| **Timeline** | **Week 9 to Week 14**, culminating in final Week 14 submission & discussion. | Organized into 4 internal milestones (M1 Week 9, M2 Week 10, M3 Weeks 11–12, M4 Weeks 13–14) leading to frozen `v1.0` tag. |
| **Grading Split** | **90% Team Score + 10% Individual Defense** (+ up to **5% Bonus**). | Equal, auditable ownership across Members 1–4; individual defense prep Q&A covers both personal modules and full end-to-end pipeline. |
| **Deliverables** | GitHub repo tagged `v1.0`, **8–10 page IEEE PDF report** (excluding references & appendix), **10-min pitch + live demo on Canvas**, **10-min individual defense**. | All artifacts tracked in [FINAL_SUBMISSION_CHECKLIST.md](FINAL_SUBMISSION_CHECKLIST.md) and [REQUIREMENTS_TRACEABILITY_MATRIX.md](REQUIREMENTS_TRACEABILITY_MATRIX.md). |

---

## 2. Page-by-Page Audit (Pages 1–11)

> [!NOTE]
> Page-level mappings below reflect the structure of the official 11-page CSE281 Course Project Specification (Weeks 9–14). Where local instructor announcements clarify minor dates or Canvas upload slots, those updates are tracked in the Conflict & Risk Register (Section 4).

| Page(s) | Primary Focus in Specification | Key Mandates Audited | SolarEye Action / Artifact | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Page 1** | Cover, Course Metadata, Project Vision & Team Size | CSE281 AIU; Week 9–14 schedule; **5–6 students per team**; 100% classical DIP mandate (no ML/DL/pretrained models). | Formalize 4-member consolidation request (see Risk 4a); lock classical DIP scope in `PROJECT_MASTER_PLAN.md`. | `In progress` |
| **Page 2** | Problem Formulation & Dataset Selection Rules | Real-world imaging problem; public/verifiable dataset; resolution, channels, bit depth, noise/artifacts, ground-truth validation; strict leakage-free train/dev/test discipline. | Select MSPS EL dataset (pending local archive verification) + `data/validate_dataset.py` + immutable 70/30 dev/test split (`seed=42`). | `Pending verification` |
| **Page 3** | Exploratory Image Analysis & Baseline Expectations | Spatial/intensity histograms, noise/illumination/contrast diagnostics, 2D FFT log-magnitude spectra, spatial resolution & gray-level quantization studies, Baseline 0 & Baseline 1 benchmarks. | Member 3 executes `notebooks/01_image_analysis.ipynb`; Member 4 implements pure Baseline 0 (`raw < 127`) & Baseline 1 (Otsu + 3x3 opening). | `Planned` |
| **Page 4** | Classical Enhancement, Restoration & Frequency Filtering | Spatial point/neighborhood enhancement, controlled noise injection (Gaussian, Salt & Pepper, optional Speckle/Poisson), spatial restoration (mean, median, min, max, midpoint, alpha-trimmed mean), Ideal/Butterworth/Gaussian frequency masks. | Pipelines A, B, C implemented across `src/enhancement.py`, `src/restoration.py`, `src/frequency_masks.py`, `src/frequency.py`. | `Planned` |
| **Page 5** | Segmentation, Morphology & Quantitative Measurement | Classical thresholding (global, Otsu, adaptive/Sauvola), morphological filtering, connected-component defect area & count quantification, explicit dark-defect foreground polarity. | Implemented in `src/segmentation.py` and `src/morphology.py`; quantitative evaluation via `src/metrics.py`. | `Planned` |
| **Page 6** | NumPy Core Requirement & Verification Rigor | Each member implements $\ge 2$ algorithms in pure NumPy; equivalence tests vs OpenCV/skimage; hand-worked 3x3/4x4/5x5 examples; `reflect` border parity. | Unit tests (`tests/test_*.py`) verify exact/bounded numerical parity and edge cases; hand calculations documented in member work packages. | `Planned` |
| **Page 7** | Team Governance, GitHub Workflow & Individual Accountability | **5–6 member** distribution (consolidated to 4 pending approval), GitHub PR/review workflow, meaningful commits, no unreviewed direct pushes, individual defense readiness (10%). | `GITHUB_WORKFLOW.md` enforces branch protection, peer review (including peer review of Team Leader PRs), and milestone tags `m1`–`m4` + `v1.0`. | `In progress` |
| **Page 8** | Experimental Evaluation, Ablations & Colab CPU Constraint | Quantitative metrics (MSE, PSNR, IoU, Dice, area error, count error), systematic ablations, failure-case analysis, **Google Colab CPU $< 10$ min** runtime limit. | `src/evaluate.py` + `experiments/experiment_log.csv` (16-column schema); Colab CPU benchmark notebook/script in M4. | `Planned` |
| **Page 9** | Deliverables, IEEE Report Format & Bonus Criteria | **8–10 page IEEE two-column PDF** (excluding refs & appendix), GitHub `v1.0` release, up to **5% bonus** (CI tests, interactive app, compression, extra dataset, speed). | Report outline in `PROJECT_MASTER_PLAN.md`; 5 targeted bonus tracks scoped in M3/M4 without risking core deliverables. | `Planned` |
| **Page 10** | Grading Rubric Breakdown (90% Team + 10% Individual) | 9 weighted rubric criteria totaling **100%** (90% team across 8 criteria + 10% individual Q&A defense) + up to 5% bonus. | Full 9-criterion compliance matrix tracked in `PROJECT_MASTER_PLAN.md` Section 6. | `In progress` |
| **Page 11** | Week 14 Final Submission, Canvas Pitch & Defense Protocol | **10-min team pitch + live demo** submitted on Canvas, **10-min individual defense** per student, unseen-image live testing readiness, `v1.0` freeze. | `FINAL_SUBMISSION_CHECKLIST.md` defines Release Gates 1–4 and live-demo contingency protocol. | `Planned` |

---

## 3. Section-by-Section Audit (Sections 1–8)

| Spec Section | Section Title / Scope | Mandatory Deliverables & Rules | SolarEye Mapping |
| :--- | :--- | :--- | :--- |
| **Section 1** | Course Project Overview & Scope (Week 9–14) | Classical DIP only; solve a measurable real-world image analysis/inspection task; strictly forbid ML/DL/pretrained models. | Explainable PV EL defect segmentation & quantification on MSPS dataset; zero ML/DL imports enforced by code review & CI check. |
| **Section 2** | Team Formation & Role Assignment | 5–6 students (4-member exception requested), GitHub repo, clear ownership, individual accountability. | 4-member ownership in [TEAM_CONTRIBUTIONS.md](TEAM_CONTRIBUTIONS.md) preserves every required work package. |
| **Section 3** | Dataset Selection, Validation & Splitting | Verified metadata + local sample inspection; reproducible preprocessing; zero test-set leakage; controlled noise degradation experiments. | [DATASET_VALIDATION.md](DATASET_VALIDATION.md), `data/validate_dataset.py`, `src/data.py`, `data/splits/dev_manifest.csv` & `test_manifest.csv`. |
| **Section 4** | Exploratory Image Analysis & Baselines | Histograms, FFT spectra, resolution/quantization sensitivity studies, Baseline 0 & Baseline 1 quantitative & visual error analysis. | `notebooks/01_image_analysis.ipynb`, pure Baseline 0 (`raw < 127`) & Baseline 1 (Otsu + 3x3 opening) in `src/segmentation.py`. |
| **Section 5** | Classical DIP Pipeline & NumPy Implementations | Multi-stage enhancement/restoration/frequency/segmentation/morphology pipeline; $\ge 2$ NumPy ops/member with equivalence & hand-worked math. | Pipelines A, B, C in `src/pipeline.py`; NumPy implementations across `metrics.py`, `restoration.py`, `frequency.py`, `frequency_masks.py`, `enhancement.py`, `segmentation.py`, `morphology.py`. |
| **Section 6** | Experimental Protocol, Ablations & Colab CPU Budget | Parameter sweeps, noise robustness tests, component ablations, qualitative failure modes, Colab CPU $< 10$ min runtime. | `configs/*.yaml`, `src/evaluate.py`, `experiments/experiment_log.csv`, profiling & runtime verification in M4. |
| **Section 7** | Documentation, IEEE Report & Bonus Extensions | 8–10 page IEEE PDF (excluding refs/appendix), clean `README.md`, reproducible scripts, optional 5% bonus features. | IEEE LaTeX/Overleaf report plan, CI workflow, Streamlit/Gradio demo, RLE/Huffman mask compression, Kaggle SolarCells generalization check. |
| **Section 8** | Grading Rubric, Canvas Submission & Week 14 Defense | 90% team (9 criteria: 10/10/20/15/10/10/10/5/10%) + 10% individual defense + 5% bonus; 10-min pitch + live demo on Canvas; `v1.0` tag. | Compliance matrix in [PROJECT_MASTER_PLAN.md](PROJECT_MASTER_PLAN.md); Release Gates in [FINAL_SUBMISSION_CHECKLIST.md](FINAL_SUBMISSION_CHECKLIST.md). |

---

## 4. Explicit Conflict, Ambiguity & Risk Analysis

### Risk (a): Team Size Conflict — Spec States 5–6 Students (p. 1, p. 7) vs. 4-Member Team
- **Conflict:** The specification stipulates teams of **5–6 students** (Pages 1 and 7), whereas our squad consists of **4 members** (*pending formal instructor approval*).
- **Impact if Unaddressed:** Risk of missing a required technical work package, failing the per-member $\ge 2$ NumPy implementation rule, or overloaded integration in Weeks 12–14.
- **Exact Role Consolidation Strategy (Zero Dropped Work Packages):**
  Instead of cutting scope, we consolidate the standard 5–6 classical DIP roles into **4 balanced, non-overlapping ownership tracks** where every member owns 1–2 tightly coupled pipeline stages and $\ge 2$ NumPy implementations:
  1. **Member 1 (Tech Lead, Integration & Metrics):** Absorbs *System Architecture, Config/CLI Integration, Evaluation Metrics, & Frequency Mask Construction* (`src/config.py`, `src/metrics.py`, `src/frequency_masks.py`, `src/pipeline.py`, `src/evaluate.py`, `src/run_pipeline.py`). NumPy ops: MSE/PSNR, IoU/Dice, Ideal & Butterworth frequency masks.
  2. **Member 2 (Data, Restoration & Frequency Filtering):** Absorbs *Dataset Validation/Splits, Controlled Noise Models, Spatial Restoration, & 2D FFT Filtering* (`data/`, `src/data.py`, `src/restoration.py`, `src/frequency.py`). NumPy ops: Gaussian/Salt-Pepper noise generation, `median_filter_numpy`, `alpha_trimmed_mean_filter_numpy`, and 2D FFT/IFFT shift & filtering pipeline.
  3. **Member 3 (Exploratory Analysis & Spatial Enhancement):** Absorbs *Image Analysis Studies (Histograms, FFT, Resolution/Quantization) & Spatial Enhancement* (`notebooks/01_image_analysis.ipynb`, `src/enhancement.py`). NumPy ops: `histogram_equalization_numpy` (CDF mapping) + `convolve2d_numpy` (`reflect` padding) for smoothing/sharpening/Laplacian.
  4. **Member 4 (Segmentation, Morphology & Defect Measurement):** Absorbs *Baselines 0 & 1, Edge/Threshold/Hough Segmentation, Binary Morphology & Connected-Component Quantification* (`src/segmentation.py`, `src/morphology.py`). NumPy ops: `otsu_threshold_numpy`, `sobel_gradients_numpy`, `binary_erosion_numpy`, `binary_dilation_numpy`.
- **Approval Action:** Submit written 4-member consolidation matrix ([TEAM_CONTRIBUTIONS.md](TEAM_CONTRIBUTIONS.md)) to the CSE281 instructor in **Week 9 (M1)** before locking `m1-topic-settled`.

### Risk (b): Internal 3-Phase / 4-Milestone Checkpoints vs. Week 14 Single Graded Submission
- **Conflict:** The official course grade is assessed at the **Week 14 final submission & defense**, which creates a classic "big-bang integration" hazard if teams defer merging code until Week 13.
- **Mitigation:** SolarEye enforces **3 internal operational phases across 4 Git-tagged milestones**:
  - **Phase 1 (Foundations & Baselines):** M1 (Week 9, `m1-topic-settled`) & M2 (Week 10, `m2-baselines-ready`).
  - **Phase 2 (Core Pipelines & Ablations):** M3 (Weeks 11–12, `m3-stages-working`).
  - **Phase 3 (Freeze, Report & Defense Prep):** M4 (Weeks 13–14, `m4-results-frozen` $\rightarrow$ `v1.0`).
- **Rule:** Internal milestone tags are engineering quality gates; no milestone is marked complete unless its unit tests pass and PRs are peer-reviewed.

### Risk (c): Google Colab CPU Runtime ($< 10$ min) & Environment Constraints
- **Conflict:** Full-dataset evaluation across 1,500 MSPS images (`640x590`) for multiple pipelines, noise sweeps, and spatial/quantization ablations can easily exceed 10 minutes on a 2-vCPU Google Colab runtime if implemented with naive Python nested loops.
- **Mitigation:**
  1. **Vectorized NumPy in Production Paths:** Pure-Python pixel loops are permitted *only* in small unit-test reference checks or vectorized via NumPy slicing/broadcasting (`np.lib.stride_tricks.sliding_window_view` or shifted array views) and OpenCV/SciPy C-backends in batch evaluation.
  2. **Dev vs. Final Test Discipline:** Parameter tuning and ablation sweeps run on the stratified **Dev split** (or a deterministic Dev subset when sweeping grids), while the frozen final configurations run **once** across the full Test split.
  3. **Runtime Gate:** `src/evaluate.py` logs `runtime_sec` per experiment into `experiments/experiment_log.csv`. Total end-to-end Colab CPU reproduction script must benchmark comfortably under **10 minutes** (target $\le 5$ minutes) before `v1.0`.

### Risk (d): Live Demo Canvas Submission vs. Unseen-Image Live Testing
- **Conflict:** Canvas requires a submitted 10-minute pitch + recorded/packaged live demo ahead of or on the Week 14 deadline (p. 11), while the individual/team defense may test the system live on **unseen EL images** provided by the evaluator.
- **Mitigation:**
  1. **Dual-Mode Readiness:** Package both (i) a polished 10-minute pitch + deterministic live-demo walkthrough for Canvas, and (ii) a single-command unseen-image inference CLI:
     `python -m src.run_pipeline --input <unseen_image_path> --config configs/pipeline_c.yaml --output_dir outputs/demo/`
     which runs in $< 2$ seconds per image without requiring ground-truth masks.
  2. **Pre-flight Unseen Test:** During M4 Release Gate 4, test `run_pipeline.py` on arbitrary resolutions, non-MSPS aspect ratios, and clean vs. noisy inputs (including optional Kaggle `SolarCells` samples if compatible) to guarantee zero crashes on unseen inputs.


**Review update:** The current status is in `REVIEW_STATUS.md`. Prior completion labels are historical; do not treat them as student authorship or current final compliance.
