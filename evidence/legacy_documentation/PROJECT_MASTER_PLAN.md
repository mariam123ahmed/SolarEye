# SolarEye Project Master Plan

**Project:** SolarEye — Explainable Photovoltaic (PV) Defect Detection & Quantification using Classical Digital Image Processing  
**Course:** CSE281 Digital Image Processing (Alamein International University, Weeks 9–14)  
**Primary Dataset Candidate:** MSPS EL Dataset (`10.5281/zenodo.21549573`, CC BY 4.0, 1,500 images `640x590`, *pending local archive verification*)  
**Status:** `In progress` (M1 Planning & Architecture; code implementation & dataset verification `Planned` / `Pending verification`)

---

## 1. Project Overview & Scientific Research Question

### 1.1 Domain Problem
Photovoltaic (PV) solar cells undergo **Electroluminescence (EL)** imaging on production lines to reveal micro-cracks, dead/black silicon spots, and interrupted busbars before module encapsulation. In EL imagery, healthy active silicon emits near-infrared radiation (bright pixels), whereas structural or electrical defects appear **dark** (`mask = 1` foreground). However, raw production EL images suffer from **uneven illumination gradients, low local contrast on hairline cracks, periodic busbar/grid structures, and sensor noise**, causing naive intensity thresholds to fail catastrophically.

### 1.2 Research Question
> **RQ:** *Can a 100% classical, interpretable Digital Image Processing (DIP) pipeline—combining noise-adaptive spatial/frequency restoration, spatial contrast enhancement, adaptive/edge-based segmentation with busbar suppression, and morphological refinement—accurately segment and quantify PV EL defects (IoU, Dice, area %, component count) while maintaining robustness under controlled Gaussian and impulse noise within a $< 10$ minute Google Colab CPU budget?*

### 1.3 Testable Hypotheses
- **H1 (Illumination & Polarity):** Global fixed thresholding (`raw < 127`, Baseline 0) will exhibit high false-positive rates on dim cell borders and miss hairline cracks inside bright silicon regions; replacing it with Otsu + single 3x3 opening (Baseline 1) improves noise rejection but still fails under spatially varying background illumination.
- **H2 (Pipeline Progression A $\rightarrow$ B $\rightarrow$ C):** Spatial contrast enhancement before thresholding (**Pipeline A**) improves crack recall over raw Baseline 1, noise removal + adaptive/edge segmentation (**Pipeline B**) improves robustness under uneven illumination and sensor noise, and combining enhancement + restoration + adaptive/edge segmentation + tuned morphological refinement (**Pipeline C**) yields the highest IoU, Dice, and connected-component accuracy.
- **H3 (Noise-Targeted Restoration):** Under controlled Salt & Pepper noise, **median and alpha-trimmed mean filtering** will restore higher PSNR and downstream IoU than linear mean smoothing; under Gaussian noise, **alpha-trimmed mean / frequency low-pass filtering** preserves structures better while exhibiting predictable $D_0$ cutoff blurring vs. ringing trade-offs.
- **H4 (Quantization & Resolution Efficiency):** Exploratory gray-level quantization (`256 -> 4` levels) and spatial downsampling (`1x -> 1/8x`) will reveal a sharp degradation threshold below which hairline cracks vanish—justifying native `uint8` `[0, 255]` `640x590` processing.

---

## 2. Proposed Classical DIP Methodology (Baselines + 3 Pipelines)

All baselines and pipelines enforce `uint8` `[0, 255]` grayscale inputs and `uint8` `{0, 1}` binary output masks (`1` = dark defect foreground, `dark_defects=True`), kept strictly separate from one another:

| Pipeline ID | Stage Sequence | Primary Purpose & Scope | Primary Owner(s) |
| :--- | :--- | :--- | :--- |
| **Baseline 0** | Raw `uint8` Grayscale $\rightarrow$ Fixed Threshold `raw < 127` | Strictly pure zero-tuning lower bound demonstrating failure under illumination variation. | Member 4 |
| **Baseline 1** | Raw `uint8` Grayscale $\rightarrow$ Inverted Otsu (`otsu_threshold_numpy`) $\rightarrow$ `1x` `3x3` Morphological Opening | Classical global-threshold benchmark establishing baseline IoU/Dice & count error. | Member 4 |
| **Pipeline A** | **Spatial Enhancement $\rightarrow$ Global or Otsu Threshold** (negative/log/gamma/contrast stretch/HE/sharpening) | Tests whether spatial contrast enhancement alone resolves low-contrast EL cracks under global thresholding. | Members 3, 4 |
| **Pipeline B** | **Noise Removal (Spatial / Frequency) $\rightarrow$ Adaptive Thresholding or Edge-Based Segmentation** (mean/median/alpha-trimmed or Ideal/Butterworth/Gaussian LP/HP + Sobel/LoG/Hough/Adaptive) | Tests denoising + local adaptive/edge segmentation under clean and controlled noisy conditions. | Members 1, 2, 4 |
| **Pipeline C** *(Flagship)* | **Enhancement + Restoration $\rightarrow$ Adaptive/Edge Segmentation (w/ busbar vs. crack separation) $\rightarrow$ Tuned Morphological Refinement** (opening/closing across sizes/shapes, hole filling, small-object removal) $\rightarrow$ **Connected-Component Measurement** (count, defect pixels, cell-region denominator area %, bounding boxes) $\rightarrow$ **Experimental Image-Based Decision Rule** | Full end-to-end interpretable classical DIP system. *(Decision rule is explicitly image-based only—NOT electrical efficiency or safety certification.)* | All (Integrated by Member 1) |

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    IN["Input EL Image (uint8 [0,255], BGR->RGB/Gray)"] --> NOISE["Optional Controlled Noise (Gaussian / S&P / Speckle / Poisson, seed=42)"]
    NOISE --> REST["Restoration Stage (Mean / Median / Min / Max / Midpoint / Alpha-Trimmed, M2)"]
    REST --> FREQ["Frequency Stage (2D FFT + Ideal / Butterworth / Gaussian Masks, M1 & M2)"]
    FREQ --> ENH["Spatial Enhancement (Log / Gamma / Contrast Stretch / HE NumPy / Convolve2D, M3)"]
    ENH --> SEG["Segmentation (Fixed 127 / Otsu NumPy / Adaptive / Sobel / LoG / Hough, M4)"]
    SEG --> MORPH["Morphology & Measurement (Erode/Dilate NumPy, Open/Close, Hole Fill, CC & Rule, M4)"]
    MORPH --> OUT["Outputs: Mask uint8 {0,1}, Overlays, Defect Stats & Image Decision"]
    OUT --> EVAL["Evaluation & Logger (MSE, PSNR, IoU, Dice, P/R, Area/Count Err -> experiment_log.csv, M1)"]
```

---

## 4. Target Repository Structure

```text
SolarEye/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   ├── ISSUE_TEMPLATE/milestone_task.md
│   └── workflows/ci.yml                  # Bonus: pytest + <=95 char check + no-ML guard
├── configs/
│   ├── dataset.yaml
│   ├── baseline_0.yaml
│   ├── baseline_1.yaml
│   ├── pipeline_a.yaml
│   ├── pipeline_b.yaml
│   └── pipeline_c.yaml
├── data/
│   ├── README.md
│   ├── download_dataset.py
│   ├── validate_dataset.py
│   ├── raw/                              # Git-ignored local archives
│   └── splits/
│       ├── dev_manifest.csv              # 70% leakage-free dev split (seed=42)
│       └── test_manifest.csv             # 30% held-out test split (frozen until M4)
├── docs/
│   ├── SPECIFICATION_AUDIT.md
│   ├── DATASET_VALIDATION.md
│   ├── PROJECT_MASTER_PLAN.md
│   ├── REQUIREMENTS_TRACEABILITY_MATRIX.md
│   ├── TEAM_CONTRIBUTIONS.md
│   ├── GITHUB_WORKFLOW.md
│   ├── INTEGRATION_CONTRACT.md
│   ├── FINAL_SUBMISSION_CHECKLIST.md
│   └── work_packages/                    # Detailed M1-M4 member execution guides
├── experiments/
│   ├── experiment_log.csv                # Canonical 16-column master experiment log
│   ├── results/
│   └── figures/
├── notebooks/
│   ├── 01_image_analysis.ipynb           # Member 3 M2 EDA + quantization/resolution study
│   └── 02_results.ipynb                  # M4 reproducible figures & final Colab benchmark
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── metrics.py
│   ├── enhancement.py
│   ├── restoration.py
│   ├── frequency_masks.py
│   ├── frequency.py
│   ├── segmentation.py
│   ├── morphology.py
│   ├── pipeline.py
│   ├── evaluate.py
│   └── run_pipeline.py
├── tests/
│   ├── test_contracts.py
│   ├── test_data.py
│   ├── test_metrics.py
│   ├── test_enhancement.py
│   ├── test_restoration.py
│   ├── test_frequency.py
│   ├── test_segmentation.py
│   ├── test_morphology.py
│   └── test_baselines.py
├── app/
│   ├── README.md
│   └── streamlit_app.py                  # Bonus 6-module interactive classical DIP demo
└── report/
    ├── README.md
    └── report_outline.md                 # 8-10 page IEEE report outline & disclosure
```

---

## 5. 4-Member Ownership Matrix

| Area | Member 1 (Tech Lead) | Member 2 (Data/Rest/Freq) | Member 3 (Analysis/Enh) | Member 4 (Seg/Morph/Meas) |
| :--- | :---: | :---: | :---: | :---: |
| **Repo, Config, CI, Integration** | **Owner** | Reviewer | — | Reviewer |
| **Dataset Validation & Splits** | Reviewer | **Owner** | — | — |
| **EDA, FFT, Quantization/Res Study** | — | Reviewer | **Owner** | — |
| **Metrics (`MSE/PSNR/IoU/Dice/P/R`)** | **Owner** | Reviewer | — | — |
| **Noise & Restoration (`restoration.py`)** | Reviewer | **Owner** | — | — |
| **Frequency Masks & FFT (`frequency*.py`)** | **Masks** | **FFT Filtering** | — | — |
| **Spatial Enhancement (`enhancement.py`)** | — | Reviewer | **Owner** | — |
| **Baselines, Segmentation, Morphology** | Reviewer | — | Reviewer | **Owner** |
| **Interactive App & IEEE Report** | **Lead / Editor** | Co-Author | Co-Author | Co-Author |

---

## 6. Full 9-Criterion Grading Rubric Compliance Matrix (100% Total = 90% Team + 10% Individual)

> [!NOTE]
> The 9 criteria below match the official CSE281 specification (Pages 10–11) verbatim: 8 team criteria totaling **90%** (`10 + 10 + 20 + 15 + 10 + 10 + 10 + 5%`) plus **10% Individual Q&A Defense** (`Total = 100%`), with up to **5% Bonus** on top. Note the individual adjustment rule (p. 11): a member who cannot explain their work package or has no meaningful commits may receive down to 50% of the shared team mark.

| # | Official Rubric Criterion | Weight | Required Work | Owner(s) | Milestone | Target Files | Experiments / Checks | Evidence for Instructor | Common Pitfalls | Status | Blockers |
| :---: | :--- | :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Problem formulation and image analysis** | **10%** | Clear PV EL task & error-cost metric justification; histograms of typical/difficult Dev cells; centered log-FFT spectra; resolution & gray-level quantization (`256->4`) studies; *Findings->Design Decisions* table. | M1, M3 | M1–M2 | `README.md`, `docs/SPECIFICATION_AUDIT.md`, `notebooks/01_image_analysis.ipynb`, `experiments/figures/` | Dev-set EDA + resolution/quantization sensitivity curves | Rendered EDA notebook + *Findings->Design Decisions* table | Generic histograms with no conclusions; metric chosen without error-cost justification | `In progress` | Depends on M2 `dev_manifest.csv` |
| **2** | **Data preparation and baselines** | **10%** | Verified public MSPS dataset (`validate_dataset.py`), leakage-free 70/30 Dev/Test split (`seed=42`), single `load_image`/`load_mask` loader, controlled noise (Gaussian & S&P, `seed=42`), hand-tested `metrics.py`, pure Baseline 0 (`raw < 127`) & Baseline 1 (Otsu + 3x3 opening). | M2, M4 (w/ M1) | M1–M2 | `docs/DATASET_VALIDATION.md`, `data/validate_dataset.py`, `src/data.py`, `src/metrics.py`, `data/splits/*.csv`, `tests/test_baselines.py` | Dataset validation + hand-worked `4x4` metric tests + Baseline 0/1 Dev benchmarks | `validation_report.json`, split CSVs, per-image baseline CSVs & montages | Tuning on test set; missing ground truth or baselines; wrong dark-defect polarity | `In progress` | Local MSPS download pending |
| **3** | **Pipeline design and technical depth** | **20%** | Pipelines A, B, C (separate from Baselines); all spatial enhancement, restoration, frequency (DFT/Ideal/Butterworth/Gaussian), segmentation (Roberts/Prewitt/Sobel/Laplacian/LoG/Otsu/Adaptive/Hough) & morphology stages; $\ge 2$ NumPy ops/member matching OpenCV/skimage (`BORDER_REFLECT_101`), hand-worked 3x3/5x5 examples, every choice justified. | All (M1–M4) | M3 | `src/enhancement.py`, `src/restoration.py`, `src/frequency_masks.py`, `src/frequency.py`, `src/segmentation.py`, `src/morphology.py`, `src/pipeline.py` | NumPy-vs-library `np.array_equal` / `max_abs_diff` unit tests; before/after spectra & histograms | Passing `pytest` equivalence suite, pipeline block diagrams, hand-worked Appendix | Calling library functions blindly without justification or NumPy parity | `Planned` | M1/M2 foundations first |
| **4** | **Experimentation and ablation studies** | **15%** | Centralized `experiment_log.csv` (16-col schema); one-factor-at-a-time tuning on Dev only (3 kernel sizes, 3 $D_0$ cutoffs, 3 thresholds, 3 SE sizes x 2 shapes); $\ge 4$ controlled ablations; intermediate images interpreted; 3 noise levels x 3 seeds (`mean +/- std`). | All (M1–M4) | M3–M4 | `experiments/experiment_log.csv`, `configs/*.yaml`, `src/evaluate.py` | Controlled parameter sweeps, 4+ ablations, 3x3 noise robustness | Complete CSV log, intermediate stage grids, robustness curves | Unlogged trial and error; tuning on test set; changing multiple factors at once | `Planned` | Depends on M3 pipelines |
| **5** | **Evaluation and failure analysis** | **10%** | Frozen Test-set evaluation (per-image IoU, mean/std/best/worst, Dice, P/R, area/count error, stage & total runtime); failure taxonomy across $\ge 20$ worst test images with intermediate outputs, root-cause stage named, and 1 proposed fix. | M1, M4 | M4 | `src/evaluate.py`, `experiments/results/`, `experiments/figures/`, `notebooks/02_results.ipynb` | Frozen single-run Test evaluation + $\ge 20$ worst-case inspection | Per-image Test CSV, failure taxonomy figures, proposed fix note | Hand-picking good outputs only; tuning after seeing Test metrics | `Planned` | Depends on frozen M3 config |
| **6** | **Code quality and reproducibility** | **10%** | Modular `src/` (no monolithic notebook), pinned `requirements.txt`, `<=95` char lines, docstrings, BGR->RGB, zero warnings, no hard-coded paths, single-command reproduction (`run_pipeline.py`) under `<10` min Colab CPU, meaningful Git commits from every member's account + peer-reviewed PRs + `v1.0` tag. | All (M1 lead) | M1–M4 | `src/*.py`, `README.md`, `requirements.txt`, `docs/GITHUB_WORKFLOW.md`, `.github/` | Fresh-clone Colab CPU run + `py_compile` + `pytest` + Git log/PR audit | Clean Colab run log (`<10` min), GitHub Insights, `v1.0` tag | Monolithic notebook; non-reproducible results; one-commit dump; Team Leader self-merging | `In progress` | GitHub remote setup |
| **7** | **Technical report** | **10%** | 8–10 page IEEE two-column PDF (excluding references & appendix) covering all 10 required sections, numbered/captioned figures & tables discussed in text, side-by-side I/O images, numbers matching `experiment_log.csv`, citations & AI-assistance disclosure. | All (M1 edit) | M4 | `report/report_outline.md`, `report/SolarEye_IEEE_Report.pdf` | Page-count check (8–10 body pages) + number-to-CSV audit | Final PDF committed inside `report/` | Missing sections; screenshots of code; unexplained tables; fabricated numbers | `Planned` | Depends on frozen M4 results |
| **8** | **Presentation and live demo** | **5%** | 10-minute pitch with **every member speaking** (problem, images, approach, experiments, failures, lessons) + Canvas-reviewed live demo (`app/streamlit_app.py` / `run_pipeline.py`) running on unseen images and showing a failure case. | All | M4 | `report/`, `src/run_pipeline.py`, `app/streamlit_app.py` | Timed 10-min rehearsal + unseen-image live CLI/app smoke test | Slides in `report/` + Canvas live demo + live execution | Pre-recorded fake output or crashing on unseen image; one member presents everything | `Planned` | Depends on M4 frozen pipeline |
| **9** | **Individual Q&A defense** | **10%** | 10-minute individual oral examination per student covering deep math/code ownership of own work package AND end-to-end pipeline architecture, contracts, and team results. | Each Member | M4 | `docs/work_packages/*.md` (Sec. 23 Q&A bank) | Mock 10-min defense Q&A per member at Gate 4 | Individual oral defense performance | Inability to explain own NumPy code, border modes, or team's main findings | `Planned` | Continuous learning across M1–M4 |

---

## 7. Bonus Plan (+5% Maximum, Scoped Safely in M3/M4)

Bonus tasks are strictly **gated behind core M1–M4 completion** so they never jeopardize the 90% core grade:
1. **GitHub Actions CI Unit Tests (M2/M3):** Automated `pytest` + `<= 95` char line-length check + forbidden-import check (rejects `torch`/`tensorflow`/`sklearn`) via `.github/workflows/ci.yml`.
2. **Interactive Classical DIP Web Demo (M4):** Lightweight 6-module **Streamlit** web app (`app/streamlit_app.py`) allowing an instructor to upload an unseen EL image, adjust classical parameters, and inspect intermediate stages + quantification live.
3. **Lossless Mask Compression Study (M4):** Pure NumPy **Run-Length Encoding (RLE)** and **Huffman coding** benchmark on `{0, 1}` defect masks comparing compression ratio against raw storage.
4. **Cross-Dataset Generalization Benchmark (M4):** Zero-tuning evaluation of frozen Pipeline C on verified Kaggle `SolarCells` EL subset (only if `validate_dataset.py` confirms modality & binary mask compatibility).
5. **Vectorized Runtime Optimization (M4):** Speedup benchmark replacing naive spatial loops with vectorized NumPy / integral-image ops, documented in `experiment_log.csv`.

---

## 8. Technical Report Plan (8–10 Page IEEE Two-Column PDF)

*Page budget excludes References and Appendix.*

| Report Section | Target Pages | Primary Author(s) | Required Tables, Figures & Content |
| :--- | :---: | :---: | :--- |
| **Abstract & I. Introduction** | 1.0 | M1 | PV EL inspection motivation, classical DIP constraints, RQ & hypotheses H1–H4. |
| **II. Related Classical DIP Work** | 0.75 | M1, M4 | Classical spatial/frequency/morphological EL inspection literature (no DL dependence). |
| **III. Dataset Validation & Exploratory Analysis** | 1.75 | M2, M3 | MSPS validation summary table, dev/test split hygiene, intensity histograms, log-FFT spectra, resolution & quantization curves, *Findings->Design Decisions* table. |
| **IV. Proposed SolarEye Methodology** | 2.5 | M1, M2, M3, M4 | System architecture diagram, dark-defect polarity math, noise models, restoration/frequency/enhancement/segmentation/morphology equations & NumPy algorithm boxes. |
| **V. Experimental Results, Ablations & Failure Analysis** | 2.25 | M1, M4 | Baseline 0/1 vs. Pipelines A/B/C table (IoU, Dice, P/R, Area/Count Error, Runtime), 3x3 noise robustness (`mean +/- std`), component ablations, $\ge 20$ worst test-image failure taxonomy. |
| **VI. Conclusion, Deployment & Team Contributions** | 0.75 | M1 | Hypothesis verification summary, classical limitations, deployment/Colab timing, team contribution summary. |
| **References & Appendix** | *(Excluded)* | All | IEEE citations, AI-assistance disclosure, full hand-worked numerical examples, Colab runtime log. |
| **Total Core Body** | **9.0 pages** | — | Safely centered inside the **8–10 page** IEEE requirement. |

---

## 9. Pitch (10 Min) & Individual Defense (10 Min/Student) Plan

### 9.1 10-Minute Team Pitch + Live Demo Structure
- **0:00–1:30 (M1):** Real-world PV EL problem, 100% classical DIP constraint, RQ & Baselines vs. Pipelines A/B/C architecture.
- **1:30–3:30 (M2 & M3):** MSPS validation + leakage-free split + key EDA insights (dark-defect polarity, uneven illumination, quantization limit).
- **3:30–5:30 (M4 & M1):** Baselines 0/1 failure modes vs. Pipeline C quantitative results (IoU, Dice, PSNR, Colab CPU runtime) & $\ge 20$-case failure analysis.
- **5:30–9:00 (All — Live Demo):** Run `src/run_pipeline.py` and `app/streamlit_app.py` on clean, noisy, and unseen EL images showing stage-by-stage intermediate maps, defect count/area printout, and experimental decision label.
- **9:00–10:00 (M1):** Bonus extensions summary & key takeaways.

### 9.2 10-Minute Individual Defense Readiness
Every member prepares concise 60-second verbal walkthroughs for:
1. Their exact NumPy implementations, border handling (`np.pad(..., mode='reflect')` == `cv2.BORDER_REFLECT_101`), and hand-worked numerical examples.
2. End-to-end data flow across **all** modules (why `uint8 {0,1}` dark=1 polarity matters, why masks use `INTER_NEAREST`, how empty masks affect IoU/Dice, and why Baseline 0 fails).

---

## 10. Phase 1 (M1/M2) Integration Checklist (Team Leader Playbook)

Member 1 executes Phase 1 integration in this **exact dependency & review order** so downstream modules never break on shifting contracts:

### Step 1: Milestone 1 (`m1-topic-settled` — Week 9)
1. **Merge Order:**
   - **(1) Member 1 PR (`feature/m01-repo-skeleton`):** `README.md`, `requirements.txt`, `src/config.py`, `configs/dataset.yaml`, `configs/baseline_0.yaml`, `configs/baseline_1.yaml`, `experiments/experiment_log.csv` 16-col header -> **Reviewed by Member 2**.
   - **(2) Member 2 PR (`feature/m01-dataset-validation`):** `data/README.md`, `data/download_dataset.py`, `data/validate_dataset.py` -> **Reviewed by Member 1**.
   - **(3) Member 3 PR (`feature/m01-analysis-plan`):** `notebooks/01_image_analysis.ipynb` skeleton & hypothesis matrix -> **Reviewed by Member 2**.
   - **(4) Member 4 PR (`feature/m01-baseline-spec`):** Baseline 0 & 1 contract stubs & dark-defect polarity test fixtures -> **Reviewed by Member 1**.
2. **M1 Gate Test Command:**
   ```bash
   python -m py_compile src/config.py data/validate_dataset.py
   pytest tests/test_contracts.py -v
   python data/validate_dataset.py --help
   ```
3. **Tag:** `git tag -a m1-topic-settled -m "M1: Topic, contracts, and validation scripts settled"`

### Step 2: Milestone 2 (`m2-baselines-ready` — Week 10)
1. **Dependency & Merge Order (Strict):**
   - **(1) Member 2 PR (`feature/m02-data-loader-splits`):** `src/data.py`, `data/splits/dev_manifest.csv`, `data/splits/test_manifest.csv`, `tests/test_data.py` -> **Reviewed by Member 1** *(blocks all M2 evaluation runs)*.
   - **(2) Member 1 PR (`feature/m02-metrics-eval`):** `src/metrics.py`, `src/pipeline.py` (Baseline 0/1 wiring), `src/evaluate.py`, `src/run_pipeline.py`, `tests/test_metrics.py` -> **Reviewed by Member 2**.
   - **(3) Member 4 PR (`feature/m02-baselines`):** Pure Baseline 0 (`raw < 127`) & Baseline 1 (Otsu NumPy + `3x3` opening) in `src/segmentation.py` & `src/morphology.py`, `tests/test_baselines.py` -> **Reviewed by Member 3 & Member 1**.
   - **(4) Member 3 PR (`feature/m02-image-analysis`):** Completed `notebooks/01_image_analysis.ipynb` (histograms, FFT, spatial-resolution & gray-level quantization studies on Dev set) -> **Reviewed by Member 1**.
2. **M2 Gate Test & Baseline Execution Commands:**
   ```bash
   pytest tests/test_contracts.py tests/test_data.py tests/test_metrics.py tests/test_baselines.py -v
   python -m src.run_pipeline --config configs/baseline_0.yaml --manifest data/splits/dev_manifest.csv --evaluate
   python -m src.run_pipeline --config configs/baseline_1.yaml --manifest data/splits/dev_manifest.csv --evaluate
   ```
3. **Verify:** Confirm `experiments/experiment_log.csv` has valid 16-column rows for Baseline 0 & Baseline 1, per-image CSVs and failure/success montages exist under `experiments/results/` and `experiments/figures/`, and `test_manifest.csv` remains untouched.
4. **Tag:** `git tag -a m2-baselines-ready -m "M2: Data split, metrics, EDA, and Baseline 0/1 verified"`
