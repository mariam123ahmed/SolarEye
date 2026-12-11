# Work Package M04 — Member 1: Tech Lead, Freeze, Test Evaluation & Demo Integration

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 3 Passes)**
> **Phase / Milestone:** Phase 3 — Milestone 4 (Results Frozen & Final Submission — Weeks 13–14)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 4 complete until Gate 3 (`m3-stages-working`) passes. Do NOT evaluate on `data/splits/test_manifest.csv` until ALL member ablations on `dev_manifest.csv` are finished and final hyperparameters are frozen in Git!
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = 1,000 train; `test_manifest.csv` = 500 held-out test, unlocked ONLY after `m4-config-frozen`).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 3 (`m3-stages-working`) passes and Members 2, 3, 4 have merged all dev-set ablations (`dev_manifest.csv` = 1,000 MSPS train).
- [ ] **(Planned — Future Phase)** Centralize and audit all 16 columns of `experiments/experiment_log.csv`.
- [ ] **(Planned — Future Phase)** Branch `feature/m04-freeze-test-eval` and freeze final `configs/pipeline_{a,b,c}.yaml` **BEFORE** touching `test_manifest.csv` (`m4-config-frozen`).
- [ ] **(Planned — Future Phase)** Verify all NumPy ops (`ideal_frequency_mask`, `butterworth_frequency_mask`, etc.) pass `python -m unittest discover -s tests -v`.
- [ ] **(Planned — Future Phase)** Run frozen Baselines 0/1 + Pipelines A/B/C once on `test_manifest.csv` (500 held-out MSPS test) via `src/evaluate.py` / `src/run_pipeline.py`.
- [ ] **(Planned — Future Phase)** Run 3 noise levels $\times$ 3 random seeds (`[42, 123, 999]`) robustness suite (`mean ± std` via `np.mean` / `np.std(ddof=1)`) and verify `< 10 min` Colab CPU runtime.
- [ ] **(Planned — Future Phase)** Hand off frozen test predictions to Member 4 for `>= 20`-image failure analysis (`experiments/results/`).
- [ ] **(Planned — Future Phase)** Branch `feature/m04-demo-report-release` and integrate the 6-module Streamlit demo (`app/streamlit_app.py`) with non-certification disclaimer.
- [ ] **(Planned — Future Phase)** Integrate 8–10 page IEEE report (`report/SolarEye_IEEE_Report.pdf`), Team Contributions, and AI-Assistance Disclosure.
- [ ] **(Planned — Future Phase)** Run `python -m unittest tests/test_end_to_end_freeze.py -v`, secure peer approval from **Member 2** & **Member 4**, and push `m4-results-frozen` + `v1.0` tags.

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 1 |
| **Role** | Tech Lead, Config Freeze, Held-Out Test & Robustness Runner, Demo & Report Lead |
| **Primary Deliverables (M4)** | Frozen `configs/pipeline_{a,b,c}.yaml`, centralized `experiments/experiment_log.csv`, held-out test & 3x3 noise robustness evaluation (`src/evaluate.py` / `src/run_pipeline.py`), `app/streamlit_app.py` (6-module interactive demo), IEEE Report integration & `v1.0` Git tag |
| **Peer Reviewers** | Member 2 (Primary — verifies freeze commit hash, test metrics, and `experiment_log.csv`), Member 4 (Secondary — verifies failure-analysis separation & UI disclaimer) |

---

## 2. Milestone Objectives

Milestone 4 freezes the entire SolarEye classical DIP system, conducts unbiased held-out testing, verifies runtime compliance, and delivers final submission artifacts:
1. Centralize and validate `experiments/experiment_log.csv` across all 4 members (dev-set tuning history).
2. **Enforce Test Freeze Protocol:** Lock final hyperparameters in `configs/pipeline_a.yaml`, `configs/pipeline_b.yaml`, and `configs/pipeline_c.yaml` **BEFORE** touching `data/splits/test_manifest.csv` (commit and tag `m4-config-frozen` first).
3. Run the frozen Baselines 0 & 1 and Pipelines A, B, and C once on `test_manifest.csv`, plus a **3 noise levels $\times$ 3 random seeds** (`[42, 123, 999]`) robustness evaluation reporting **mean $\pm$ std**.
4. Verify end-to-end execution stays well under the **10-minute Google Colab CPU runtime budget** and log exact per-stage timings.
5. Integrate the 6-module interactive Streamlit/Gradio demo (`app/streamlit_app.py`), lead IEEE 8–10 page report integration (Abstract, Introduction, Deployment, Team Contributions, AI Disclosure), coordinate the 10-min Pitch + Live Demo, and publish the final `v1.0` tag.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M4 (Member 1) |
| :--- | :--- | :--- |
| **Page 1** | Final Week 14 Submission | Classical DIP only, 90% team + 10% individual defense, up to 5% bonus, `v1.0` release. |
| **Page 3** | Colab CPU Runtime Budget | Entire evaluation & reproduction pipeline executes on Google Colab CPU in `< 10 minutes`. |
| **Page 7** | Team Integration & Accountability | Centralized `experiment_log.csv`, verified team contributions, peer review of Tech Lead PRs. |
| **Page 8** | Held-Out Testing & Robustness | Config frozen before held-out test set; 3 noise levels $\times$ 3 seeds robustness (mean $\pm$ std). |
| **Page 9** | Technical Report | 8–10 page IEEE PDF (excluding references & appendix), reproducible notebooks, AI disclosure. |
| **Page 10** | Pitch, Live Demo & Defense | 10-min team pitch + live demo (6-module interactive app) + 10-min individual defense. |
| **Page 11** | Grading Rubric & Bonus | Full 9-criterion compliance (100%) + bonus items (CI tests, Streamlit demo, speed profiling). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 3 Passed (`m3-stages-working`) | All | Milestone 3 | Pipelines A, B, C and all member NumPy ops passing unit tests on dev set. |
| M4 Dev Ablations (M2, M3, M4) | Members 2, 3, 4 | Early Week 13 | All dev-set parameter sweeps must complete BEFORE Member 1 freezes configs! |
| `src/evaluate.py` failure export hooks | Member 4 | M4 Week 13 | Needs frozen test prediction masks to run `>= 20` worst-case failure analysis. |

---

## 5. Detailed Implementation Tasks

1. **Experiment Log Centralization & Audit:**
   - Merge dev-set ablation logs from Members 2, 3, and 4 into `experiments/experiment_log.csv`, validating all 16 columns (`run_id,date,author,pipeline,stage,method,parameters,random_seed,processing_time_s,dataset_split,metric_name,metric_value,secondary_metrics,config_file,git_commit,notes`).
2. **Pre-Test Configuration Freeze:**
   - Select winning dev-set hyperparameters for `configs/pipeline_{a,b,c}.yaml` jointly with Members 2–4.
   - Commit frozen configs (`chore(m4): freeze pipeline configs prior to test evaluation`) BEFORE running `test_manifest.csv`.
3. **Held-Out Test Evaluation & 3x3 Robustness Suite (`src/evaluate.py` / `src/run_pipeline.py`):**
   - Run Baseline 0, Baseline 1, Pipeline A, Pipeline B, and Pipeline C on `data/splits/test_manifest.csv` (`--allow-test-freeze`).
   - Run robustness stress test across **3 noise levels** (e.g., Gaussian $\sigma \in \{10, 20, 30\}$ and Salt-and-Pepper $p \in \{0.02, 0.05, 0.10\}$) $\times$ **3 random seeds** (`42, 123, 999`), aggregating `mean ± std` for IoU, Dice, F1, Area Error %, Count Error, and Restoration PSNR.
   - Measure total Colab CPU wall-clock time (`< 10 min`) and per-stage milliseconds/image.
4. **6-Module Interactive Demo Integration (`app/streamlit_app.py`):**
   - Wire all 6 modules to live `src/pipeline.py` calls: (1) Image Upload / Sample EL Selector, (2) Pipeline Selector (Baseline 0/1, Pipeline A/B/C) & Classical Parameter Controls, (3) Intermediate Stage Gallery (Enhancement -> Restoration/FFT -> Segmentation -> Morphology), (4) Connected-Component Overlay & Bounding Boxes, (5) Quantitative Defect Table & Experimental Triage Decision, (6) Methodology & Non-Certification Academic Disclaimer.
   - Verify BGR->RGB conversion on any color display and zero ML/DL imports.
5. **Report Integration, Pitch & `v1.0` Release:**
   - Assemble IEEE 8–10 page LaTeX/PDF (`report/`): Abstract, Section I (Intro & Motivation), Section II/III (System Architecture & Pipeline Integration), Section VI (Deployment & Runtime), Team Contributions table, and AI-Assistance Disclosure.
   - Tag `m4-results-frozen` after test freeze and `v1.0` after final verification on GitHub.

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Freeze / Update** | `configs/pipeline_a.yaml`, `pipeline_b.yaml`, `pipeline_c.yaml` | Locked optimal dev-set hyperparameters before test run. |
| **Implement / Update** | `src/evaluate.py` | Aggregate test metrics, `mean ± std` across seeds/noise levels, Colab runtime summary. |
| **Implement / Update** | `app/streamlit_app.py`, `app/README.md` | Full 6-module interactive classical DIP demo app with live stage inspection. |
| **Update (Append)** | `experiments/experiment_log.csv` | Centralized dev ablations + frozen test + 3x3 robustness logs. |
| **Create** | `experiments/results/test_summary.csv`, `robustness_3x3.csv` | Frozen final benchmark tables for report & notebooks. |
| **Create / Update** | `tests/test_end_to_end_freeze.py` | Verify `experiment_log.csv` schema, deterministic seed repeatability, and `app/` imports. |
| **Create / Finalize** | `report/SolarEye_IEEE_Report.pdf` (source in `report/`) | Complete 8–10 page IEEE report (excluding refs & appendix). |

---

## 7. Proposed Function Signatures

```python
# src/evaluate.py
def evaluate_split(
    manifest_path: Path,
    pipeline_name: str,
    config: dict,
    allow_test_freeze: bool = False,
) -> tuple[pd.DataFrame, dict]: ...

def run_noise_robustness_suite(
    manifest_path: Path,
    pipeline_name: str,
    config: dict,
    noise_type: str = "gaussian",
    levels: tuple[float, ...] = (10.0, 20.0, 30.0),
    seeds: tuple[int, ...] = (42, 123, 999),
) -> pd.DataFrame: ...

def summarize_mean_std(df: pd.DataFrame, metric_cols: list[str]) -> dict[str, str]: ...
```

---

## 8. Input / Output Contracts

| Artifact / Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| `evaluate_split` | `manifest_path` (`dev` or frozen `test`), `config` `dict` | `(per_image_df, summary_dict)` with `mean` & `std` of IoU, Dice, Precision, Recall, Area Error, Count Error, `total_runtime_s`. |
| `run_noise_robustness_suite` | `levels` (3 levels), `seeds=(42, 123, 999)` | `DataFrame` with `level`, `seed`, `mean_iou`, `std_iou`, `mean_psnr`, `std_psnr`, `mean_dice`. |
| `app/streamlit_app.py` | User-uploaded PNG/JPG or sample EL image (`uint8`) | Interactive 6-module UI displaying RGB-converted figures, `{0,1}` defect overlay, CC table, and disclaimer. |

---

## 9. Mathematical Background

1. **Multi-Seed Mean and Sample Standard Deviation ($K = 3$ seeds):**
   $$\bar{x} = \frac{1}{K} \sum_{k=1}^{K} x_k, \qquad s = \sqrt{\frac{1}{K - 1} \sum_{k=1}^{K} (x_k - \bar{x})^2}$$
2. **Core Evaluation Metrics Verified Across Frozen Test Set:**
   $$\text{IoU} = \frac{|A \cap B|}{|A \cup B|}, \quad \text{Dice} = \frac{2 |A \cap B|}{|A| + |B|}, \quad \text{MSE} = \frac{1}{HW}\sum (I - \hat{I})^2, \quad \text{PSNR} = 10\log_{10}\!\left(\frac{255^2}{\text{MSE}}\right)$$
3. **2D Filtering Output Dimension Check (preserved across frozen configs):**
   $$H_{\text{out}} = \left\lfloor \frac{N - F + 2P}{S} \right\rfloor + 1$$

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for run_noise_robustness_suite
def run_noise_robustness_suite(manifest_path, pipeline_name, config, noise_type, levels, seeds):
    records = []
    for level in levels:
        for seed in seeds:
            # Load clean image, inject deterministic noise with `seed`
            # Run frozen pipeline_fn(noisy_img, config)
            # Score pred_mask vs gt_mask and restored vs clean (PSNR)
            records.append({"level": level, "seed": seed, "iou": iou, "psnr": psnr, ...})
    df = pd.DataFrame(records)
    # Group by `level` and compute mean and ddof=1 std across the 3 seeds
    return df
```

---

## 11. NumPy Implementation Requirements

Member 1 carries forward M3's pure NumPy implementations (`ideal_frequency_mask`, `butterworth_frequency_mask`, `gaussian_frequency_mask` in `src/frequency_masks.py`) and adds NumPy-based deterministic statistical aggregation (`np.mean`, `np.std(..., ddof=1)`) plus frozen-pipeline contract validation checks in `src/evaluate.py` (verifying `np.unique(mask)` is a subset of `{0, 1}` across every single test image).

---

## 12. Library Equivalence Checks

- Verify `src/frequency_masks.py` remains identical (`np.array_equal` / `< 1e-12` diff) after any M4 config updates.
- Verify `src/evaluate.py` `mean` and `std (ddof=1)` match `pandas.Series.mean()` and `pandas.Series.std(ddof=1)` within `1e-12` and that repeated runs with `seed=42` produce `np.array_equal(mask_run1, mask_run2) == True` (100% deterministic!).
- Verify all `src/` NumPy implementations continue to pass their M3 library equivalence suites under CI (`tests/test_*.py`).

---

## 13. Hand-Calculation Examples

### Example A: 3-Seed Robustness Mean ± Std + IoU + PSNR + Size Check
Suppose on a $5 \times 5$ test patch ($N=5$, $3\times 3$ filter $F=3$, `reflect` pad $P=1$, stride $S=1$), output size is $\frac{5 - 3 + 2(1)}{1} + 1 = 5$.
At noise level $\sigma = 20$ across 3 random seeds (`42, 123, 999`), Pipeline C achieves restoration MSE values `{36.0, 49.0, 25.0}` and segmentation IoUs on a $4 \times 4$ GT mask $B$ (`|B| = 6`):
- **Seed 42:** $|A| = 6, |A \cap B| = 5 \implies |A \cup B| = 6 + 6 - 5 = 7 \implies \text{IoU}_1 = \frac{5}{7} = 0.7143$; $\text{PSNR}_1 = 10\log_{10}(255^2 / 36) = 32.5678\text{ dB}$.
- **Seed 123:** $|A| = 5, |A \cap B| = 4 \implies |A \cup B| = 5 + 6 - 4 = 7 \implies \text{IoU}_2 = \frac{4}{7} = 0.5714$; $\text{PSNR}_2 = 10\log_{10}(255^2 / 49) = 31.2290\text{ dB}$.
- **Seed 999:** $|A| = 6, |A \cap B| = 5 \implies \text{IoU}_3 = 0.7143$; $\text{PSNR}_3 = 10\log_{10}(255^2 / 25) = 34.1514\text{ dB}$.
- **Mean IoU:** $\bar{x} = \frac{0.7143 + 0.5714 + 0.7143}{3} = 0.6667$.
- **Sample Std IoU ($ddof=1$):**
  $$s = \sqrt{\frac{(0.0476)^2 + (-0.0952)^2 + (0.0476)^2}{2}} = \sqrt{\frac{0.013605}{2}} = 0.0825 \implies \text{IoU} = 0.6667 \pm 0.0825.$$

---

## 14. Required Experiments

1. **Frozen Held-Out Test Comparison (E-M4-1A):** Run Baseline 0, Baseline 1, Pipeline A, Pipeline B, and Pipeline C on `data/splits/test_manifest.csv` using locked `configs/*.yaml` (single post-freeze run; zero post-hoc tuning).
2. **3 Noise Levels $\times$ 3 Seeds Robustness Study (E-M4-1B):** Evaluate Pipeline C (and Baseline 1 for comparison) across 3 Gaussian levels + 3 Salt-and-Pepper levels $\times$ seeds `[42, 123, 999]`, reporting `mean ± std`.
3. **Colab CPU Runtime & Stage Latency Audit (E-M4-1C):** Time full test-set evaluation on Google Colab CPU (`< 10 min` limit) and log stage-by-stage ms/image.

---

## 15. Required Tables & Visualizations

1. **Table M4-1.1:** Final Held-Out Test Results Table (Baseline 0 vs Baseline 1 vs Pipeline A vs Pipeline B vs Pipeline C — IoU, Dice, Precision, Recall, Area Error %, Count Error, ms/image).
2. **Table M4-1.2:** 3x3 Robustness Table (`mean ± std` across noise levels & seeds).
3. **Table M4-1.3:** Colab CPU Stage-by-Stage Runtime Budget Verification Table.
4. **Figure M4-1.1:** Pipeline Progression & Robustness Error-Bar Plots (`mean ± std` vs noise level).
5. **Figure M4-1.2:** Screenshot / Capture of the 6-Module Streamlit Demo UI for Live Pitch Deck.

---

## 16. Unit Tests & Acceptance Criteria

- `tests/test_end_to_end_freeze.py`:
  - Validates `experiments/experiment_log.csv` has exact 16-column header and zero NaN/malformed rows.
  - Verifies deterministic reproducibility (`seed=42` produces bit-identical output masks).
  - Smoke-tests `app/streamlit_app.py` helper functions and checks non-certification disclaimer string exists.
- Full `pytest` suite passes across all modules; line length `<= 95` chars; Colab CPU run `< 10 minutes`.

---

## 17. Expected GitHub Branch Names

- `feature/m04-freeze-test-eval`
- `feature/m04-demo-report-release`

---

## 18. Suggested Meaningful Commit Messages

- `chore(configs): freeze final dev-tuned pipeline_a, b, c configs`
- `exp(m04): run frozen held-out test and 3x3 noise robustness suite`
- `feat(app): integrate 6-module classical DIP Streamlit demo`
- `docs(report): assemble IEEE 8-10 page final report and AI disclosure`
- `chore(release): prepare v1.0 final submission checklist`

---

## 19. Pull Request Checklist

- [ ] Config freeze commit timestamped strictly *before* held-out test evaluation commit.
- [ ] Zero post-freeze hyperparameter edits applied to frozen test score.
- [ ] All 16 columns of `experiments/experiment_log.csv` complete and consistent with report tables.
- [ ] Colab CPU total runtime verified `< 10 minutes`.
- [ ] `app/streamlit_app.py` runs cleanly on unseen sample images with BGR->RGB conversion and disclaimer.
- [ ] IEEE report is strictly 8–10 pages (excluding references & appendix) and includes AI-assistance disclosure.
- [ ] Peer review approved by Member 2 and Member 4 before merge & `v1.0` tag.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 2 (audits git commit history to confirm config freeze preceded test evaluation, verifies 3x3 robustness logs).
- **Secondary Reviewer:** Member 4 (verifies failure analysis predictions come from frozen test outputs and demo displays CC measurements accurately).

---

## 21. Report-Section Responsibilities

In Milestone 4, Member 1 authors and integrates:
- **Abstract & Section I (Introduction & Problem Formulation)**
- **Section III-E (Integrated Pipeline Architecture & Reproducibility)**
- **Section VI (Deployment App, Colab CPU Timing & Team Contributions)**
- **AI-Assistance Disclosure & Final IEEE Formatting** (8–10 pages excluding refs/appendix).

---

## 22. Common Implementation Mistakes

1. **Tuning after seeing `test_manifest.csv` scores:** Even changing one morphology kernel size after reading test IoU invalidates the held-out test! Keep any post-test fix inside Member 4's separate *Post-Freeze Diagnostic Proposal* subsection, never overwriting the frozen test table.
2. **Reporting `std` across images vs across random seeds:** Clarify explicitly in table captions whether `±` denotes variation across **3 random seeds** (`ddof=1`) or across test images.
3. **Exceeding 10-minute Colab CPU budget:** Pure Python pixel loops in any stage will time out on 500 test images; enforce vectorized NumPy `sliding_window_view` across all modules.
4. **Demo app forgetting BGR->RGB or showing medical/safety certification claims:** Always convert OpenCV BGR to RGB and keep the non-certification disclaimer prominent.

---

## 23. Likely Individual Defense Questions

1. *Own work:* How did your team guarantee zero test-set leakage between Milestone 2, Milestone 3, and the Milestone 4 freeze?
2. *Own work:* Walk through your stage-by-stage timing breakdown—which stage dominates CPU time on 640x590 EL images, and why does total execution stay under 10 minutes on Colab CPU?
3. *Full pipeline:* Given an unseen EL image in the live demo, trace the exact tensor dtype and range at every stage boundary from raw PNG to triage decision.
4. *Full pipeline:* Why did Pipeline C outperform Baseline 0, Baseline 1, Pipeline A, and Pipeline B—and in which specific cases does Pipeline B or C still struggle?

---

## 24. Definition of Done

- [ ] Gate 3 verified passed prior to M4 work.
- [ ] All dev ablations merged and `configs/pipeline_{a,b,c}.yaml` frozen (`m4-config-frozen`) before touching `test_manifest.csv`.
- [ ] Held-out test evaluation + 3x3 noise robustness suite completed and logged in `experiments/experiment_log.csv`.
- [ ] `< 10 min` Colab CPU runtime verified and documented.
- [ ] 6-module Streamlit demo (`app/streamlit_app.py`) tested end-to-end on unseen images.
- [ ] IEEE 8–10 page report PDF finalized, pitch deck rehearsed, PRs peer-reviewed, and `v1.0` tag pushed on GitHub.
