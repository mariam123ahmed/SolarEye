# SolarEye — Final Week 14 Submission & Verification Checklist

**Update:** [Release handoff](RELEASE_HANDOFF_2026-12-04.md) is the current status. Checked historical entries do not certify full compliance or authorship.

**Repository:** `https://github.com/mariam123ahmed/SolarEye`  
**Team:** Mariam (M1), Fatma (M2), Fatima (M3), Habiba (M4)  
**Target Release:** `v1.0` (`m4-results-frozen` -> Final Submission)

---

## Gate 1 — Mandatory Constraints & Planning (Milestones 1–2)
- [x] Official CSE281 specification audited across all 11 pages; traced to `Requirements_Traceability_Matrix.xlsx`.
- [x] Strictly 100% Classical DIP verified (`0` ML/DL dependencies in `requirements.txt`, `src/`, `app/`, CI).
- [x] MSPS Dataset (`1,507` pairs, `590x640`, `labels01/` `{0,1}`, MD5 `25d8fdaa8c9f2f7cf114d9c1f44c0bce`) downloaded and validated (`data/validation_report.json`: `PASSED`, `0` corrupt, `0` dim mismatch, `0` SHA duplicates, `98.27%` dark-defect polarity).
- [x] Official `train` (`1,004` Dev) / `test` (`503` Held-Out Test) partition preserved (`data/splits/*.csv`).
- [x] Exploratory analysis (`notebooks/01_image_analysis.ipynb`), FFT spectra, resolution reduction, and gray-level quantization (`256->4`) studies executed.
- [x] Pure Baseline 0 (`raw < 127`) & Baseline 1 (`Otsu + 3x3 open`) executed on full Dev & Test splits.
- [ ] Written instructor approval on file for 4-member consolidation vs. 5–6 member specification *(Required administrative action)*.

## Gate 2 — Classical Stages, NumPy Parity & Dev Ablations (Milestone 3)
- [x] Assigned work packages collectively contain $\ge 2$ pure NumPy implementations with verified OpenCV/SciPy/skimage parity & hand-worked checks (`Mathematical_Verification.md`, `hand_math_verification.json`).
- [x] Spatial restoration study across 8 Gaussian/S&P/Speckle noise configurations (`m3_restoration_study.csv`).
- [x] Frequency-domain cutoff ($D_0=30, 60, 100$) ringing/blurring & busbar-notch study (`m3_frequency_study.csv`).
- [x] Spatial enhancement study across 11 operators (`m3_enhancement_study.csv`).
- [x] Dev-only parameter sweeps (`m4_parameter_sweeps_dev.csv`) & 7 controlled ablations (`m4_ablation_studies_dev.csv`) executed strictly on Dev split.

## Gate 3 — Frozen Test Evaluation, Failure Analysis & Reproducibility (Milestone 4)
- [x] Best Pipeline A, B, and C YAML configs frozen in `configs/frozen_manifest.json` BEFORE Test evaluation.
- [x] Full Held-Out Test evaluation (`N = 503`) executed once: Pipeline C improves IoU from `0.001099` (Baseline 0) and `0.001699` (Baseline 1) to **`0.238354`** (`Dice = 0.321622`, `Max IoU = 0.931507`).
- [x] `3 noise levels x 3 seeds` robustness curves completed (`m4_robustness_study.csv`).
- [x] `>= 20`-case worst Test failure taxonomy + root-cause stage + separate diagnostic fix completed (`Failure_Analysis_Report.md`).
- [x] Earlier local five-method compute-time sum on `503` Test images measured at `454.59s` (`7.58 min < 10 min`).
- [x] `41/41` pytest tests pass (`0` skipped, `0` failed); `0` Python lines `> 95` chars.
- [x] Original supplied Colab run: 13 code cells, 41 tests passed, C 133.94 s wall time. Evidence: `evidence/Colab_Executed_Original.ipynb`.
- [ ] Rerun reviewed portable notebook if needed; no frozen algorithm change.
- [ ] Execute supplemental Dev edge-method comparison and review student-authored NumPy evidence.
- [ ] Team member feature branches, peer-reviewed PRs, and Git tags (`m1..m4`, `v1.0`) pushed to `https://github.com/mariam123ahmed/SolarEye` *(Required team GitHub step)*.

## Gate 4 — Final Submission Artifacts
- [x] `Requirements_Traceability_Matrix.xlsx` (3 formatted sheets)
- [x] `SolarEye_Final_Technical_Report.pdf` + editable `.tex` / `.md` sources (`8–10` body pages verified)
- [x] `SolarEye_Final_Presentation.pptx` (executive slides + speaker notes + embedded figures)
- [x] 4 Individual Team-Member Review Packages (`Mariam`, `Fatma`, `Fatima`, `Habiba`)
- [x] `SolarEye_Final_Repository.zip` & `SolarEye_Final_Audit_Report.md`
