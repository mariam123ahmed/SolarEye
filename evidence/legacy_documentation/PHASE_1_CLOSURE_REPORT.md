# SolarEye — Phase 1 Closure Report (Milestones 1 & 2)

**Course:** CSE281 Digital Image Processing — Alamein International University  
**Scope:** Strictly **Milestone 1 (Topic Settled)** and **Milestone 2 (Baselines Ready)**  
**Report Date:** 2026-11-25  
**Team Arrangement:** 4 Members (*consolidated from 5–6 member specification — **pending instructor approval***)

---

## 1. Executive Readiness Summary

- **Technical Readiness (Milestones 1 & 2):** **READY & VERIFIED LOCALLY.** All Phase 1 modules (`src/config.py`, `src/data.py`, `src/metrics.py`, M2 `src/segmentation.py`, M2 `src/morphology.py`, M2 `src/pipeline.py`, M2 `src/evaluate.py`, `src/run_pipeline.py`, `data/download_dataset.py`, `data/validate_dataset.py`), EDA notebook (`notebooks/01_image_analysis.ipynb`), Colab reproduction notebook (`notebooks/00_SolarEye_Phase1_Colab.ipynb`), and Phase 1 Streamlit baseline dashboard (`app/streamlit_app.py`) are implemented, tested (`26 passed, 10 skipped M3 tests`), and executed on the real MSPS dataset (`1,507` pairs: `1,004` Dev / `503` held-out Test).
- **Milestones 3 & 4 Boundary Respected:** **STRICTLY STOPPED AT MILESTONE 2.** Pipelines A, B, and C, advanced ROI segmentation, restoration filters, frequency filtering, advanced morphology, parameter tuning, ablations, and held-out test evaluation remain unimplemented (`NotImplementedError` / `Planned`) for subsequent development weeks.
- **GitHub Collaboration Readiness:** **PENDING TEAM EXECUTION.** Workflow, branch naming, PR templates, CI checks, and integration guides are ready, but **no GitHub commits, branches, pull requests, or peer reviews have occurred yet** — each member must contribute incrementally from their own GitHub account.
- **Google Colab Runtime Status:** `notebooks/00_SolarEye_Phase1_Colab.ipynb` was executed end-to-end across all `13` code cells in a local **Python 3.13.15** environment (`nbclient`); live browser execution inside a free Google Colab CPU session (including `google.colab.files.upload()` and Colab-specific widget rendering) has **not** been executed directly here and must be verified by the team on Colab.

---

## 2. Milestone 1 & 2 Requirement Verification Matrix

| Spec Req | Milestone | Implementation File(s) | Owner(s) | Verification Evidence | Actual Status |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Problem Formulation, Client, Error Costs & Primary Metric (IoU)** | M1 | `README.md`, `docs/SPECIFICATION_AUDIT.md`, `docs/PROJECT_MASTER_PLAN.md` | M1 | Dark-defect EL inspection formulated; IoU + MSE/PSNR/Dice/P/R/Area/Count Error justified | **Verified** |
| **4-Member Role Consolidation (from 5–6 spec)** | M1 | `docs/TEAM_CONTRIBUTIONS.md`, `docs/SolarEye_Phase1_Team_Leader_Guide.md` | M1 (All) | All work packages & $\ge 2$ NumPy ops/member preserved; **awaiting formal instructor sign-off** | **Pending instructor approval** |
| **Dataset Download & Checksum Verification (`MSPS`)** | M1–M2 | `data/download_dataset.py` | M2 | Downloaded `MSPS.zip` from Zenodo (`360,415,905` bytes, MD5 `25d8fdaa8c9f2f7cf114d9c1f44c0bce`, CC BY 4.0) | **Executed & Verified** |
| **Dataset Validation (Pairing, Shapes, Encoding, Duplicates, Polarity)** | M1–M2 | `data/validate_dataset.py`, `data/validation_report.json` | M2 | `1,507` pairs (`(590, 640, 3)` `uint8`, `labels01` `{0,1}`), `0` corrupt/mismatched/empty/SHA dupes, `98.27%` dark defects | **Executed & Verified** |
| **Official Split Preservation & Leakage Prevention** | M2 | `src/data.py`, `data/splits/dev_manifest.csv`, `data/splits/test_manifest.csv` | M2 | `1,004` Dev (`train`) vs `503` Held-Out Test (`test`), `0` ID/SHA overlap; test set untouched | **Executed & Verified** |
| **Consistent Data Loader, `BGR->RGB`, `INTER_NEAREST` & Noise (`seed=42`)** | M2 | `src/data.py`, `tests/test_data.py` | M2 | `6/6` tests pass (RGB/palette masks, shape mismatch error, corrupt file guard, deterministic Gaussian/S&P/Speckle/Poisson) | **Executed & Verified** |
| **Metrics Module (`MSE`, `PSNR`, `IoU`, `Dice`, `P/R`, `Area`, `Count`)** | M2 | `src/metrics.py`, `tests/test_metrics.py` | M1 | `5/5` tests pass (`4x4` hand math `MSE=2.0`, `PSNR=45.1205 dB`, `IoU=0.5`, `Dice=2/3`, `MSE=0->inf`, empty mask `1.0`) | **Executed & Verified** |
| **Scientific Image Analysis (Histograms, FFT, Resolution & Quantization)** | M2 | `notebooks/01_image_analysis.ipynb`, `experiments/results/dev_image_analysis_stats.csv`, `eda_*.csv` | M3 | Executed on `1,004` Dev (`contrast_gap=36.90+/-18.67`, `illum_range=186.14`) + `N=50` sweeps (`0.5x` lowest usable scale; `32` levels lowest usable quantization) | **Executed & Verified** |
| **Mandatory Baseline 0 (`raw < 127`) & Baseline 1 (Otsu + `3x3` Opening)** | M2 | `src/segmentation.py`, `src/morphology.py`, `src/pipeline.py`, `tests/test_baselines.py`, `tests/test_segmentation.py`, `tests/test_morphology.py` | M4 & M1 | Pure Baselines 0 & 1 + OpenCV Otsu/erosion/dilation parity pass (`8/8` tests); executed on all `1,004` Dev images (`B0 IoU=0.001159`, `10.27 s`; `B1 IoU=0.001860`, `53.29 s`; warm Colab NB `3.18 s` / `10.92 s`; `0.000e+00` repro delta) | **Executed & Verified** |
| **Pinned Dependencies (`==`) & Code Quality (`<=95` chars, No-ML)** | M1–M2 | `requirements.txt`, `.github/workflows/ci.yml` | M1 | PEP 508 exact `==` pins for Python `3.11` & `3.12+`; `25` `.py` files compile; `0` lines `>95` chars; `0` ML imports | **Verified** |
| **Colab Reproduction Notebook (14 Cells, Interactive Widget + Export)** | M2 | `notebooks/00_SolarEye_Phase1_Colab.ipynb` | M1 | Executed end-to-end (`13/13` code cells) locally via `nbclient`; live Colab browser checks pending | **Executed Locally (Colab Session Pending)** |
| **GitHub Team Workflow, Peer-Reviewed PRs & Milestone Tags (`m1`, `m2`)** | M1–M2 | `docs/GITHUB_WORKFLOW.md`, `docs/SolarEye_Phase1_Team_Leader_Guide.md`, `.github/` | All | Templates & merge order finalized; **awaiting real student commits, PR reviews & tags on GitHub** | **Pending team GitHub execution** |

---

## 3. Observed Baseline & Image Analysis Summary (Real MSPS Dev Set, `N = 1,004`)

- **Archive vs. Publisher Count Note:** The `wch313/MSPS-Dataset` README states *"1,000 training and 500 test (1,500 total)"*, whereas the downloaded Zenodo archive actually contains **`1,004` training pairs (`dev`) and `503` test pairs (`test`), totaling `1,507` pairs**.
- **Baseline 0 (`raw < 127`):** `mean IoU = 0.001159 ± 0.002459` (max `0.026088`), `Dice = 0.002303`, `Precision = 0.001169`, `Recall = 0.124072`, `Area Error = 5.9121%`, `Count Error = 19.29`, `total runtime = 10.27 s` (`3.18 s` warm).
- **Baseline 1 (NumPy Otsu + `3×3` rect opening):** `mean IoU = 0.001860 ± 0.003120` (max `0.034282`), `Dice = 0.003694`, `Precision = 0.001869`, `Recall = 0.242296`, `Area Error = 7.0218%`, `Count Error = 11.12`, `total runtime = 53.29 s` (`10.92 s` warm).
- **Root Cause of Low Baseline IoU:** Dark chamfered cell corners, outer borders, and the vertical inter-cell gap cover `~6–7%` of image pixels below the global threshold, while genuine MSPS defects cover `~0.05%` (`1–821 px²`). Periodic horizontal busbars also produce strong harmonics in centered log-FFT spectra. These observations directly motivate **Milestone 3** proposals (active-silicon ROI masking, local illumination normalization, adaptive/Sauvola thresholding, busbar suppression, and tuned morphological refinement).

---

## 4. Remaining Blockers & Google Colab Reproduction Instructions

### Remaining Blockers (Honest Disclosure)
1. **Instructor Approval:** Written confirmation of the **4-member team arrangement** (vs. 5–6 in the official spec).
2. **GitHub Collaboration History:** Team must initialize the shared GitHub repository, push `main` seed commit, and complete peer-reviewed feature-branch PRs from each member's real GitHub account before tagging `m1-topic-settled` and `m2-baselines-ready`.
3. **Live Google Colab Verification:** Because this closure ran in a local Python 3.13.15 environment, the following checks still require a **live Google Colab CPU session**:
   - Interactive `google.colab.files.upload()` prompt (if cloning is not used).
   - Interactive `ipywidgets` button/upload rendering in Colab's browser output cell (Cell 13).
   - Fresh Colab pip dependency resolution & end-to-end Zenodo download timing on Colab's Ubuntu Linux runtime (Python 3.11 / 3.12).
4. **Milestones 3 & 4:** Intentionally deferred to next week's Milestone 3 and subsequent Milestone 4 development phases (including the final `< 10` minute full-pipeline Colab CPU runtime check).

### Google Colab Reproduction Steps
1. Open [Google Colab](https://colab.research.google.com/) on a **free CPU runtime**.
2. Open `notebooks/00_SolarEye_Phase1_Colab.ipynb`.
3. In **Cell 1**, set `GITHUB_REPO_URL` to your team's GitHub URL (or upload `SolarEye_Phase1_Final_Repository.zip` when prompted).
4. Execute **Cells 1–14** sequentially and verify `0` failed tests in Cell 8, `0.000e+00` IoU reproducibility delta in Cell 11, and clean export of `experiments/SolarEye_Phase1_Export.zip` in Cell 14.

---

## 5. Final Phase 1 Readiness Decision

- **Technical Phase 1 (Milestones 1 & 2) Status:** **CLOSED & VERIFIED LOCALLY** (`26/26` Phase 1 tests passing, `0` failed, `10` future M3 tests cleanly skipped; `0` lines `> 95` chars; real MSPS dataset validated; `1,004` Dev baselines & EDA executed and reproduced).
- **Administrative / Collaborative Closure Conditions:** Contingent on (1) instructor approval of the 4-member roster, (2) genuine member PR merges & milestone tags on GitHub, and (3) a quick live-session verification of `00_SolarEye_Phase1_Colab.ipynb` on Google Colab CPU.
