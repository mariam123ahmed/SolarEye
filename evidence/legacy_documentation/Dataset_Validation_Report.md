# SolarEye Dataset Investigation & Validation Report

**Document Owner:** Fatma (Member 2 — Data Engineering, Validation & Restoration)  
**Verified Status:** **MSPS Dataset Downloaded & Validated (`data/validation_report.json`: `PASSED`)**  
**Primary Dataset:** MSPS (*Monocrystalline Silicon Photovoltaic Cell Defect Segmentation Dataset*)

---

## 1. Dataset Metadata & License Audit

| Attribute | Value | Verification Source |
| :--- | :--- | :--- |
| **Title** | MSPS: Monocrystalline Silicon Photovoltaic Cell Defect Segmentation | `wch313/MSPS-Dataset` README / Zenodo |
| **Authors** | Shenshen Zhao, Yumeng Hao, Chuhan Wang, Qidong Li (*DACN*) | GitHub / Zenodo metadata |
| **Zenodo DOI / Record** | `10.5281/zenodo.21549573` (`records/21549573`) | Zenodo archive download |
| **Archive Size & Checksum** | `MSPS.zip` (`360,415,905` bytes / `360.42 MB`), MD5 `25d8fdaa8c9f2f7cf114d9c1f44c0bce` | `data/download_dataset.py` |
| **License** | **CC BY 4.0** (commercial & academic use permitted with attribution) | Zenodo license field |
| **Imaging Modality** | Production-line Electroluminescence (EL) two-cell crops | MSPS images + visual inspection |
| **Defect Severity Grading** | Grade A ($\le 0.01\%$ defect ratio), Grade B ($0.01\%$–$0.10\%$), Grade C ($> 0.10\%$) | MSPS README criteria |

---

## 2. Local Automated Validation Results (`data/validation_report.json`)

Executed via `python data/validate_dataset.py --data_dir data/raw/msps --output_json data/validation_report.json`:

| Validation Check | Result | Outcome |
| :--- | :---: | :---: |
| **Total Matched Image/Mask Pairs** | `1,507` (`1,004` official `train`, `503` official `test`) | **PASSED** |
| **Unmatched Images / Masks** | `0` unmatched images, `0` unmatched masks | **PASSED** |
| **Normalized Stem Collisions** | `0` stem collisions across splits | **PASSED** |
| **Spatial Dimensions** | All `1,507` images `(590, 640, 3)` align 1:1 with `(590, 640)` masks | **PASSED** |
| **Dtype & Channel Redundancy** | `uint8` PNG; `R == G == B` across all `1,507` EL images | **PASSED** |
| **Mask Format & Encoding** | `labels01/` mode `L` (`uint8`) strictly `{0, 1}` (`0=bg`, `1=defect`) | **PASSED** |
| **Corruption / Empty Mask Audit** | `0` unreadable/corrupted files, `0` empty GT masks | **PASSED** |
| **Exact Duplicate / Cross-Split Leakage** | `0` intra-split and `0` cross-split SHA-256 duplicates | **PASSED** |
| **Dark-Defect Polarity Fraction** | `0.9827471798274718` (`98.27%`, i.e., `1,481 / 1,507` have `mean(bg) > mean(fg)`) | **VERIFIED** |

---

## 3. Leakage-Free Dev/Test Split Verification

Following CSE281 Section 5, MSPS's official partition is preserved strictly in immutable manifests under `data/splits/`:

| Split File | Official Folder | Image Count | Share | Intended Purpose |
| :--- | :--- | :---: | :---: | :--- |
| [`data/splits/dev_manifest.csv`](../data/splits/dev_manifest.csv) | `MSPS/train/` | `1,004` | `66.62%` | EDA (`01_image_analysis.ipynb`), M2 Baselines, M3/M4 sweeps & ablations |
| [`data/splits/test_manifest.csv`](../data/splits/test_manifest.csv) | `MSPS/test/` | `503` | `33.38%` | Single frozen end-of-project evaluation & >=20 worst failure taxonomy |
| **Cross-Split Overlap** | `ID` & `SHA-256` | `0` IDs, `0` hashes | `0.00%` | Zero data leakage verified by `tests/test_data.py` |

*(For unsplit external datasets, `src/data.py:create_dev_test_split()` enforces deterministic `seed=42` `70/30` group-aware splitting with SHA-256 cross-split deduplication.)*

---

## 4. Exploratory Real-World Challenges Identified (`N=1,004` Dev EDA)

From `notebooks/01_image_analysis.ipynb` (`experiments/results/dev_image_analysis_stats.csv`):
1. **Structural Non-Uniform Borders & Inter-Cell Gaps:** Two-cell crops contain pitch-black borders, chamfered corners, and a central vertical dark gap (~6–7% of image pixels) that dominate naive global dark thresholding (`Baseline 0` & `Baseline 1`).
2. **Low Defect-to-Silicon Contrast & Polarity Outliers:** Mean contrast gap (`mean(silicon) - mean(defect)`) is ~36.9 intensity levels with high variance (`std ~ 18.7`), including bright/low-contrast defects (`26 / 1,507` across MSPS do not satisfy strict dark-defect intensity inversion).
3. **Periodic Busbars:** Horizontal darker grid busbars introduce strong vertical-axis spectral harmonics ($u$-axis energy in 2D FFT) and spatially mimic linear micro-cracks unless filtered via frequency notching and geometric aspect-ratio suppression.
4. **Minute Defect Scale:** Ground-truth defects occupy ~`0.05%` of pixels on average (`1–821 px^2` reported in MSPS), creating extreme foreground-background imbalance where raw pixel accuracy exceeds `90%` even for degenerate predictions — motivating IoU, Dice, Precision, Recall, Area Error (%), and Count Error as mandatory metrics.
