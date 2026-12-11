# SolarEye — Held-Out Test Execution, Robustness & Reproducibility Report

**Assigned team:** Mariam (M1 Lead/Integration/Metrics), Fatma (M2 Data/Restoration/Freq), Fatima (M3 EDA/Enhancement), Habiba (M4 Segmentation/Morphology/Failure)  
**Frozen Config Snapshot:** [`configs/frozen_manifest.json`](../configs/frozen_manifest.json) (created BEFORE touching `data/splits/test_manifest.csv`)  
**Raw Logs & Per-Image CSVs:** [`Final_Experiment_Log.csv`](Final_Experiment_Log.csv), [`frozen_test_summary.csv`](../experiments/results/frozen_test_summary.csv)

---

## 1. Frozen Held-Out Test Evaluation (`N = 503` Unseen EL Images)

All hyperparameters were tuned strictly on `dev_manifest.csv` (`1,004` images) and frozen prior to one-shot evaluation on `test_manifest.csv` (`503` images, `seed=42`, `dark_defects=True`):

| Pipeline | Key Classical Operators | Mean IoU (± Std) | Min / Max IoU | Mean Dice | Precision | Recall | Pixel Acc | Area Err (%) | Count Err | Test CPU Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 0** | Raw `I < 127` | `0.0011 ± 0.0022` | `0.0000 / 0.0162` | `0.0022` | `0.0011` | `0.1335` | `0.9401` | `5.9098%` | `22.13` | `2.34s` |
| **Baseline 1** | Raw Otsu + `3x3` Rect Open | `0.0017 ± 0.0028` | `0.0000 / 0.0185` | `0.0034` | `0.0017` | `0.2357` | `0.9296` | `6.9725%` | `11.07` | `15.25s` |
| **Pipeline A** | Flatten+CLAHE -> Otsu NumPy | `0.0027 ± 0.0028` | `0.0000 / 0.0295` | `0.0054` | `0.0027` | `0.6186` | `0.8932` | `10.6404%` | `179.36` | `67.34s` |
| **Pipeline B** | Median `3x3` + Busbar Notch -> Adaptive | `0.0052 ± 0.0073` | `0.0000 / 0.0625` | `0.0102` | `0.0053` | `0.2907` | `0.9754` | `2.3887%` | `100.23` | `82.72s` |
| **Pipeline C** | Median `3x3` + Notch + Flatten/CLAHE + Active ROI -> Sauvola + Busbar Supp + Open/Close + Fill + Area>=40 | **`0.2384 ± 0.2590`** | `0.0000 / 0.9315` | **`0.3216`** | **`0.3317`** | `0.5384` | **`0.9972`** | **`0.2506%`** | **`6.07`** | `286.94s` |

### Dev vs. Held-Out Test Generalization Check (similar mean IoU is not proof of no overfitting)
- **Baseline 0:** Dev `0.001159` -> Test `0.001099`
- **Baseline 1:** Dev `0.001860` -> Test `0.001699`
- **Pipeline A:** Dev `0.002871` -> Test `0.002722`
- **Pipeline B:** Dev `0.005173` -> Test `0.005185`
- **Pipeline C:** Dev **`0.237265`** (`Dice=0.3192`) -> Held-Out Test **`0.238354`** (`Dice=0.3216`)

---

## 2. Stage-Level CPU Runtime Breakdown (`< 10 Minutes` Budget Verified)

Earlier local sum of per-image compute times across **all 5 pipelines x 503 test images** = **`454.59 seconds` (`7.58 minutes < 600s` limit)**. Pipeline C alone completes all 503 test images in **`286.94s` (`0.570 s/image`)**:

| Pipeline C Stage | Mean per Image (ms) | Total across 503 Test Images (s) | Share (%) |
| :--- | :---: | :---: | :---: |
| Spatial Restoration (`median_filter_numpy 3x3`) | `42.56 ms` | `21.41 s` | `7.5%` |
| Frequency Filtering (`busbar_notch` FFT/IFFT) | `99.12 ms` | `49.86 s` | `17.4%` |
| Spatial Enhancement (`flatten_illumination + CLAHE`) | `154.37 ms` | `77.65 s` | `27.1%` |
| ROI + Sauvola + Busbar Suppression | `116.65 ms` | `58.68 s` | `20.4%` |
| Morphological Filtering & Area Pruning | `147.35 ms` | `74.12 s` | `25.8%` |
| CC Quantification & Grade A/B/C Triage | `10.40 ms` | `5.23 s` | `1.8%` |

---

## 3. Noise Robustness Study (`3 Levels x 3 Seeds = [42, 101, 202]`, `N = 30` Test Subset)

From [`m4_robustness_study.csv`](../experiments/results/m4_robustness_study.csv):

| Degradation | Level | Pipeline B Mean IoU (± Std) | Pipeline C Mean IoU (± Std) | Pipeline C Mean Dice (± Std) | Restored PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean** | `0.0` | `0.0062 ± 0.0000` | `0.2359 ± 0.0000` | `0.3064 ± 0.0000` | `inf` |
| **Gaussian** | $\sigma=10$ | `0.0064 ± 0.0003` | `0.2151 ± 0.0075` | `0.2904 ± 0.0085` | `35.33 dB` |
| **Gaussian** | $\sigma=20$ | `0.0048 ± 0.0002` | `0.0917 ± 0.0091` | `0.1518 ± 0.0133` | `29.77 dB` |
| **Gaussian** | $\sigma=30$ | `0.0025 ± 0.0001` | `0.0402 ± 0.0058` | `0.0734 ± 0.0094` | `26.37 dB` |
| **Salt & Pepper** | $d=0.01$ | `0.0062 ± 0.0000` | `0.2365 ± 0.0006` | `0.3072 ± 0.0007` | `46.65 dB` |
| **Salt & Pepper** | $d=0.03$ | `0.0062 ± 0.0001` | `0.2413 ± 0.0004` | `0.3120 ± 0.0007` | `46.16 dB` |
| **Salt & Pepper** | $d=0.05$ | `0.0062 ± 0.0000` | `0.2416 ± 0.0002` | `0.3131 ± 0.0004` | `45.33 dB` |

**Key Observation:** Median `3x3` renders Pipeline C invariant across up to `5%` Salt-and-Pepper impulse corruption (`45.33 dB` restored PSNR, zero IoU loss), whereas severe Gaussian noise ($\sigma \ge 20$) reduces Sauvola local SNR and requires stronger low-pass pre-filtering.

---

## 4. Unit Tests, Code Quality & Bonus Verification

- **Pytest Suite:** `41 passed, 0 skipped, 0 failed` across all 10 unit/contract test modules (`tests/`).
- **Automated Hygiene:** `0` Python lines exceeding `95` characters across `src/`, `app/`, `tests/`; `0` forbidden ML imports.
- **Bonus O(HW) Morphology Speedup (`ksize=13`, `590x640`):** `208.227 ms` (naive sliding window) -> `43.322 ms` (integral image), **`4.81x` speedup** with exact bit parity.
- **Bonus Lossless Compression (`100` Test Masks):** Canonical Huffman-RLE achieves **`5,244.73x`** mean compression ratio on GT masks and **`2,756.72x`** on Pipeline C predicted masks vs. raw `uint8`.

## Independent review and actual Colab evidence
- Local review: `41 passed in 1.57s`.
- Supplied Colab: `41 passed in 2.76s`; final C 133.94s wall time on all 503 test images; combined B0/B1/C 184.77s.
- Earlier local compute sums are not cloud wall times. See `../evidence/Colab_Executed_Original.ipynb`.
