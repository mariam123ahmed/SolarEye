# SolarEye: Explainable Photovoltaic Defect Detection and Quantification Using Classical Digital Image Processing

**Mariam (Member 1 — Tech Lead, Metrics, Frequency Masks & Integration) · Fatma (Member 2 — Data, Restoration & Frequency) · Fatima (Member 3 — EDA & Spatial Enhancement) · Habiba (Member 4 — Segmentation, Morphology & Failure Analysis)**  
*Department of Computer Science & Engineering, Alamein International University — CSE281 Digital Image Processing*  
*Repository:* `https://github.com/mariam123ahmed/SolarEye`

> **Academic Scope Disclaimer:** Outputs reflect experimental visual defect segmentation on Electroluminescence (EL) PV cell images strictly via classical Digital Image Processing (`0` machine learning or neural networks). SolarEye does not measure electrical I–V power output or certify PV field safety, and smartphone RGB photos cannot image subsurface EL defects.

---

## Abstract
Automated electroluminescence (EL) inspection of monocrystalline photovoltaic (PV) cells typically relies on opaque deep neural networks. We present **SolarEye**, a 100% classical, transparent Digital Image Processing (DIP) system evaluated strictly on the public MSPS dataset (`1,507` paired `590 x 640` images). Naive fixed thresholding (`raw < 127`, Baseline 0) and global Otsu + opening (Baseline 1) achieve only `0.0011` and `0.0017` mean IoU on the `503` held-out test images because two-cell dark perimeter borders, inter-cell gaps, and periodic horizontal busbars overwhelm minute `0.05%` cracks. By integrating vectorized order-statistic median restoration (`45.52 dB` PSNR under 5% impulse noise), vertical-axis Fourier busbar notching, quotient illumination flattening + CLAHE, eroded active-cell ROI isolation, integral-image Sauvola thresholding, geometric busbar suppression, and $O(HW)$ morphological pruning (`4.81x` speedup), **Pipeline C** achieves **`0.2384` mean IoU** (max `0.9315`, Dice `0.3216`, pixel accuracy `0.9972`) across all `503` held-out test images while executing all five pipelines sequentially in `454.59s` (`7.58 min < 10 min`) on CPU.

---

## I. Introduction & Problem Formulation
Electroluminescence (EL) imaging exposes micro-cracks, broken grid fingers, and dark inactive regions invisible to optical RGB photography. In CSE281, SolarEye investigates how far fully explainable, zero-ML classical DIP operators can detect, segment, quantify, and grade PV defects under strict computational and reproducibility constraints:
- **Zero-ML Policy:** Strictly NumPy, SciPy, OpenCV, and scikit-image deterministic image processing operators.
- **Mask & Polarity Contract:** `98.27%` (`1,481 / 1,507`) of MSPS cells show darker defects than surrounding silicon (`mean(bg) > mean(fg)`). All outputs adhere to `np.uint8 {0, 1}` masks with `dark_defects=True`, `BGR -> RGB` display normalization, and `INTER_NEAREST` mask resizing.
- **4-Member Team Consolidation:** Preserves 100% of a 5–6 person specification across Mariam, Fatma, Fatima, and Habiba (*pending instructor administrative sign-off*).

---

## II. Dataset Validation & Split Hygiene (Fatma)
The MSPS archive (`MSPS.zip`, `360,415,905` bytes, MD5 `25d8fdaa8c9f2f7cf114d9c1f44c0bce`, CC BY 4.0) was downloaded from Zenodo (`10.5281/zenodo.21549573`) and audited via `data/validate_dataset.py`:
- Although the MSPS manuscript rounds counts to `1,500`, local audit verifies **`1,507` matched pairs** (`1,004` official `train`, `503` official `test`).
- Zero unmatched files, zero dimension mismatches (all `(590, 640, 3)` images & `(590, 640)` masks), identical `R == G == B` grayscale channels, strictly `{0, 1}` `labels01/` encoding, zero corrupt/empty files, and zero SHA-256 duplicates.
- Following CSE281 split hygiene, official `train` forms `dev_manifest.csv` (`1,004` images for EDA, sweeps, and 7 ablations) and official `test` forms `test_manifest.csv` (`503` images evaluated once after freezing `configs/frozen_manifest.json`).

---

## III. Exploratory Image Analysis & Design Decisions (Fatima)
Across `N = 1,004` Dev images (`01_image_analysis.ipynb`), MSPS exposes four coupled physical challenges:
1. **Two-Cell Borders & Central Gap:** Pitch-black borders and central vertical gap (~6–7% of pixels) create a large secondary dark mode near intensity `0`, causing global thresholds to miss subtle internal cracks.
2. **Low Contrast & Vignetting:** Mean silicon-to-defect contrast gap is ~36.9 levels (`17` Dev cases `<= 0`).
3. **Fourier Busbar Harmonics:** Centered 2D log-magnitude DFT spectra exhibit bright spikes along the vertical frequency axis ($v = W/2$) corresponding to 7 horizontal busbars per cell.
4. **Resolution & Quantization (`N = 50` Dev):** Downsampling (`1.0x -> 0.5x -> 0.25x -> 0.125x`) drops PSNR (`inf -> 44.89 -> 36.91 -> 30.08 dB`) and erases thin `1–2 px` cracks; quantization (`256 -> 4` levels, `inf -> 22.70 dB`) destroys fine gradient contrast (*fidelity vs. detectability*), motivating full `(590, 640)` 8-bit processing.

---

## IV. Pure Baselines & Evaluation Metrics (Habiba & Mariam)
- **Baseline 0 (`raw < 127`):** `0.001159` Dev IoU (`10.27s`), `0.001099` Test IoU (`2.34s`).
- **Baseline 1 (`otsu_numpy + 3x3 rect opening`):** `0.001860` Dev IoU (`53.29s`), `0.001699` Test IoU (`15.25s`).
Because defects average ~`0.05%` of pixels, raw Pixel Accuracy exceeds `92%` even for degenerate baselines; therefore MSE, PSNR, IoU, Dice, Precision, Recall, Area Error (%), and Count Error (`src/metrics.py`) serve as mandatory evaluation signals.

---

## V. Noise Modeling, Spatial Restoration & Frequency Filtering (Fatma & Mariam)
- **Restoration Study (`N = 20` Dev):** Under Salt-and-Pepper noise (`d=0.05`), vectorized pure-NumPy `median_filter_numpy 3x3` (`np.partition`) achieves **`45.52 dB`** PSNR vs `34.34 dB` (Alpha-Trimmed `d=2`), `26.86 dB` (Mean `3x3`), `26.40 dB` (Gaussian `3x3`), and `9.33 dB` (Min `3x3`). Under Gaussian noise ($\sigma=25$), Median `5x5` reaches `31.50 dB`.
- **Frequency Study (`N = 20` Dev, $\sigma=20$ noise):** $D_0=60$ Butterworth LPF (`n=2`) reaches **`35.11 dB`** vs Gaussian LPF (`34.81 dB`) and Ideal LPF (`34.15 dB`, penalized by sinc Gibbs ringing). Vertical-axis notch masking (`dc_radius=8.0, half_width=2.5`) selectively attenuates periodic horizontal busbars. Pure-NumPy matrix `dft2_numpy` / `idft2_numpy` matches `np.fft.fft2` within `8.29e-14`.

---

## VI. Spatial Enhancement & Border Parity (Fatima)
Pure-NumPy `convolve2d_numpy` enforces $(N - F + 2P)/S + 1$ shape invariants, $180^\circ$ kernel flips, and `reflect` padding (`0.0` difference vs `cv2.BORDER_REFLECT_101`). In our `N=40` enhancement study, global `histogram_equalization_numpy` amplified healthy silicon grain (`ROI std: 14.80 -> 66.06`), crashing Otsu IoU to `0.0010`. Quotient illumination flattening (`I / GaussianBlur(I, 35) * 180`) paired with tile-limited CLAHE (`clip=2.0`) stabilized vignetting so downstream Sauvola segmentation succeeded (`Ablation A1_no_enhancement = 0.0000 IoU`).

---

## VII. Classical Segmentation, Morphology & Defect Triage (Habiba)
Pipeline C integrates:
1. **Active-Cell ROI (`extract_active_cell_roi`):** Keeps top-2 bright silicon regions eroded by `border_margin=13 px` to remove dark borders and inter-cell gap.
2. **Integral-Image Sauvola (`sauvola_threshold_numpy`):** Local `T(r,c) = mu * (1 + 0.2 * (sigma / 128 - 1))` over `25x25` windows.
3. **Geometric Busbar Suppression:** Eliminates horizontal components (`aspect >= 8.0, height <= 6, width >= 40`).
4. **Morphology & Quantification (`O(HW)` integral-image optimization):** `3x3` rect `open_close` (`0.0328` vs `0.0319` `close_open`), hole fill, and small-component pruning (`min_area_px=40`), achieving a **`4.81x` speedup** at `ksize=13` (`208.2 ms -> 43.3 ms`) with exact OpenCV bit parity. Connected components yield area %, count, centroids, and experimental triage (`Grade A <= 0.01%`, `Grade B <= 0.10%`, `Grade C > 0.10% or >= 3 defects`).

---

## VIII. Held-Out Test Evaluation, Robustness & Failure Analysis
Frozen once after Dev calibration (`configs/frozen_manifest.json`), evaluation across all `503` unseen Test images yields:
- **Baseline 0:** IoU `0.0011`, Dice `0.0022`, Time `2.34s`
- **Baseline 1:** IoU `0.0017`, Dice `0.0034`, Time `15.25s`
- **Pipeline A:** IoU `0.0027`, Dice `0.0054`, Time `67.34s`
- **Pipeline B:** IoU `0.0052`, Dice `0.0102`, Time `82.72s`
- **Pipeline C:** **IoU `0.2384` (± `0.2590`, Max `0.9315`), Dice `0.3216`, Precision `0.3317`, Recall `0.5384`, Pixel Acc `0.9972`, Area Error `0.2506%`, Time `286.94s`**
Total sequential CPU runtime across all 5 pipelines x `503` test images = **`454.59s` (`7.58 min < 10 min`)**. Under `3 levels x 3 seeds` noise, Pipeline C remains comparatively stable up to `5%` S&P (`0.2416 ± 0.0002` IoU) and degrades smoothly under severe Gaussian noise (`0.0402` at $\sigma=30$). Top-20 worst Test failure taxonomy (`Failure_Analysis_Report.md`): `8` busbar/border/noise FPs (`40%`), `6` fragmented cracks (`30%`), `4` subtle missed FNs (`20%`), `2` bright/low-contrast (`10%`, `contrast_gap = -8.4`).

---

## IX. Interactive Prototype, Bonus Features & Team Contributions
- **Streamlit Prototype:** 6 interactive tabs (`Image Inspection`, `Pipeline Explorer`, `Robustness Laboratory`, `Algorithm Comparison`, `Experiment Dashboard`, `Inspection Report`) + CLI unseen-image inference (`python -m src.run_pipeline --config configs/pipeline_c.yaml --input <img>`).
- **Bonus Compression (`src/compression.py`):** Exact lossless Huffman-RLE achieves **`5,244.73x`** on GT masks and **`2,756.72x`** on Pipeline C predictions (`100` Test masks).
- **CI & Quality:** `41/41` pytest pass (`0` skipped), `0` lines `> 95` chars, `0` ML imports.

---

## X. Conclusion & Future Classical Improvements
Classical DIP achieves a **140x IoU gain** over Otsu+Opening (`0.0017 -> 0.2384`) and **217x** over fixed thresholding (`0.0011 -> 0.2384`) on real MSPS EL cells while preserving pixel-level explainability. Future classical improvements include multi-orientation Gabor crack-linking filters and adaptive Hough line masking prior to `min_area_px` pruning (`diagnostic_fix_top20.csv`).

---

## Verification and AI assistance
The supplied executed Colab notebook reproduced B0, B1 and C on all 503 test images; C wall time was 133.94 s and the combined wall time was 184.77 s. A/B metrics and the five-method compute-time sum are from the prior local benchmark. AI assisted with implementation, experiments, tests and documentation; student authorship and instructor approval remain to be established. The mean IoU of 0.2384 is modest; do not infer industrial readiness.

## References
1. S. Zhao, Y. Hao, C. Wang, and Q. Li, *MSPS: Monocrystalline Silicon Photovoltaic Cell Defect Segmentation Dataset*, Zenodo `10.5281/zenodo.21549573`, CC BY 4.0.
2. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
3. J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognition*, vol. 33, no. 2, pp. 225–236, 2000.
4. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, 1979.
