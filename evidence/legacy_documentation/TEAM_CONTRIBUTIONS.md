# SolarEye Team Contributions & 4-Member Role Consolidation

**Update:** [Release handoff](RELEASE_HANDOFF_2026-12-04.md) documents actual GitHub status. Assigned ownership and archived experiment metadata are not proof of authorship.

**Team Size:** 4 Members (*Consolidation from 5–6 person specification pending formal instructor approval*)  
**Accountability Split:** 90% Shared Team Score + 10% Individual Defense + up to 5% Bonus  
**Status:** **Milestones 1–4 Implemented & Verified Locally** *(GitHub live team PRs/tags & live Google Colab browser run remain team external steps)*

---

## 1. Consolidated Accountability Table (`Mariam, Fatma, Fatima, Habiba`)

| Member | Official Role | Owned Files & Modules | Verified NumPy Core Ops ($\ge 2$ Required) | Key Executed Results & Duties |
| :--- | :--- | :--- | :--- | :--- |
| **Mariam** *(Member 1)* | **Tech Lead, Metrics, Freq Masks, Integration & UI** | `src/config.py`, `src/metrics.py`, `src/frequency_masks.py`, `src/pipeline.py`, `src/evaluate.py`, `src/run_pipeline.py`, `configs/`, `app/streamlit_app.py`, `.github/`, `notebooks/00_SolarEye_Final_Colab.ipynb` | 1. `compute_mse`, `compute_psnr`, `compute_iou`, `compute_dice`, precision/recall (`0.0` diff vs `skimage`)<br>2. `ideal_frequency_mask`, `butterworth_frequency_mask`, `gaussian_frequency_mask`, `vertical_axis_notch_mask` | Held-Out Test (`N=503`): Pipeline C **`IoU=0.2384`** (`max=0.9315`), `Dice=0.3216`, total 5-pipeline Test time `454.59s (< 10 min)`; reviews Fatma, Fatima, Habiba (reviewed by Fatma/Habiba) |
| **Fatma** *(Member 2)* | **Data, Validation, Noise, Restoration & Frequency** | `data/*.py`, `data/splits/`, `src/data.py`, `src/restoration.py`, `src/frequency.py`, `src/compression.py` | 1. Deterministic noise generators (`seed=42`)<br>2. `median_filter_numpy` (`np.partition`) & `alpha_trimmed_mean_filter_numpy`<br>3. `dft2_numpy` / `idft2_numpy` (`8.29e-14` vs `fft2`) & Huffman-RLE | Validated `1,507` MSPS pairs (`0` leakage); S&P restoration `45.52 dB` (`Median 3x3`); Butterworth $D_0=60$ `35.11 dB`; `3x3` robustness; Huffman `5,244.73x` (GT) |
| **Fatima** *(Member 3)* | **Exploratory Analysis, Spatial Enhancement & Figures** | `notebooks/01_image_analysis.ipynb`, `notebooks/02_results.ipynb`, `src/enhancement.py`, `experiments/figures/` | 1. `convolve2d_numpy` (`0.0` diff vs `cv2.BORDER_REFLECT_101`)<br>2. `histogram_equalization_numpy` (`1`-LSB IEEE rounding diff vs `cv2.equalizeHist`) | Dev EDA (`N=1,004`), FFT spectra, resolution & quantization studies; Enhancement study (`N=40`, showing Global HE drops IoU to `0.0010` vs `flatten_clahe`); IEEE figures |
| **Habiba** *(Member 4)* | **Baselines, Segmentation, Morphology & Failure Analysis** | `src/segmentation.py`, `src/morphology.py`, `tests/test_baselines.py`, `tests/test_segmentation.py`, `tests/test_morphology.py` | 1. `otsu_threshold_numpy` & `sobel_gradients_numpy` (`0.0` vs `cv2`)<br>2. `sauvola_threshold_numpy` & $O(HW)$ `binary_erosion_numpy` / `binary_dilation_numpy` | Pure Baseline 0 (`0.0011` Test IoU) & Baseline 1 (`0.0017`); 3x3 morphology sweeps; **`4.81x` O(HW) erosion speedup**; Top-20 Test Failure Taxonomy + Diagnostic Fix |


**Review update:** The current status is in `REVIEW_STATUS.md`. Prior completion labels are historical; do not treat them as student authorship or current final compliance.
