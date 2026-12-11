# Work Package M03 — Member 2: Data, Restoration & Frequency Domain

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 2 Passes)**
> **Phase / Milestone:** Phase 2 — Milestone 3 (Stages Working — Week 12)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 3 complete until Gate 2 (`m2-baselines-ready`) passes.
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = official 1,000 train; `test_manifest.csv` = official 500 test, strictly untouched in M3).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 2 (`m2-baselines-ready`) passes and Member 1's `src/frequency_masks.py` is merged on `main`.
- [ ] **(Planned — Future Phase)** Branch `feature/m03-restoration-filters` from `main` using `dev_manifest.csv` (official 1,000 MSPS train split).
- [ ] **(Planned — Future Phase)** Implement pure NumPy `median_filter_numpy(...)` and `alpha_trimmed_mean_filter_numpy(...)` in `src/restoration.py` (`reflect` border).
- [ ] **(Planned — Future Phase)** Implement `mean_filter`, `min_filter`, `max_filter`, and `midpoint_filter` in `src/restoration.py`.
- [ ] **(Planned — Future Phase)** Verify `median_filter_numpy` parity against `scipy.ndimage.median_filter(..., mode="mirror")` and 3x3 impulse hand example in `tests/test_restoration.py`.
- [ ] **(Planned — Future Phase)** Branch `feature/m03-frequency-domain` and implement DFT spectrum + LP/HP filtering in `src/frequency.py` importing `src/frequency_masks.py`.
- [ ] **(Planned — Future Phase)** Verify all-ones DFT roundtrip identity and log-spectrum bounds in `tests/test_frequency.py`.
- [ ] **(Planned — Future Phase)** Run `python -m unittest tests/test_restoration.py tests/test_frequency.py -v` and verify `<= 95` chars/line.
- [ ] **(Planned — Future Phase)** Benchmark all 6 spatial filters vs Gaussian/S&P noise (`seed=42`) + `D0` cutoff ringing/spectra on `dev_manifest.csv`, logging to `experiments/experiment_log.csv`.
- [ ] **(Planned — Future Phase)** Open PRs and obtain peer approval from **Member 1** (Primary) & **Member 3** (Secondary).

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 2 |
| **Role** | Data Engineering, Spatial Restoration Filters & Frequency-Domain Filtering |
| **Primary Modules (M3)** | `src/restoration.py`, `src/frequency.py` |
| **Integration Consumers** | `src/pipeline.py` (Pipelines B & C), `src/frequency_masks.py` (from Member 1) |
| **Peer Reviewers** | Member 1 (Primary — integration & contract), Member 3 (Secondary — spatial/frequency smoothing parity) |

---

## 2. Milestone Objectives

Milestone 3 equips SolarEye to suppress sensor noise (Gaussian readout noise, Salt-and-Pepper impulse noise, periodic finger/grid interference) before defect segmentation:
1. Implement all six classical spatial restoration filters in `src/restoration.py`: **Mean**, **Median**, **Max**, **Min**, **Midpoint**, and **Alpha-Trimmed Mean**.
2. Implement 2D Frequency-Domain analysis and filtering in `src/frequency.py`: 2D DFT, centered log-magnitude spectrum, inverse DFT, and frequency filtering integrating Member 1's Ideal, Butterworth, and Gaussian LP/HP masks (`src/frequency_masks.py`).
3. Deliver **at least 2 pure NumPy implementations** (`median_filter_numpy` and `alpha_trimmed_mean_filter_numpy`, plus DFT centering/filtering) with library equivalence checks (`cv2.medianBlur` / `scipy.ndimage` under identical border handling) and 3x3/5x5 hand-worked examples.
4. Benchmark all spatial restoration filters against synthetic Gaussian and Salt-and-Pepper noise (from M2 `src/data.py`) using MSE & PSNR, and analyze frequency cutoff $D_0$ ringing/blurring and spatial-vs-frequency equivalence.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M3 (Member 2) |
| :--- | :--- | :--- |
| **Page 1** | Classical DIP Constraint | Pure spatial statistics and Fourier transforms; zero ML/DL denoisers. |
| **Page 3** | Code Quality & Border Contract | Uniform `reflect` border padding (`np.pad(..., mode="reflect")` matching `cv2.BORDER_REFLECT_101`), `<= 95` chars/line. |
| **Page 5** | Image Restoration | Mean, median, max, min, midpoint, and alpha-trimmed mean filters evaluated against Gaussian & Salt-and-Pepper noise. |
| **Page 5** | Frequency Domain Processing | 2D DFT, centered log spectrum, IDFT, Ideal/Butterworth/Gaussian LP & HP filters, ringing vs blurring analysis, before/after spectra. |
| **Page 7** | Individual NumPy Requirement | $\ge 2$ NumPy ops with library equivalence checks and hand-worked numerical examples. |
| **Page 8** | Controlled Noise Benchmarking | Evaluate restoration MSE/PSNR on dev set with fixed `seed=42`. |
| **Page 11** | Grading Rubric | Restoration & Frequency Domain (10%), Experimental Rigor (15%), Code Quality (10%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 2 Passed (`m2-baselines-ready`) | All | Milestone 2 | `src/data.py` noise generators (`add_gaussian_noise`, `add_salt_pepper_noise`) verified on dev split. |
| `src/metrics.py` (`compute_mse`, `compute_psnr`) | Member 1 | Milestone 2 | Needed to score restored vs clean dev images. |
| `src/frequency_masks.py` | Member 1 | Early Week 12 (M3) | Provides `ideal_frequency_mask`, `butterworth_frequency_mask`, `gaussian_frequency_mask`. |

---

## 5. Detailed Implementation Tasks

1. **Spatial Restoration Filters (`src/restoration.py`):**
   - Implement `mean_filter(image, ksize=3, border_mode="reflect") -> np.ndarray`.
   - Implement **NumPy op #1:** `median_filter_numpy(image, ksize=3, border_mode="reflect") -> np.ndarray` using `np.pad` + sliding window view (`np.lib.stride_tricks.sliding_window_view`) + `np.median`.
   - Implement `min_filter`, `max_filter`, and `midpoint_filter` (`0.5 * (min + max)`).
   - Implement **NumPy op #2:** `alpha_trimmed_mean_filter_numpy(image, ksize=3, d=2, border_mode="reflect") -> np.ndarray`, validating even $0 \le d < ksize^2$.
2. **Frequency-Domain Pipeline (`src/frequency.py`):**
   - Implement `compute_dft_spectrum(image) -> tuple[np.ndarray, np.ndarray]` returning complex shifted DFT `F_shift` (`np.complex128`) and centered log-magnitude display spectrum `uint8 [0, 255]` via $\log(1 + |F_{\text{shift}}|)$ normalized to $[0, 255]$.
   - Implement `apply_frequency_filter(image, mask_type="butterworth", filter_type="lowpass", cutoff=30.0, order=2, pad_to_even_or_double=False) -> tuple[np.ndarray, dict]` calling Member 1's masks, multiplying in frequency domain, inverse-shifting (`ifftshift`), taking `np.real(np.fft.ifft2(...))`, and clipping to `uint8 [0, 255]`.
3. **Equivalence & Hand-Example Verification:**
   - Verify `median_filter_numpy` matches `scipy.ndimage.median_filter(..., mode="mirror")` / `cv2.medianBlur` on interior pixels (and explain OpenCV border difference if `medianBlur` uses `BORDER_REPLICATE`!).
   - Verify `alpha_trimmed_mean_filter_numpy` matches an explicit loop reference (and equals `mean_filter` when `d=0`, `median_filter_numpy` when `d = k^2 - 1`).
4. **Restoration & Frequency Experiments (Dev Set Only):**
   - Compare all 6 spatial filters under Gaussian noise ($\sigma = 15$) and Salt-and-Pepper noise ($p = 0.05$) with `seed=42` using MSE & PSNR.
   - Compare Ideal vs Butterworth vs Gaussian LP filters at $D_0 \in \{20, 40, 80\}$: inspect ringing (Gibbs phenomenon on sharp busbar edges) vs blurring of hairline micro-cracks, and compare Gaussian spatial filter vs Gaussian LP frequency filter equivalence.
   - Generate before/after log-magnitude spectra and explicitly explain which EL structures (periodic silicon grid / finger lines vs high-frequency sensor noise) correspond to suppressed spectral regions.

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Implement** | `src/restoration.py` | Mean, Median (NumPy), Max, Min, Midpoint, Alpha-Trimmed Mean (NumPy). |
| **Implement** | `src/frequency.py` | Centered DFT, log-magnitude spectrum, frequency filtering with Member 1 masks, IDFT. |
| **Create** | `tests/test_restoration.py` | Unit tests, 3x3/5x5 hand examples, `d=0` / `d=k^2-1` identities, library equivalence. |
| **Create** | `tests/test_frequency.py` | Unit tests for Parseval/roundtrip identity (all-ones mask -> exact image), spectra, HP/LP. |
| **Update (Append)** | `experiments/experiment_log.csv` | Log dev-set noise restoration and frequency filtering benchmark runs. |

---

## 7. Proposed Function Signatures

```python
# src/restoration.py
def median_filter_numpy(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray: ...

def alpha_trimmed_mean_filter_numpy(
    image: np.ndarray,
    ksize: int = 3,
    d: int = 2,
    border_mode: str = "reflect",
) -> np.ndarray: ...

def mean_filter(image: np.ndarray, ksize: int = 3, border_mode: str = "reflect") -> np.ndarray: ...
def min_filter(image: np.ndarray, ksize: int = 3, border_mode: str = "reflect") -> np.ndarray: ...
def max_filter(image: np.ndarray, ksize: int = 3, border_mode: str = "reflect") -> np.ndarray: ...
def midpoint_filter(image: np.ndarray, ksize: int = 3, border_mode: str = "reflect") -> np.ndarray: ...

# src/frequency.py
def compute_dft_spectrum(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

def apply_frequency_filter(
    image: np.ndarray,
    mask_type: str = "butterworth",
    filter_type: str = "lowpass",
    cutoff: float = 30.0,
    order: int = 2,
) -> dict: ...
```

---

## 8. Input / Output Contracts

| Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| All `src/restoration.py` filters | `image`: `(H, W)`, `uint8` `[0, 255]`; odd `ksize >= 3`; `border_mode="reflect"`; `d` even and `0 <= d < ksize**2` | `np.ndarray`, shape `(H, W)`, `dtype=np.uint8`, range `[0, 255]`. |
| `compute_dft_spectrum` | `image`: `(H, W)`, `uint8` `[0, 255]` | `(F_shift, log_spec_u8)`: `F_shift` is `(H, W)` `complex128`; `log_spec_u8` is `(H, W)` `uint8` `[0, 255]`. |
| `apply_frequency_filter` | `image`: `(H, W)`, `uint8` `[0, 255]`; `mask_type in {"ideal","butterworth","gaussian"}`; `cutoff > 0` | `dict`: `{"filtered": uint8 (H,W), "mask": float64 (H,W), "spectrum_before": uint8, "spectrum_after": uint8}`. |

---

## 9. Mathematical Background

1. **Order-Statistic & Alpha-Trimmed Mean Filters:**
   Let $S_{xy}$ be the $k \times k$ neighborhood around $(x, y)$ flattened and sorted in ascending order: $g_{(1)} \le g_{(2)} \le \dots \le g_{(k^2)}$.
   - **Median:** $\hat{f}(x, y) = g_{((k^2+1)/2)}$ (for odd $k$).
   - **Min / Max / Midpoint:** $\min S_{xy}$, $\max S_{xy}$, and $\frac{1}{2}(\min S_{xy} + \max S_{xy})$.
   - **Alpha-Trimmed Mean (trim $d$ pixels total, $d/2$ lowest and $d/2$ highest):**
     $$\hat{f}(x, y) = \frac{1}{k^2 - d} \sum_{i = 1 + d/2}^{k^2 - d/2} g_{(i)}$$
     Special cases: $d = 0 \implies$ Arithmetic Mean; $d = k^2 - 1 \implies$ Median.
2. **2D DFT, Centered Log Spectrum, and Frequency Filtering:**
   $$F(u, v) = \sum_{x=0}^{H-1}\sum_{y=0}^{W-1} f(x, y)\, e^{-j 2\pi \left(\frac{ux}{H} + \frac{vy}{W}\right)}, \qquad S_{\log}(u, v) = c \cdot \log\!\left(1 + |F_{\text{shift}}(u, v)|\right)$$
   Filtered output: $g(x, y) = \text{clip}\!\left(\text{round}\!\left(\text{Re}\left\{\mathcal{F}^{-1}\left[\text{ifftshift}\left(H(u,v) \cdot F_{\text{shift}}(u,v)\right)\right]\right\}\right), 0, 255\right)$.

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for alpha_trimmed_mean_filter_numpy
def alpha_trimmed_mean_filter_numpy(image, ksize=3, d=2, border_mode="reflect"):
    validate image.ndim == 2 and image.dtype == np.uint8
    validate ksize >= 3 and ksize % 2 == 1
    validate d % 2 == 0 and 0 <= d < ksize * ksize
    pad = ksize // 2
    padded = np.pad(image, pad_width=pad, mode=border_mode)
    # shape -> (H, W, ksize, ksize)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
    flat = windows.reshape(image.shape[0], image.shape[1], ksize * ksize)
    sorted_vals = np.sort(flat, axis=-1)
    trim = d // 2
    if trim > 0:
        kept = sorted_vals[:, :, trim : ksize * ksize - trim]
    else:
        kept = sorted_vals
    out = np.rint(np.mean(kept, axis=-1))
    return np.clip(out, 0, 255).astype(np.uint8)
```

---

## 11. NumPy Implementation Requirements

Member 2's mandatory M3 **2+ pure NumPy operations**:
1. `median_filter_numpy`: pure `np.pad` + `sliding_window_view` + `np.median` (no `cv2.medianBlur` or `scipy.ndimage.median_filter` inside the function).
2. `alpha_trimmed_mean_filter_numpy`: pure `np.pad` + `sliding_window_view` + `np.sort` + slicing + `np.mean`.
3. *(Additional)* Centered 2D DFT log-spectrum & frequency filtering in `src/frequency.py` using `np.fft.fft2`, `np.fft.fftshift`, `np.fft.ifftshift`, `np.fft.ifft2`.

---

## 12. Library Equivalence Checks

- **`median_filter_numpy` vs `scipy.ndimage.median_filter` (with identical border mode `mode="mirror"`):**
  - `np.pad(..., mode="reflect")` matches `scipy.ndimage.median_filter(..., mode="mirror")` and `cv2.BORDER_REFLECT_101`.
  - Assert `np.array_equal(median_filter_numpy(img, 3, "reflect"), scipy_median_mirror(img, 3))` -> `True` (max abs diff `0`).
  - Also test interior `[1:-1, 1:-1]` against `cv2.medianBlur(img, 3)`: `np.array_equal` must be `True` (noting in docstring that `cv2.medianBlur` hardcodes `BORDER_REPLICATE` at edges).
- **`alpha_trimmed_mean_filter_numpy`:**
  - With `d=0`, max abs diff vs `cv2.blur` (with `BORDER_REFLECT_101`) is `<= 1` (due to rounding convention).
  - With `d = ksize**2 - 1`, `np.array_equal(alpha_trimmed, median_filter_numpy)` is `True`.
- **`apply_frequency_filter` roundtrip identity:**
  - With mask `np.ones(img.shape)`, max abs diff vs original `img` is `0` (`np.array_equal` is `True`).

---

## 13. Hand-Calculation Examples

### Example A: 3x3 Patch Median & Alpha-Trimmed Mean ($k=3, P=1, S=1$)
- Output dimension check on a $5 \times 5$ image with $F=3, P=1, S=1$:
  $$\text{Output size} = \frac{N - F + 2P}{S} + 1 = \frac{5 - 3 + 2(1)}{1} + 1 = 5.$$
- Consider a $3 \times 3$ window corrupted by a single salt impulse (`250`) at the center, where the true clean patch has center `13`:
  $$W_{\text{noisy}} = \begin{bmatrix} 10 & 12 & 14 \\ 11 & 250 & 13 \\ 12 & 15 & 16 \end{bmatrix}, \qquad W_{\text{clean}} = \begin{bmatrix} 10 & 12 & 14 \\ 11 & 13 & 13 \\ 12 & 15 & 16 \end{bmatrix}.$$
- Sorted values: `[10, 11, 12, 12, 13, 14, 15, 16, 250]`:
  - **Mean:** $\frac{353}{9} = 39.22 \rightarrow 39$ (corrupted by impulse; error $= 26$).
  - **Median:** 5th element $= 13$ (exact recovery!).
  - **Alpha-Trimmed Mean ($d=2$, drop `10` and `250`):** remaining `[11, 12, 12, 13, 14, 15, 16]`, mean $= \frac{93}{7} = 13.29 \rightarrow 13$ (exact recovery!).
  - **Min / Max / Midpoint:** $\min=10$, $\max=250$, $\text{midpoint}=(10+250)/2 = 130$ (fails on impulse).

### Example B: MSE, PSNR, and Downstream IoU Impact
- Noisy patch vs clean patch:
  $$\text{MSE}_{\text{noisy}} = \frac{(250 - 13)^2}{9} = \frac{56169}{9} = 6241.0, \qquad \text{PSNR}_{\text{noisy}} = 10\log_{10}\!\left(\frac{255^2}{6241.0}\right) = 10.1783\text{ dB}.$$
- Mean-restored center (`39` vs `13`, assuming remaining 8 pixels unchanged for center comparison):
  $$\text{MSE}_{\text{mean}} = \frac{(39 - 13)^2}{9} = \frac{676}{9} = 75.1111, \qquad \text{PSNR}_{\text{mean}} = 10\log_{10}\!\left(\frac{65025}{75.1111}\right) = 29.3738\text{ dB}.$$
- Median-restored center (`13` vs `13`): $\text{MSE} = 0.0$ ($\text{PSNR} = \infty$).
- Downstream segmentation check: If a dark-defect mask $B$ has $4$ true defect pixels and salt-and-pepper restoration prevents $2$ false-positive specks in prediction $A$ ($|A|=4$ instead of $6$, $|A \cap B|=4$), then $\text{IoU} = \frac{|A \cap B|}{|A \cup B|}$ improves from $\frac{4}{6} = 0.6667$ to $\frac{4}{4} = 1.0000$.

---

## 14. Required Experiments

1. **Spatial Restoration Filter Comparison (E-M3-2A):** Evaluate Mean, Median, Min, Max, Midpoint, and Alpha-Trimmed Mean ($3\times 3$ and $5\times 5$) on dev images corrupted with (a) Gaussian noise ($\sigma=15, \text{seed}=42$) and (b) Salt-and-Pepper noise ($p=0.05, \text{seed}=42$). Report MSE, PSNR, and runtime.
2. **Frequency Cutoff $D_0$ & Ringing/Blurring Study (E-M3-2B):** Test Ideal, Butterworth ($n=2$), and Gaussian LP/HP masks at $D_0 \in \{20, 40, 80\}$ on dev EL images; compare Gaussian spatial smoothing vs Gaussian frequency LP filter.
3. **Spectral Structure Interpretation (E-M3-2C):** Visualize before/after log-magnitude spectra and correlate radial/directional spectral components with periodic PV fingers, busbars, and sensor noise.

---

## 15. Required Tables & Visualizations

1. **Table M3-2.1:** Spatial Restoration Benchmark on Dev Set (6 filters $\times$ 2 noise models $\to$ MSE, PSNR, ms/image).
2. **Table M3-2.2:** Frequency Filter Comparison (Ideal vs Butterworth vs Gaussian across $D_0 \in \{20, 40, 80\}$ $\to$ PSNR, qualitative ringing/crack-preservation notes).
3. **Figure M3-2.1:** Noisy vs Restored Visual Grid (Clean, Gaussian-noisy, S&P-noisy, Mean, Median, Alpha-Trimmed Mean).
4. **Figure M3-2.2:** Before/After Centered Log-Magnitude Fourier Spectra + Ringing Demonstration (Ideal LP ringing vs Butterworth/Gaussian smooth roll-off).

---

## 16. Unit Tests & Acceptance Criteria

- `tests/test_restoration.py`:
  - Matches 3x3 hand example (`median=13`, `alpha_trimmed(d=2)=13`, `midpoint=130`).
  - Verifies `median_filter_numpy` == `scipy.ndimage.median_filter(..., mode="mirror")` (`np.array_equal`).
  - Verifies `alpha_trimmed_mean_filter_numpy(..., d=0)` approximates `mean_filter` and `d=8` (`k=3`) equals `median_filter_numpy`.
- `tests/test_frequency.py`:
  - Verifies roundtrip DFT -> all-ones mask -> IDFT recovers exact `uint8` image (`np.array_equal`).
  - Verifies `log_spec_u8` has dtype `uint8`, shape `(H, W)`, range `[0, 255]`, and peak at `(H//2, W//2)` for non-zero images.

---

## 17. Expected GitHub Branch Names

- `feature/m03-restoration-filters`
- `feature/m03-frequency-domain`

---

## 18. Suggested Meaningful Commit Messages

- `feat(restoration): implement NumPy median and alpha-trimmed mean filters`
- `feat(restoration): add mean, min, max, midpoint filters with reflect padding`
- `feat(frequency): implement 2D DFT spectrum and mask-based filtering`
- `test(restoration): add equivalence and 3x3 impulse-noise hand tests`
- `exp(m03): log dev-set restoration and frequency cutoff benchmarks`

---

## 19. Pull Request Checklist

- [ ] Zero ML/DL dependencies; only `numpy` (and optional `scipy`/`cv2` solely in tests for equivalence).
- [ ] `src/frequency.py` imports masks cleanly from `src/frequency_masks.py` (no duplicate mask math).
- [ ] Border handling strictly uses `reflect` (`np.pad(..., mode="reflect")`).
- [ ] Line length `<= 95` characters; docstrings present on every function.
- [ ] All tests pass and dev-set benchmark rows logged to `experiments/experiment_log.csv`.
- [ ] Reviewed and approved by Member 1 and Member 3.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 1 (verifies `frequency_masks.py` integration, pipeline contract `uint8 [0,255]`, and experiment logging).
- **Secondary Reviewer:** Member 3 (verifies `reflect` border consistency with `convolve2d_numpy` and spatial vs frequency smoothing comparison).

---

## 21. Report-Section Responsibilities

In Milestone 3, Member 2 drafts technical content and figures for:
- **Section III-B (Noise Modeling & Spatial Restoration):** Equations and comparative PSNR/MSE analysis for Mean, Median, Order-Statistic, and Alpha-Trimmed Mean filters.
- **Section III-C (Frequency-Domain Analysis & Filtering):** Centered DFT formulation, Ideal/Butterworth/Gaussian transfer functions, and spectral interpretation of PV fingers/noise.

---

## 22. Common Implementation Mistakes

1. **Applying `uint8` arithmetic inside sliding windows:** `(min + max)` in `uint8` overflows modulo 256 (`(250 + 10) = 4`)! Always cast to `np.float64` or `np.int32` before summing or averaging.
2. **Forgetting `np.fft.ifftshift` before `ifft2`:** Multiplying a centered `fftshift` spectrum by a centered mask and calling `ifft2` directly without `ifftshift` flips signs in a checkerboard pattern across the spatial image.
3. **Confusing `alpha` vs `d` in Alpha-Trimmed Mean:** Some textbooks use $d$ (total pixels trimmed, e.g., $d=2 \implies 1$ from each tail) while others use $\alpha$ (fraction per tail). Document the exact parameter `d` (even integer) cleanly in the docstring.
4. **Testing on `cv2.medianBlur` edges:** `cv2.medianBlur` uses `BORDER_REPLICATE`, whereas `np.pad(..., mode="reflect")` matches `BORDER_REFLECT_101` / `scipy.ndimage(..., mode="mirror")`. Compare interior pixels or `scipy(..., mode="mirror")`!

---

## 23. Likely Individual Defense Questions

1. *Own work:* Why does a $3 \times 3$ median filter preserve a thin PV crack better than a $3 \times 3$ mean filter under salt-and-pepper noise, and when can median filtering hurt a 1-pixel-wide hairline crack?
2. *Own work:* What happens to the spatial image if you forget `ifftshift` before `ifft2`, and why does `Ideal` low-pass cause ringing (Gibbs phenomenon) near sharp PV cell edges?
3. *Own work:* Show mathematically how Alpha-Trimmed Mean unifies the Arithmetic Mean ($d=0$) and the Median ($d=k^2-1$).
4. *Full pipeline:* In Pipeline C, why do we run spatial/frequency restoration *before* adaptive or gradient segmentation?

---

## 24. Definition of Done

- [ ] Gate 2 was verified passed prior to M3 work.
- [ ] `src/restoration.py` implements all 6 restoration filters with 2+ NumPy ops passing equivalence tests.
- [ ] `src/frequency.py` implements DFT spectrum + Ideal/Butterworth/Gaussian LP/HP filtering using Member 1's `src/frequency_masks.py`.
- [ ] All restoration & frequency unit tests pass; 3x3/5x5 hand examples verified.
- [ ] Dev-set restoration MSE/PSNR and $D_0$ spectral experiments completed and logged (test set untouched).
- [ ] PRs reviewed by Member 1 & Member 3 and merged to `main`.
