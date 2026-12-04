# Work Package M03 — Member 3: Image Analysis & Spatial Enhancement

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 2 Passes)**
> **Phase / Milestone:** Phase 2 — Milestone 3 (Stages Working — Week 12)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 3 complete until Gate 2 (`m2-baselines-ready`) passes.
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = official 1,000 train; `test_manifest.csv` = official 500 test, strictly untouched in M3).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 2 (`m2-baselines-ready`) passes and M2 `01_image_analysis.ipynb` design decisions are finalized on `dev_manifest.csv` (1,000 MSPS train).
- [ ] **(Planned — Future Phase)** Branch `feature/m03-spatial-enhancement` from `main`.
- [ ] **(Planned — Future Phase)** Implement pure NumPy `convolve2d_numpy(...)` (with $180^\circ$ kernel flip, `(N-F+2P)/S+1` check, `reflect` padding) in `src/enhancement.py`.
- [ ] **(Planned — Future Phase)** Implement pure NumPy `histogram_equalization_numpy(...)` in `src/enhancement.py`.
- [ ] **(Planned — Future Phase)** Implement `image_negative`, `log_transform`, `gamma_transform`, `contrast_stretching`, smoothing (`mean`, `gaussian`, `median`), sharpening (`laplacian`, `gradient`), and optional `histogram_matching`.
- [ ] **(Planned — Future Phase)** Verify `convolve2d_numpy` vs `scipy.ndimage.convolve(..., mode="mirror")` / `cv2.filter2D` and `histogram_equalization_numpy` vs `cv2.equalizeHist` + 4x4 hand example in `tests/test_enhancement.py`.
- [ ] **(Planned — Future Phase)** Run `python -m unittest tests/test_enhancement.py -v` and verify `<= 95` chars/line.
- [ ] **(Planned — Future Phase)** Generate before/after histograms and dev-set enhancement comparisons via `experiments/enhancement/histograms_comparison.py`, logging to `experiments/experiment_log.csv`.
- [ ] **(Planned — Future Phase)** Open PR and obtain peer approval from **Member 1** (Primary) & **Member 4** (Secondary).

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 3 |
| **Role** | Exploratory Image Analysis & Spatial Enhancement |
| **Primary Module (M3)** | `src/enhancement.py` |
| **Supporting Artifacts** | `tests/test_enhancement.py`, `experiments/enhancement/` |
| **Peer Reviewers** | Member 1 (Primary — Pipeline A & C integration), Member 4 (Secondary — downstream segmentation contrast impact) |

---

## 2. Milestone Objectives

Milestone 3 translates Milestone 2's image analysis findings (uneven EL background illumination, low-contrast micro-cracks, dark busbar shadows) into modular, verified spatial enhancement operators in `src/enhancement.py`:
1. Implement all mandatory spatial intensity & filtering enhancements: **Negative**, **Log**, **Power-Law (Gamma)**, **Contrast Stretching**, **Histogram Equalization**, **Mean Smoothing**, **Gaussian Smoothing**, **Median Smoothing**, **Laplacian Sharpening**, and **Gradient Sharpening** (plus optional **Histogram Matching**).
2. Deliver **at least 2 core pure NumPy implementations**: `convolve2d_numpy(...)` (verifying `(N - F + 2P)/S + 1` output shape and matching `cv2.filter2D` under identical `reflect` border padding) and `histogram_equalization_numpy(...)` (checked against `cv2.equalizeHist`).
3. Verify both NumPy implementations with 3x3/5x5 and 4x4 hand-worked numerical examples.
4. Run controlled dev-set experiments showing before/after histograms and visually/quantitatively explaining which EL defect contrast issues each enhancement corrects (and which ones amplify background noise).

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M3 (Member 3) |
| :--- | :--- | :--- |
| **Page 1** | Classical DIP Constraint | 100% classical intensity transforms and spatial filtering; zero learned CNN enhancers or CLAHE black-box abuse without full derivation. |
| **Page 3** | Border & Dtype Standard | `reflect` padding (`np.pad(..., mode="reflect")` matching `cv2.BORDER_REFLECT_101`), `uint8 [0, 255]` I/O, `<= 95` chars/line. |
| **Page 4** | Point Processing & Histograms | Image negative, log transform, power-law (gamma), contrast stretching, histogram equalization (and optional histogram matching). |
| **Page 4** | Spatial Filtering | Mean smoothing, Gaussian smoothing, median smoothing, Laplacian sharpening, and gradient sharpening via 2D spatial convolution. |
| **Page 7** | Individual NumPy Requirement | $\ge 2$ NumPy ops (`convolve2d_numpy`, `histogram_equalization_numpy`) with library equivalence checks and hand-worked examples. |
| **Page 8** | Dev-Set Evaluation | Before/after histograms and dev-set comparisons without touching `test_manifest.csv`. |
| **Page 11** | Grading Rubric | Image Analysis & Enhancement (15% / integrated rubric), Code Quality (10%), Experimental Rigor (15%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 2 Passed (`m2-baselines-ready`) | All | Milestone 2 | `notebooks/01_image_analysis.ipynb` Findings -> Design Decisions table completed on dev set. |
| `src/data.py` & `src/metrics.py` | Member 2 / 1 | Milestone 2 | Needed to load dev EL images and compute MSE/PSNR/IoU impacts. |
| Integration Contract (`Pipeline A & C`) | Member 1 | Early M3 | Pipeline A (`enhancement -> global/Otsu`) & Pipeline C (`enhancement -> restoration...`) call `src/enhancement.py`. |

---

## 5. Detailed Implementation Tasks

1. **Core NumPy Operators (`src/enhancement.py`):**
   - **NumPy op #1 — `convolve2d_numpy(image, kernel, stride=1, border_mode="reflect")`:**
     * Validate 2D `uint8` or `float64` image, 2D odd-sized kernel `(Fh, Fw)`, `stride >= 1`.
     * Flip kernel by $180^\circ$ (`kernel[::-1, ::-1]`) for true mathematical **convolution** (documenting explicitly that `cv2.filter2D` computes cross-correlation unless kernel is flipped!).
     * Pad with `P = F // 2` using `np.pad(..., mode=border_mode)` when `stride == 1`, verify output dimensions match `((H - Fh + 2*Ph) // stride + 1, (W - Fw + 2*Pw) // stride + 1)`.
     * Vectorize using `sliding_window_view` + `np.einsum` or tensordot for fast CPU execution (`< 10 min` Colab budget).
   - **NumPy op #2 — `histogram_equalization_numpy(image)`:**
     * Compute 256-bin histogram via `np.bincount(image.ravel(), minlength=256)`.
     * Compute CDF, find `cdf_min` (first non-zero entry), map LUT using standard OpenCV formula `round((cdf - cdf_min) / (N - cdf_min) * 255)` (handling constant-image edge case `N == cdf_min` safely by returning copy).
2. **Point Intensity Transforms (`src/enhancement.py`):**
   - `image_negative(image) -> np.ndarray`: `255 - image` (note: useful to inspect dark EL defects as bright ridges!).
   - `log_transform(image, c=None) -> np.ndarray`: $s = c \log(1 + r)$ with $c = 255 / \log(1 + \max(r))$ by default.
   - `gamma_transform(image, gamma=0.7, c=1.0) -> np.ndarray`: $s = 255 \cdot c \cdot (r / 255)^\gamma$ (`gamma < 1` expands dark crack details; `gamma > 1` compresses bright silicon glare).
   - `contrast_stretching(image, low_pct=2.0, high_pct=98.0) -> np.ndarray`: piecewise linear stretch clamping percentiles `[r_low, r_high]` to `[0, 255]`.
   - *(Optional)* `histogram_matching(source, reference) -> np.ndarray`: CDF inversion mapping `source` histogram to a target healthy EL reference cell.
3. **Spatial Smoothing & Sharpening (`src/enhancement.py`):**
   - `gaussian_kernel_2d(ksize=5, sigma=1.0) -> np.ndarray`: normalized 2D Gaussian kernel.
   - `mean_smooth(image, ksize=3)`, `gaussian_smooth(image, ksize=5, sigma=1.0)`, `median_smooth(image, ksize=3)` (using `convolve2d_numpy` for linear kernels).
   - `laplacian_sharpen(image, alpha=1.0, kernel_type="4-neighbor") -> np.ndarray`: $g = f - \alpha \nabla^2 f$ (using 4-neighbor or 8-neighbor Laplacian, computed in `float64`, clipped to `uint8 [0, 255]`).
   - `gradient_sharpen(image, alpha=0.5) -> np.ndarray`: adds Sobel/Prewitt gradient magnitude boost $g = f + \alpha |\nabla f|$ to accentuate thin cracks before segmentation.
4. **Dispatcher for `src/pipeline.py`:**
   - Provide `apply_enhancement(image, cfg: dict) -> np.ndarray` so `pipeline.py` cleanly dispatches any enhancement method from YAML configs.

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Implement** | `src/enhancement.py` | All point transforms, `convolve2d_numpy`, `histogram_equalization_numpy`, smoothing & sharpening. |
| **Create** | `tests/test_enhancement.py` | Unit tests, `convolve2d` shape & equivalence checks, `hist_eq` equivalence, hand-worked tests. |
| **Create** | `experiments/enhancement/histograms_comparison.py` | Script generating before/after histograms and enhancement panels on dev set. |
| **Update (Append)** | `experiments/experiment_log.csv` | Log dev-set enhancement comparison runs (Pipeline A variants). |

---

## 7. Proposed Function Signatures

```python
# src/enhancement.py
def convolve2d_numpy(
    image: np.ndarray,
    kernel: np.ndarray,
    stride: int = 1,
    border_mode: str = "reflect",
) -> np.ndarray: ...

def histogram_equalization_numpy(image: np.ndarray) -> np.ndarray: ...
def image_negative(image: np.ndarray) -> np.ndarray: ...
def log_transform(image: np.ndarray, c: float | None = None) -> np.ndarray: ...
def gamma_transform(image: np.ndarray, gamma: float = 0.7, c: float = 1.0) -> np.ndarray: ...
def contrast_stretching(
    image: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0
) -> np.ndarray: ...
def histogram_matching(source: np.ndarray, reference: np.ndarray) -> np.ndarray: ...
def gaussian_kernel_2d(ksize: int = 5, sigma: float = 1.0) -> np.ndarray: ...
def mean_smooth(image: np.ndarray, ksize: int = 3) -> np.ndarray: ...
def gaussian_smooth(image: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray: ...
def laplacian_sharpen(
    image: np.ndarray, alpha: float = 1.0, kernel_type: str = "4-neighbor"
) -> np.ndarray: ...
def gradient_sharpen(image: np.ndarray, alpha: float = 0.5) -> np.ndarray: ...
def apply_enhancement(image: np.ndarray, config: dict) -> np.ndarray: ...
```

---

## 8. Input / Output Contracts

| Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| `convolve2d_numpy` | `image`: `(H, W)` `uint8` or `float64`; `kernel`: `(Fh, Fw)` odd `float64`; `stride >= 1`; `border_mode="reflect"` | `np.ndarray` `float64`, shape `((H - Fh + 2*Ph)//stride + 1, (W - Fw + 2*Pw)//stride + 1)` (unclipped float so sharpening/gradients stay accurate!). |
| Point transforms & smoothing/sharpening | `image`: `(H, W)`, `uint8` `[0, 255]` | `np.ndarray`, shape `(H, W)`, `dtype=np.uint8`, range `[0, 255]`. |
| `histogram_equalization_numpy` | `image`: `(H, W)`, `uint8` `[0, 255]` | `np.ndarray`, shape `(H, W)`, `dtype=np.uint8`, range `[0, 255]`. |

---

## 9. Mathematical Background

1. **2D Discrete Convolution & Output Size:**
   $$(f * w)(x, y) = \sum_{s=-a}^{a} \sum_{t=-b}^{b} w(s, t)\, f(x - s, y - t), \qquad H_{\text{out}} = \left\lfloor \frac{N - F + 2P}{S} \right\rfloor + 1$$
2. **Intensity Transforms ($r \in [0, 255]$):**
   - Negative: $s = 255 - r$.
   - Log: $s = c \log(1 + r)$.
   - Gamma (Power-Law): $s = 255 \cdot c \cdot (r / 255)^\gamma$ ($\gamma < 1$ boosts dark EL defect detail; $\gamma > 1$ boosts high-intensity separation).
   - Contrast Stretch: $s = \text{clip}\!\left(\frac{r - r_{\text{low}}}{r_{\text{high}} - r_{\text{low}}} \cdot 255, 0, 255\right)$.
3. **Histogram Equalization Mapping:**
   $$s_k = \text{round}\!\left(\frac{\text{CDF}(k) - \text{CDF}_{\min}}{(H \cdot W) - \text{CDF}_{\min}} \cdot 255\right)$$
4. **Laplacian Sharpening:**
   With center-positive kernel $K = \begin{bmatrix} 0 & -\alpha & 0 \\ -\alpha & 1+4\alpha & -\alpha \\ 0 & -\alpha & 0 \end{bmatrix}$, $g = \text{clip}(f - \alpha \nabla^2 f, 0, 255)$.

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for convolve2d_numpy
def convolve2d_numpy(image, kernel, stride=1, border_mode="reflect"):
    validate image.ndim == 2 and kernel.ndim == 2
    Fh, Fw = kernel.shape
    validate Fh % 2 == 1 and Fw % 2 == 1 and stride >= 1
    k_flipped = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]
    ph, pw = Fh // 2, Fw // 2
    padded = np.pad(image.astype(np.float64), ((ph, ph), (pw, pw)), mode=border_mode)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (Fh, Fw))
    if stride > 1:
        windows = windows[::stride, ::stride]
    return np.einsum("ijab,ab->ij", windows, k_flipped)

# Pseudocode for histogram_equalization_numpy
def histogram_equalization_numpy(image):
    validate image.ndim == 2 and image.dtype == np.uint8
    hist = np.bincount(image.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0 or cdf[-1] == nonzero[0]:
        return image.copy()
    cdf_min = nonzero[0]
    lut = np.rint((cdf - cdf_min) / (image.size - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[image]
```

---

## 11. NumPy Implementation Requirements

Member 3's mandatory M3 **2+ pure NumPy operations**:
1. `convolve2d_numpy`: pure `np.pad`, `sliding_window_view`, kernel flip, and `np.einsum` (zero `cv2.filter2D` or `scipy.signal.convolve2d` inside).
2. `histogram_equalization_numpy`: pure `np.bincount`, `np.cumsum`, LUT indexing (zero `cv2.equalizeHist` or `skimage.exposure.equalize_hist` inside).

---

## 12. Library Equivalence Checks

- **`convolve2d_numpy` vs `cv2.filter2D` / `scipy.ndimage.convolve`:**
  - Because `cv2.filter2D` computes *correlation* while `convolve2d_numpy` computes *convolution*, test equivalence with `cv2.filter2D(img, cv2.CV_64F, kernel[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101)` or `scipy.ndimage.convolve(img.astype(np.float64), kernel, mode="mirror")`.
  - Max absolute difference must be `< 1e-10`.
- **`histogram_equalization_numpy` vs `cv2.equalizeHist`:**
  - Test on uniform, dark-skewed, bimodal, and constant uint8 test images.
  - `np.array_equal(histogram_equalization_numpy(img), cv2.equalizeHist(img))` (or max abs diff `<= 1` due to integer rounding tie-breaking on half-integers; document exact diff!).

---

## 13. Hand-Calculation Examples

### Example A: 5x5 Convolution Dimension & 3x3 Laplacian Sharpening Patch
- For a $5 \times 5$ image ($N=5$), $3 \times 3$ kernel ($F=3$), `reflect` padding ($P=1$), stride $S=1$:
  $$\text{Output size} = \frac{N - F + 2P}{S} + 1 = \frac{5 - 3 + 2(1)}{1} + 1 = 5.$$
- Consider a $3 \times 3$ patch containing a dark crack pixel (`20`) surrounded by healthy silicon (`80`), and sharpening kernel $K = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$:
  $$P_{\text{crack}} = \begin{bmatrix} 80 & 80 & 80 \\ 80 & 20 & 80 \\ 80 & 80 & 80 \end{bmatrix} \implies (P_{\text{crack}} * K)_{\text{center}} = 5(20) - (80 + 80 + 80 + 80) = 100 - 320 = -220 \xrightarrow{\text{clip}} 0.$$
  The crack deepens from `20` to `0`, widening contrast against `80`.
- **MSE & PSNR check:** Compare smoothed vs clean constant-plus-noise $3\times 3$ patch with center error $e = 12$: $\text{MSE} = \frac{12^2}{9} = 16.0$, $\text{PSNR} = 10\log_{10}(255^2 / 16.0) = 36.0897\text{ dB}$.
- **IoU check:** If contrast stretching recovers 1 missed crack pixel so $|A \cap B|$ rises from $3$ to $4$ ($|A|=4, |B|=4$), $\text{IoU} = \frac{|A \cap B|}{|A \cup B|}$ rises from $\frac{3}{4} = 0.75$ to $\frac{4}{4} = 1.00$.

### Example B: 4x4 `histogram_equalization_numpy` Hand Calculation
Let $I$ be a low-contrast $4 \times 4$ EL patch ($N_{\text{pix}} = 16$):
$$I = \begin{bmatrix} 10 & 10 & 20 & 20 \\ 10 & 30 & 30 & 40 \\ 20 & 30 & 50 & 50 \\ 40 & 50 & 60 & 60 \end{bmatrix}$$
- Histogram counts: `10: 3`, `20: 3`, `30: 3`, `40: 2`, `50: 3`, `60: 2`.
- CDF: `10->3`, `20->6`, `30->9`, `40->11`, `50->14`, `60->16`. Here $\text{CDF}_{\min} = 3$, denominator $= 16 - 3 = 13$.
- Mapping $s(r) = \text{round}\!\left(\frac{\text{CDF}(r) - 3}{13} \times 255\right)$:
  - $s(10) = \text{round}(0) = 0$
  - $s(20) = \text{round}(3/13 \times 255) = \text{round}(58.85) = 59$
  - $s(30) = \text{round}(6/13 \times 255) = \text{round}(117.69) = 118$
  - $s(40) = \text{round}(8/13 \times 255) = \text{round}(156.92) = 157$
  - $s(50) = \text{round}(11/13 \times 255) = \text{round}(215.77) = 216$
  - $s(60) = \text{round}(13/13 \times 255) = 255$

---

## 14. Required Experiments

1. **Spatial Enhancement Qualitative & Histogram Study (E-M3-3A):** Apply negative, log, gamma ($\gamma=0.6, 1.4$), contrast stretching $(2\%, 98\%)$, histogram equalization, Gaussian smoothing, and Laplacian/gradient sharpening to 5 diverse dev EL images (dark cell, bright hot-spot cell, hairline crack, black spot, busbar break). Plot before/after histograms and document which defect contrast issue each solves.
2. **Pipeline A Dev-Set Comparison (E-M3-3B):** Evaluate `enhancement -> Otsu` across enhancement variants on `dev_manifest.csv` and log IoU, Dice, and runtime to `experiments/experiment_log.csv`.

---

## 15. Required Tables & Visualizations

1. **Table M3-3.1:** Enhancement Operator Matrix (Transform, Key Parameters, EL Defect Issue Addressed, Potential Side Effect e.g. background noise boost, Dev Pipeline A IoU).
2. **Figure M3-3.1:** Before/After Spatial Images + Intensity Histograms Grid (Raw EL vs Gamma vs Contrast Stretch vs Histogram Equalization vs Laplacian Sharpened).
3. **Figure M3-3.2:** Kernel & Smoothing Comparison (3x3 Mean vs 5x5 Gaussian vs Laplacian Sharpening on hairline crack crop).

---

## 16. Unit Tests & Acceptance Criteria

- `tests/test_enhancement.py`:
  - Verifies `convolve2d_numpy` matches `scipy.ndimage.convolve(..., mode="mirror")` within `1e-10` across asymmetric kernels (tests the $180^\circ$ flip!).
  - Verifies `(N - F + 2P)/S + 1` shape formula for `stride=1` and `stride=2`.
  - Verifies `histogram_equalization_numpy` matches the 4x4 hand example (`[0, 59, 118, 157, 216, 255]`) and `cv2.equalizeHist` (when `cv2` is installed) and handles constant images without division by zero.

---

## 17. Expected GitHub Branch Names

- `feature/m03-spatial-enhancement`

---

## 18. Suggested Meaningful Commit Messages

- `feat(enhancement): implement NumPy convolve2d and histogram equalization`
- `feat(enhancement): add negative, log, gamma, contrast stretch, and sharpening`
- `test(enhancement): add hand-worked 4x4 hist_eq and convolve2d equivalence tests`
- `exp(m03): generate before/after enhancement histograms on dev set`

---

## 19. Pull Request Checklist

- [ ] Pure NumPy `convolve2d_numpy` and `histogram_equalization_numpy` use zero `cv2`/`scipy`/`skimage`.
- [ ] `convolve2d_numpy` flips kernel by $180^\circ$ (true convolution) and returns `float64`.
- [ ] All point/smoothing/sharpening functions return `uint8` `[0, 255]` with shape `(H, W)`.
- [ ] Lines `<= 95` chars; full docstrings; no hard-coded paths.
- [ ] Dev-set Pipeline A experiments logged cleanly in `experiments/experiment_log.csv`.
- [ ] Peer review approved by Member 1 and Member 4.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 1 (verifies `apply_enhancement` config dispatch in `src/pipeline.py` and `experiment_log.csv` rows).
- **Secondary Reviewer:** Member 4 (verifies whether sharpening or global histogram equalization causes false-positive busbar edges in `src/segmentation.py`).

---

## 21. Report-Section Responsibilities

In Milestone 3, Member 3 drafts technical content and figures for:
- **Section III-A (Image Analysis & Spatial Enhancement):** Intensity transform formulas, histogram equalization CDF derivation, and before/after histogram interpretation on EL defects.

---

## 22. Common Implementation Mistakes

1. **Forgetting the $180^\circ$ kernel flip in `convolve2d_numpy`:** Symmetric kernels (Gaussian, Laplacian) hide this bug, while asymmetric kernels (Sobel $G_x$, Prewitt) expose it immediately. Always test `convolve2d_numpy` with an asymmetric kernel!
2. **Overflow/underflow in `uint8` sharpening:** Computing `image - laplacian` in `uint8` wraps negative values to `255` instead of `0`. Always cast to `np.float64`, compute, then `np.clip(..., 0, 255).astype(np.uint8)`.
3. **Histogram equalization over-amplifying dark background noise:** Global histogram equalization stretches empty dark cell margins into speckle noise; document why percentile `contrast_stretching` or moderate `gamma` may outperform global equalization in Pipeline C!
4. **Zero division on uniform patches in `contrast_stretching` or `histogram_equalization_numpy`:** Always guard `r_high == r_low` and `N == cdf_min`.

---

## 23. Likely Individual Defense Questions

1. *Own work:* What is the exact mathematical difference between 2D convolution and 2D cross-correlation, and how does `cv2.filter2D` behave?
2. *Own work:* Why can global histogram equalization hurt segmentation of small EL defects on a mostly uniform silicon background?
3. *Own work:* In power-law transform $s = c r^\gamma$, would you choose $\gamma < 1$ or $\gamma > 1$ to expand contrast inside dark micro-cracks, and why?
4. *Full pipeline:* How do your Milestone 2 gray-level quantization findings inform whether an 8-bit enhancement step preserves enough dynamic range for Member 4's adaptive threshold?

---

## 24. Definition of Done

- [ ] Gate 2 verified passed prior to M3 work.
- [ ] `src/enhancement.py` complete with all mandatory spatial transforms + 2 pure NumPy ops (`convolve2d_numpy`, `histogram_equalization_numpy`).
- [ ] Equivalence tests and 3x3/4x4/5x5 hand-worked unit tests pass.
- [ ] Before/after histograms and Pipeline A dev-set experiments logged to `experiments/experiment_log.csv`.
- [ ] PR reviewed and approved by Member 1 & Member 4 and merged to `main`.
