# Work Package — Phase 1 (Milestones 1 & 2): Member 4 — Segmentation, Morphology & Measurement

> **Document Status:** Active Phase 1 Specification (Milestones 1 & 2)  
> **Target Tags:** `m1-topic-settled` (Week 9), `m2-baselines-ready` (Week 10)  
> **Project:** SolarEye — Explainable PV Defect Detection & Quantification using Classical DIP  
> **Course:** CSE281 Digital Image Processing (Alamein International University)

---

## Milestone Quick Navigation (M1 vs M2)

| Dimension | Milestone 1 (Topic Settled — Week 9) | Milestone 2 (Baselines Ready — Week 10) |
| :--- | :--- | :--- |
| **Primary Goal** | Specify Baseline 0 & Baseline 1 architecture and lock the canonical dark-defect foreground polarity contract (`mask=1`) | Implement pure Baseline 0 (`raw < 127`) & Baseline 1 (Otsu dark-defect + single `3x3` opening), NumPy Otsu prototype check, run on dev set, save CSV + figures |
| **Key Files** | `docs/work_packages/...` baseline spec & `src/segmentation.py` / `src/morphology.py` M1/M2 design stubs | `src/segmentation.py` (global + NumPy/cv2 Otsu), `src/morphology.py` (`morph_opening`, `connected_component_stats`), `tests/test_segmentation.py`, `tests/test_morphology.py`, `tests/test_baselines.py`, `experiments/results/` |
| **Branches** | `feature/m01-baseline-spec` | `feature/m02-baselines-implementation` |
| **Reviewer** | Member 1 (Tech Lead) | Member 1 (Tech Lead) & Member 3 |
| **Release Tag** | `m1-topic-settled` | `m2-baselines-ready` |

---

## 0. Quick Action Checklist

### Milestone 1 (Topic Settled — Week 9)
- [ ] Create branch `feature/m01-baseline-spec` from `main`.
- [ ] Lock dark-defect foreground polarity (`1 = dark defect`, `0 = healthy silicon`) and untuned Baseline 0/1 specs in `src/segmentation.py` & `src/morphology.py`.
- [ ] Verify `configs/baseline_0.yaml` (`threshold: 127`) and `configs/baseline_1.yaml` (`otsu` + `opening_size: 3`) with Member 1.
- [ ] Open PR reviewed by **Member 1** and merge before tag `m1-topic-settled`.

### Milestone 2 (Baselines Ready — Week 10)
- [ ] Create branch `feature/m02-baselines-implementation` from `main`.
- [ ] Implement `global_threshold`, pure-NumPy `otsu_threshold_numpy` (with `cv2.THRESH_OTSU` parity), and `otsu_threshold_cv2` in `src/segmentation.py`.
- [ ] Implement `morph_opening` (`3x3` rect) and `connected_component_stats` (`connectivity=8`) in `src/morphology.py`.
- [ ] Pass `pytest tests/test_segmentation.py tests/test_morphology.py tests/test_baselines.py -v` (4x4 Otsu & 5x5 opening hand examples).
- [ ] Run Baseline 0 & 1 on `dev_manifest.csv` only, save `experiments/results/baseline_{0,1}_dev.csv` + `experiments/figures/m02_baseline_success_failure.png`, open PR reviewed by **Member 1** & **Member 3**, and merge before tag `m2-baselines-ready`.

---

## 1. Member Identity & Role

- **Member ID:** Member 4
- **Primary Title:** Segmentation, Mathematical Morphology & Defect Measurement Lead
- **Scope in Phase 1 (M1 & M2):**
  - Formally define SolarEye's **foreground polarity contract**: in PV electroluminescence (EL) images, cracks, black spots, and interrupted busbars appear **darker** than healthy active silicon; therefore, foreground defect pixels (`mask == 1`) correspond to intensities **below** threshold (`raw < T`, or thresholding the inverted grayscale image `255 - raw`).
  - Design and implement **Baseline 0** (strictly pure global threshold `T = 127` on raw `uint8` grayscale, NO pre-filtering, NO tuning, NO post-processing) and **Baseline 1** (Otsu thresholding on dark-defect polarity followed by **exactly one** `3x3` rectangular morphological opening).
  - Prototype and verify `otsu_threshold_numpy` against `cv2.threshold(..., cv2.THRESH_OTSU)` and a hand-worked `3x3`/`4x4` histogram example.
  - Run both baselines across `data/splits/dev_manifest.csv`, saving per-image metrics CSV, summary statistics, and side-by-side success/failure visualizations.
- **Future-Phase Continuity (M3/M4 Preview — Do Not Implement Advanced M3 Stages Yet):** In Milestone 3 you will extend `src/segmentation.py` (Roberts, Prewitt, Sobel, Laplacian, LoG, Adaptive thresholding, Hough/line masks for busbar vs crack separation) and `src/morphology.py` (erosion, dilation, opening, closing across 3+ sizes x 2+ shapes, hole filling, small-object removal, decision rule) including pure NumPy `sobel_gradients_numpy`, `binary_erosion_numpy`, and `binary_dilation_numpy`.

---

## 2. Milestone Objectives

### Milestone 1 (Topic Settled — Week 9)
1. Author the **Baseline Design Specification**: define Baseline 0 and Baseline 1 cleanly so they act as an honest, untuned classical lower bound against Milestone 3 Pipelines A, B, and C.
2. Document the **Explicit Foreground Polarity Definition** (`dark_defects=True -> mask=1`) with physical EL justification (recombination/inactive silicon emits zero/low EL photons, making defects dark while healthy silicon is bright).
3. Verify `configs/baseline_0.yaml` and `configs/baseline_1.yaml` parameters with Member 1 (`threshold: 127`, `opening_size: 3`, `dark_defects: true`).

### Milestone 2 (Baselines Ready — Week 10)
1. Implement `global_threshold`, `otsu_threshold_numpy`, and `otsu_threshold_cv2` in `src/segmentation.py`.
2. Implement `morph_opening` (single `3x3` rectangular morphological opening) and `connected_component_stats` (8-connectivity count, pixel areas, bounding boxes) in `src/morphology.py`.
3. Verify `otsu_threshold_numpy` exact parity against `cv2.threshold(..., cv2.THRESH_OTSU)` and a hand-worked histogram maximization example.
4. Execute **Baseline 0** and **Baseline 1** over the **entire dev split** (`data/splits/dev_manifest.csv`) via Member 1's `src/pipeline.py` runners and `src/metrics.py`, save per-image results to `experiments/results/baseline_0_dev.csv` and `baseline_1_dev.csv`, compute summary stats, and generate side-by-side success/failure figures.

---

## 3. Official Specification References (Pages 1–11)

| Spec Page | Section / Topic | Relevance to Member 4 (M1 & M2) |
| :--- | :--- | :--- |
| **Page 4** | NumPy Implementation & Library Equivalence | Build and verify `otsu_threshold_numpy` against `cv2.THRESH_OTSU` with a hand-worked numerical example. |
| **Page 5** | Thresholding (Global, Otsu) & Morphology (Opening) | Baseline 0 uses fixed Global Threshold (`127`); Baseline 1 uses Otsu + single `3x3` morphological opening. |
| **Page 6** | Baseline Pipelines & Quantitative Evaluation | Baselines 0 & 1 establish quantitative lower bounds (IoU, Dice, Precision, Recall, Area Error, Count Error, runtime) on the dev set. |
| **Page 7** | Code Quality (`<=95` chars/line, docstrings, `BGR->RGB`) | Clean, modular functions in `src/segmentation.py`, `src/morphology.py`, and unit tests. |
| **Page 11** | Grading Rubric: 15% Baselines & Comparative Experiments | M2 Baselines 0 & 1 directly anchor the **15% Baselines & Comparative Experiments** rubric criterion. |

---

## 4. Prerequisites & Dependencies

### Milestone 1 (Week 9)
- Agreement on `docs/INTEGRATION_CONTRACT.md`: binary masks MUST be `uint8` `{0, 1}` (`1 = dark defect foreground`).
- `configs/baseline_0.yaml` and `configs/baseline_1.yaml` created by Member 1.

### Milestone 2 (Week 10)
- **M1 Gate (`m1-topic-settled`) passed.**
- **From Member 2:** `src/data.py` (`load_image`, `load_mask`) and `data/splits/dev_manifest.csv` merged on `main`.
- **From Member 1:** `src/metrics.py` (`compute_iou`, `compute_dice`, `compute_precision_recall`, `compute_area_error`, `compute_count_error`) and `src/pipeline.py` (`run_baseline_0`, `run_baseline_1` integration wrappers).

---

## 5. Detailed Implementation Tasks

### Milestone 1 (Topic Settled — Week 9)
1. **Formalize Foreground Polarity Rule:**
   - Document why standard `img > T` marks healthy bright silicon as `1` (inverting IoU!).
   - Define `dark_defects=True` polarity:
     - For Global Threshold (`T=127`): `mask = (image < 127).astype(np.uint8)` (or `(255 - image) > (255 - 127)`).
     - For Otsu Threshold: either compute Otsu on `image` and select `(image < T_otsu).astype(np.uint8)` OR invert `inv = 255 - image`, compute `T_inv` via Otsu, and take `(inv > T_inv).astype(np.uint8)`. *(Verify boundary behavior `< T` vs `<= T` against `cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU`!)*
2. **Specify Pure Baseline Rules (Zero Cheating / Zero Leakage):**
   - **Baseline 0 (Strict):** Input raw grayscale `uint8` -> `global_threshold(image, threshold=127, dark_defects=True)` -> `{0,1}` mask. Strictly NO smoothing, NO contrast enhancement, NO morphology, NO threshold tuning!
   - **Baseline 1 (Strict):** Input raw grayscale `uint8` -> `otsu_threshold_numpy(image, dark_defects=True)` -> **one single** `morph_opening(binary, ksize=3, shape="rect")` -> `{0,1}` mask. No closing, no hole filling, no adaptive thresholding.

### Milestone 2 (Baselines Ready — Week 10)
1. **Implement `src/segmentation.py` (M2 Scope):**
   - `global_threshold(image, threshold=127, dark_defects=True) -> np.ndarray`: validates 2D `uint8`, returns `{0, 1}` `uint8` mask (`image < threshold` when `dark_defects=True`, else `image > threshold`).
   - `otsu_threshold_numpy(image, dark_defects=True) -> tuple[int, np.ndarray]`: pure NumPy 256-bin histogram maximization of between-class variance $\sigma_B^2(t)$ returning `(best_t, binary_mask)`. Must match `cv2.THRESH_OTSU` threshold selection rule (`<= t` vs `< t` — match `cv2.THRESH_BINARY_INV` exactly: pixels `<= t` become foreground `1`!).
   - `otsu_threshold_cv2(image, dark_defects=True) -> tuple[int, np.ndarray]`: OpenCV reference wrapper for parity testing.
2. **Implement `src/morphology.py` (M2 Scope):**
   - `morph_opening(mask, ksize=3, shape="rect") -> np.ndarray`: validates `{0, 1}` `uint8` mask, builds `3x3` rectangular structuring element (`np.ones((3, 3), np.uint8)`), runs `cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)` (or NumPy erosion->dilation), returns `{0, 1}` `uint8`.
   - `connected_component_stats(mask, connectivity=8) -> dict`: computes component count, per-component pixel areas, centroids, and bounding boxes `(x, y, w, h)` using `cv2.connectedComponentsWithStats` (or `scipy.ndimage.label` fallback).
3. **Run Baselines 0 & 1 on Dev Set (`data/splits/dev_manifest.csv`):**
   - Iterate over every image in `dev_manifest.csv` (NEVER `test_manifest.csv`!).
   - Evaluate every metric (`IoU`, `Dice`, `Precision`, `Recall`, `AreaError`, `CountError`, `runtime_s`) per image.
   - Save per-image tables (`experiments/results/baseline_0_dev.csv`, `experiments/results/baseline_1_dev.csv`), aggregate mean/std/median/min/max, and coordinate with Member 1 to log summary rows into `experiments/experiment_log.csv`.
   - Generate side-by-side figure panels (`Raw EL | GT Mask | Baseline 0 Mask | Baseline 1 Mask`) for **3 representative success cases** and **3 representative failure cases** (e.g., vignetting false positives in Baseline 0, thin micro-cracks erased by `3x3` opening in Baseline 1).

---

## 6. Files to Create / Modify

### Milestone 1 (Week 9)
- `src/segmentation.py` (M1/M2 docstrings, polarity contract & baseline specs)
- `src/morphology.py` (M1/M2 docstrings & `morph_opening` contract)

### Milestone 2 (Week 10)
- `src/segmentation.py` (implement `global_threshold`, `otsu_threshold_numpy`, `otsu_threshold_cv2`; keep M3 edge/adaptive/Hough methods as `NotImplementedError` stubs)
- `src/morphology.py` (implement `morph_opening`, `connected_component_stats`; keep M3 advanced morphology/decision rules as `NotImplementedError` stubs)
- `tests/test_segmentation.py` (global polarity + NumPy Otsu vs `cv2.THRESH_OTSU` + hand example)
- `tests/test_morphology.py` (3x3 opening removes isolated 1-px noise, preserves 3x3 block)
- `tests/test_baselines.py` (end-to-end Baseline 0 and Baseline 1 contract & determinism tests)
- `experiments/results/baseline_0_dev.csv` & `baseline_1_dev.csv`
- `experiments/figures/m02_baseline_success_failure.png`

---

## 7. Proposed Function Signatures

```python
# src/segmentation.py (Milestone 2 Baselines)
def global_threshold(
    image: np.ndarray,
    threshold: int = 127,
    dark_defects: bool = True,
) -> np.ndarray: ...

def otsu_threshold_numpy(
    image: np.ndarray,
    dark_defects: bool = True,
) -> tuple[int, np.ndarray]: ...

def otsu_threshold_cv2(
    image: np.ndarray,
    dark_defects: bool = True,
) -> tuple[int, np.ndarray]: ...

# src/morphology.py (Milestone 2 Baseline 1 + Measurement)
def morph_opening(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray: ...

def connected_component_stats(
    mask: np.ndarray,
    connectivity: int = 8,
) -> dict[str, Any]: ...
```

---

## 8. Input / Output Contracts

1. **Thresholding Functions (`global_threshold`, `otsu_threshold_*`):**
   - Input: `image` (`np.ndarray`, strictly 2D `(H, W)`, `dtype=np.uint8`, `[0, 255]`). Raise `ValueError` if 3D or non-`uint8`.
   - Output (`global_threshold`): `np.ndarray`, `dtype=np.uint8`, shape `(H, W)`, values strictly `{0, 1}` (`1 = dark defect` when `dark_defects=True`).
   - Output (`otsu_threshold_*`): `(threshold_int, mask)` where `threshold_int` is Python `int` in `[0, 255]` and `mask` is `np.ndarray`, `dtype=np.uint8`, values `{0, 1}`.
2. **`morph_opening(mask, ksize=3, shape="rect")`:**
   - Input: `mask` (`np.ndarray`, 2D `uint8`, values strictly `{0, 1}`), `ksize` (odd positive `int >= 1`), `shape` in `{"rect", "cross", "ellipse"}`.
   - Output: `np.ndarray`, `dtype=np.uint8`, shape `(H, W)`, values `{0, 1}`. Does not mutate input `mask`.
3. **`connected_component_stats(mask, connectivity=8)`:**
   - Input: `mask` (`np.ndarray`, 2D `uint8`, `{0, 1}`), `connectivity` in `{4, 8}`.
   - Output dict: `{"count": int, "total_defect_pixels": int, "areas": list[int], "bboxes": list[tuple[int, int, int, int]], "centroids": list[tuple[float, float]]}` (excluding background label `0`).

---

## 9. Mathematical Background

1. **Global Thresholding with Dark-Defect Polarity:**
   $$M(r, c) = \begin{cases} 1, & \text{if } I(r, c) < T \text{ (or } \le T\text{)} \\ 0, & \text{otherwise} \end{cases}$$
   For Baseline 0, $T = 127$ is fixed a priori without inspecting data.
2. **Otsu's Automatic Thresholding (Maximizing Between-Class Variance):**
   Let $p_i = n_i / (HW)$ be the normalized histogram probability of intensity $i \in \{0, \dots, 255\}$. For candidate threshold $t \in \{0, \dots, 254\}$ splitting pixels into class $C_0 = [0, t]$ (dark defects) and $C_1 = [t+1, 255]$ (healthy silicon):
   $$\omega_0(t) = \sum_{i=0}^{t} p_i, \qquad \omega_1(t) = 1 - \omega_0(t)$$
   $$\mu_0(t) = \frac{1}{\omega_0(t)} \sum_{i=0}^{t} i\, p_i, \qquad \mu_1(t) = \frac{1}{\omega_1(t)} \sum_{i=t+1}^{255} i\, p_i$$
   The optimal threshold $t^*$ maximizes the between-class variance:
   $$\sigma_B^2(t) = \omega_0(t)\, \omega_1(t) \left(\mu_0(t) - \mu_1(t)\right)^2$$
   $$t^* = \arg\max_{0 \le t \le 254} \sigma_B^2(t)$$
   With `cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU`, pixels satisfying $I(r,c) \le t^*$ are assigned foreground `1`.
3. **Binary Morphological Opening ($A \circ B$):**
   Erosion followed by dilation using structuring element $B$ (for Baseline 1, $B = \mathbf{1}_{3 \times 3}$):
   $$A \circ B = (A \ominus B) \oplus B$$
   Opening eliminates isolated 1-pixel or 2-pixel background noise specks while preserving larger connected regions—**but** can accidentally break or erase thin 1-pixel EL micro-cracks (an expected Baseline 1 limitation you must analyze!).

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for src/segmentation.py (M2 Otsu in pure NumPy)

def otsu_threshold_numpy(image, dark_defects=True):
    # 1. Validate 2D uint8 image
    # 2. hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    # 3. total = image.size
    #    p = hist / total
    # 4. intensities = np.arange(256, dtype=np.float64)
    # 5. omega0 = np.cumsum(p)[:-1]         # t = 0..254
    #    omega1 = 1.0 - omega0
    #    cum_mean = np.cumsum(p * intensities)[:-1]
    #    global_mean = np.sum(p * intensities)
    # 6. Mask valid splits where omega0 > 0 and omega1 > 0
    #    mu0 = cum_mean / omega0
    #    mu1 = (global_mean - cum_mean) / omega1
    #    sigma_b2 = omega0 * omega1 * ((mu0 - mu1) ** 2)
    # 7. best_t = int(np.argmax(sigma_b2))
    #    (Note: cv2.threshold checks t where sigma_b2 is max; if flat image, best_t=0)
    # 8. If dark_defects:
    #        mask = (image <= best_t).astype(np.uint8)
    #    Else:
    #        mask = (image > best_t).astype(np.uint8)
    # 9. Return best_t, mask
```

---

## 11. NumPy Implementation Requirements

- **Milestone 2 Requirement:** Implement `global_threshold` and `otsu_threshold_numpy` in **100% pure NumPy** (`np.bincount`, `np.cumsum`, `np.argmax`) without calling `cv2.threshold` or `skimage.filters.threshold_otsu` inside `otsu_threshold_numpy`.
- **Milestone 3 Bridge (Know Now, Implement in M3):** Member 4 fulfills the official "2+ non-trivial NumPy DIP operations" rule across M2/M3 with `otsu_threshold_numpy` (M2), `sobel_gradients_numpy` (M3), `binary_erosion_numpy` (M3), and `binary_dilation_numpy` (M3). Building and verifying `otsu_threshold_numpy` in M2 gives you an early tested NumPy module!

---

## 12. Library Equivalence Checks

1. **`otsu_threshold_numpy` vs `cv2.threshold(..., cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)`:**
   - Assert `abs(t_np - int(t_cv2)) <= 1` (and **exact equality** `t_np == int(t_cv2)` on bimodal test patches with unique maximum) and `np.array_equal(mask_np, (mask_cv2 > 0).astype(np.uint8))` across sample dev images!
   - *Tie-breaking note:* If multiple consecutive thresholds share the exact same maximum $\sigma_B^2$ (e.g., an empty histogram gap between two peaks), `cv2.threshold` averages the maximizing thresholds (`(t_first + t_last) / 2`) whereas `np.argmax` picks the first. Documenting/matching that tie-breaker guarantees `t_np == int(t_cv2)` and `np.array_equal`!
2. **`connected_component_stats` vs `scipy.ndimage.label`:**
   - Assert component `count` from `cv2.connectedComponentsWithStats(..., connectivity=8)` matches `scipy.ndimage.label(mask, structure=np.ones((3,3)))[1]`.

---

## 13. Hand-Calculation Examples

### Hand Example A: Otsu Between-Class Variance on a `4x4` Patch
Consider a `4x4` patch (16 pixels) with 6 dark defect pixels (`20` and `40`) and 10 bright silicon pixels (`200` and `220`):
$$I = \begin{bmatrix} 20 & 20 & 200 & 220 \\ 40 & 20 & 200 & 220 \\ 40 & 200 & 220 & 220 \\ 40 & 200 & 200 & 220 \end{bmatrix}$$
Histogram probabilities ($N = 16$):
$p_{20} = 3/16 = 0.1875$, $p_{40} = 3/16 = 0.1875$, $p_{200} = 5/16 = 0.3125$, $p_{220} = 5/16 = 0.3125$.
Global mean:
$$\mu_T = \frac{3(20) + 3(40) + 5(200) + 5(220)}{16} = \frac{60 + 120 + 1000 + 1100}{16} = \frac{2280}{16} = 142.5$$

Evaluate key candidate thresholds $t$:
1. **$t = 20$:**
   - $\omega_0 = 3/16 = 0.1875$, $\mu_0 = 20$
   - $\omega_1 = 13/16 = 0.8125$, $\mu_1 = (3(40)+5(200)+5(220))/13 = 2220/13 \approx 170.769$
   - $\sigma_B^2(20) = 0.1875 \times 0.8125 \times (20 - 170.769)^2 \approx 0.15234 \times 22731.36 \approx \mathbf{3462.98}$
2. **$t = 40$ (and identically any $t \in [40, 199]$):**
   - $\omega_0 = 6/16 = 0.375$, $\mu_0 = (3(20)+3(40))/6 = 30$
   - $\omega_1 = 10/16 = 0.625$, $\mu_1 = (5(200)+5(220))/10 = 210$
   - $\sigma_B^2(40) = 0.375 \times 0.625 \times (30 - 210)^2 = 0.234375 \times 32400 = \mathbf{7593.75}$
3. **$t = 200$:**
   - $\omega_0 = 11/16 = 0.6875$, $\mu_0 = (180 + 1000)/11 = 107.273$
   - $\omega_1 = 5/16 = 0.3125$, $\mu_1 = 220$
   - $\sigma_B^2(200) = 0.6875 \times 0.3125 \times (107.273 - 220)^2 \approx 0.21484 \times 12707.44 \approx \mathbf{2730.11}$

Maximum $\sigma_B^2 = 7593.75$ occurs across $t \in [40, 199]$! Using `I <= t*` cleanly isolates all 6 dark defect pixels (`20` and `40`) as `mask = 1` (`IoU = 1.0`).

### Hand Example B: `5x5` Morphological Opening (`3x3` Rect SE)
Given binary `{0, 1}` mask $A$ containing one isolated noise pixel at `(0, 4)` and a `3x3` defect block at rows `2..4`, cols `1..3`:
$$A = \begin{bmatrix} 0 & 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 1 & 1 & 0 \\ 0 & 1 & 1 & 1 & 0 \\ 0 & 1 & 1 & 1 & 0 \end{bmatrix}$$
1. **Erosion ($A \ominus B_{3\times 3}$, zero-padded border):** Only `(3, 2)` has all 9 neighbors equal to `1` -> single pixel at `(3, 2)`. `(0, 4)` vanishes!
2. **Dilation ($(A \ominus B) \oplus B_{3\times 3}$):** Expanding `(3, 2)` by `3x3` restores the exact `3x3` block at rows `2..4, cols 1..3`, while `(0, 4)` stays `0`.

---

## 14. Required Experiments

### Milestone 1 (Week 9)
- Verify Baseline 0 and Baseline 1 behavior on 2 synthetic toy patches (one dark defect on bright silicon, one uneven-illumination patch) to confirm polarity `mask=1` before touching dev images.

### Milestone 2 (Week 10 — Dev Set Only)
1. **Baseline 0 Dev-Set Benchmark:** Run strictly raw `global_threshold(img, threshold=127, dark_defects=True)` across every image in `data/splits/dev_manifest.csv`. Record per-image metrics to `experiments/results/baseline_0_dev.csv`.
2. **Baseline 1 Dev-Set Benchmark:** Run `otsu_threshold_numpy` (`dark_defects=True`) + single `3x3` rect `morph_opening` across every image in `data/splits/dev_manifest.csv`. Record per-image metrics to `experiments/results/baseline_1_dev.csv`.
3. **Qualitative Success/Failure Inspection:** Sort `baseline_1_dev.csv` by IoU/Dice, inspect top-3 successes and worst-3 failures, and explain physically why each failed (e.g., vignetting, low-contrast black spot, or thin crack erased by `3x3` opening).

---

## 15. Required Tables & Visualizations

1. **Table 1 (M2): Baseline 0 vs Baseline 1 Dev-Set Summary Table**
   Columns: `Baseline | Thresholding | Post-Processing | Mean IoU (±std) | Median IoU | Mean Dice | Precision | Recall | Mean Area Err | Mean Count Err | Mean Time (ms)`.
2. **Table 2 (M2): Polarity Verification & NumPy Otsu Parity Table** (comparing `otsu_threshold_numpy` vs `cv2.THRESH_OTSU` thresholds and mask `np.array_equal` across sample images).
3. **Figure (`experiments/figures/m02_baseline_success_failure.png`):** 4-column grid (`Raw Grayscale EL | Ground Truth Mask | Baseline 0 (T=127) | Baseline 1 (Otsu + 3x3 Open)`) showing 3 success cases and 3 failure cases with per-image IoU in titles.

---

## 16. Unit Tests & Acceptance Criteria

```bash
pytest tests/test_segmentation.py tests/test_morphology.py tests/test_baselines.py -v
```
**Mandatory M2 Test Cases:**
1. `test_global_threshold_dark_polarity`: asserts `image < 127 -> 1` and `>= 127 -> 0` with `dtype=uint8` `{0, 1}`.
2. `test_otsu_hand_example_and_cv2_parity`: verifies Hand Example A (`sigma_b2` peak at `[40, 199]`, exact `mask == 1` on `{20, 40}`) and parity with `cv2.THRESH_OTSU` on bimodal synthetic patches.
3. `test_morph_opening_hand_example`: verifies Hand Example B (`5x5` mask loses `(0,4)` isolated pixel and preserves `3x3` block).
4. `test_connected_component_stats_count`: verifies 8-connectivity component count, total area, and bounding boxes on a known multi-defect mask.
5. `test_baseline_0_and_1_end_to_end`: runs `run_baseline_0` and `run_baseline_1` from `src.pipeline`, asserts output dict schema (`mask`, `stages`, `runtime_s`, `metadata`) and `{0, 1}` mask contract.

---

## 17. Expected GitHub Branch Names & Exact Git Commands

- **Milestone 1 Branch:** `feature/m01-baseline-spec`
- **Milestone 2 Branch:** `feature/m02-baselines-implementation`

```bash
# Milestone 1
git checkout main && git pull origin main
git checkout -b feature/m01-baseline-spec
git add src/segmentation.py src/morphology.py
git commit -m "docs(m01): specify Baseline 0/1 rules and dark-defect foreground polarity contract"
git push -u origin feature/m01-baseline-spec

# Milestone 2
git checkout main && git pull origin main
git checkout -b feature/m02-baselines-implementation
pytest tests/test_segmentation.py tests/test_morphology.py tests/test_baselines.py -v
git add src/segmentation.py src/morphology.py tests/test_segmentation.py tests/test_morphology.py tests/test_baselines.py experiments/results/ experiments/figures/
git commit -m "feat(m02): implement Baseline 0/1, pure-NumPy Otsu, opening, and dev-set evaluation"
git push -u origin feature/m02-baselines-implementation
```

---

## 18. Suggested Meaningful Commit Messages

- **M1:**
  - `docs(m01): define dark-defect foreground polarity and untuned Baseline 0/1 contracts`
- **M2:**
  - `feat(m02): implement global_threshold and pure-NumPy otsu_threshold_numpy with cv2 parity`
  - `feat(m02): implement 3x3 morphological opening and 8-connected component stats`
  - `test(m02): add Otsu hand example, 5x5 opening, and Baseline 0/1 end-to-end tests`
  - `exp(m02): run Baseline 0 and Baseline 1 on dev split and save failure/success figures`

---

## 19. Pull Request Checklist

- [ ] Baseline 0 is strictly raw `threshold=127` with zero filtering, enhancement, or tuning.
- [ ] Baseline 1 uses Otsu (dark-defect polarity) + **exactly one** `3x3` rect opening.
- [ ] All returned masks are `uint8` strictly `{0, 1}` (`1 = dark defect`).
- [ ] Dev-set CSVs and figures use ONLY `data/splits/dev_manifest.csv` (never `test_manifest.csv`).
- [ ] All `.py` files pass `<= 95` characters/line and include docstrings.
- [ ] `pytest tests/test_segmentation.py tests/test_morphology.py tests/test_baselines.py -v` passes 100%.

---

## 20. Reviewer Assignment

- **Milestone 1 PR (`feature/m01-baseline-spec`):** Reviewed by **Member 1** (Tech Lead).
- **Milestone 2 PR (`feature/m02-baselines-implementation`):** Reviewed by **Member 1** (verifies `src/pipeline.py` and `src/metrics.py` integration) and **Member 3** (verifies failure modes align with M2 Image Analysis findings).

---

## 21. Report-Section Responsibilities

- **Section IV (Baseline Definitions & Foreground Polarity):** Formal polarity justification (`raw < T`), Baseline 0 & Baseline 1 equations, and M2 Baseline Benchmark Table + Success/Failure figure panel.
- *(In M3/M4 you will write Segmentation, Morphology, Decision Rule, and Failure Analysis sections.)*

---

## 22. Common Implementation Mistakes

1. **Inverted Foreground Polarity (`image > T`):** Thresholding `image > 127` labels healthy bright silicon as `1` and defects as `0`, destroying IoU and Precision! Always verify `dark_defects=True` selects dark pixels.
2. **Tuning Baseline 0 (`T=127`) or Adding Pre-Filtering to Baseline 0/1:** Defeats the scientific baseline comparison; Baseline 0 must remain strictly `raw < 127` and Baseline 1 must remain strictly Otsu + single `3x3` opening.
3. **Forgetting Flat-Image Guard in `otsu_threshold_numpy`:** If an image or test patch is completely constant (`omega0 == 0` or `omega1 == 0` everywhere), dividing `cum_mean / omega0` produces `NaN` unless masked! Always guard `valid = (omega0 > 0) & (omega1 > 0)`.
4. **Otsu Tie-Breaking Mismatch vs `cv2.THRESH_OTSU`:** On synthetic images with wide zero-count gaps between peaks, `np.argmax` picks the left edge of the plateau while OpenCV averages the tied indices (`mean(where(sigma_b2 == max))`). Handle plateau averaging to achieve exact threshold parity.
5. **Passing `{0, 255}` Mask to `morph_opening` or `metrics.py`:** Always validate and output `{0, 1}` `uint8`.

---

## 23. Likely Individual Defense Questions (Own Work + Full Pipeline)

1. **Own Work:** *"Walk through how Otsu's algorithm finds the optimal threshold $t^*$ mathematically without any labeled training data."*
   - *Key points:* Sweeps all $t \in [0, 254]$ on the normalized 256-bin intensity histogram and maximizes between-class variance $\sigma_B^2(t) = \omega_0(t)\omega_1(t)(\mu_0(t)-\mu_1(t))^2$, which is equivalent to minimizing weighted within-class variance.
2. **Own Work:** *"Why did Baseline 1 apply a `3x3` morphological opening after Otsu, and what tradeoff did you observe on thin EL micro-cracks?"*
   - *Key points:* Opening (erosion then dilation) removes isolated 1–2 px dark noise specks, improving Precision, but erodes 1–2 px wide micro-cracks, hurting Recall and Count Error (motivating closing / adaptive/edge segmentation in M3).
3. **Own Work:** *"Why does `Baseline 0` (`raw < 127`) fail heavily on EL images with vignetting or uneven illumination?"*
   - *Key points:* Healthy silicon near dark module edges drops below `127`, triggering huge false-positive blocks because a single global threshold ignores spatial illumination variation.
4. **Full Pipeline:** *"How do Member 1's `src/metrics.py` and Member 4's `connected_component_stats` work together for defect quantification?"*
   - *Key points:* Both treat `{0, 1}` masks with `connectivity=8` so `CountError = |N_pred - N_gt|` and `AreaError` measure consistent defect regions.
5. **Full Pipeline:** *"Why is Milestone 2 evaluation restricted strictly to `dev_manifest.csv`?"*
   - *Key points:* Observing failures on the test set before freezing M3/M4 hyperparameters would leak test knowledge into design choices.

---

## 24. Definition of Done

### Milestone 1 (Topic Settled — Week 9) DoD
- [ ] Baseline 0/1 design specs and foreground polarity rule merged to `main` after Member 1 review.

### Milestone 2 (Baselines Ready — Week 10) DoD
- [ ] `src/segmentation.py` (`global_threshold`, `otsu_threshold_numpy`, `otsu_threshold_cv2`) and `src/morphology.py` (`morph_opening`, `connected_component_stats`) merged to `main`.
- [ ] `pytest tests/test_segmentation.py tests/test_morphology.py tests/test_baselines.py -v` passes 100% including hand-worked Otsu & `5x5` opening examples and `cv2.THRESH_OTSU` parity.
- [ ] `experiments/results/baseline_0_dev.csv`, `baseline_1_dev.csv`, summary metrics in `experiments/experiment_log.csv`, and `experiments/figures/m02_baseline_success_failure.png` saved and verified strictly on `dev_manifest.csv`.
