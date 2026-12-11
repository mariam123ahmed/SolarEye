# Work Package M03 — Member 4: Segmentation, Morphology & Measurement

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 2 Passes)**
> **Phase / Milestone:** Phase 2 — Milestone 3 (Stages Working — Week 12)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 3 complete until Gate 2 (`m2-baselines-ready`) passes.
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = official 1,000 train; `test_manifest.csv` = official 500 test, strictly untouched in M3).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 2 (`m2-baselines-ready`) passes and `{0, 1}` dark-defect polarity contract is locked on `dev_manifest.csv` (1,000 MSPS train).
- [ ] **(Planned — Future Phase)** Branch `feature/m03-segmentation` from `main`.
- [ ] **(Planned — Future Phase)** Implement pure NumPy `otsu_threshold_numpy(...)` and `sobel_gradients_numpy(...)` plus Roberts, Prewitt, Laplacian, LoG, Global, Adaptive, Line/Point masks, and `suppress_busbars_hough` in `src/segmentation.py`.
- [ ] **(Planned — Future Phase)** Branch `feature/m03-morphology-measurement` from `main`.
- [ ] **(Planned — Future Phase)** Implement pure NumPy `binary_erosion_numpy(...)` and `binary_dilation_numpy(...)` plus opening/closing (3+ sizes, 2+ shapes), `fill_holes`, `remove_small_objects`, `measure_connected_components`, and `apply_decision_rule` (non-certification disclaimer) in `src/morphology.py`.
- [ ] **(Planned — Future Phase)** Verify all 4 NumPy ops against `cv2`/`skimage` and 3x3/4x4/5x5 hand examples in `tests/test_segmentation.py` and `tests/test_morphology.py`.
- [ ] **(Planned — Future Phase)** Run `python -m unittest tests/test_segmentation.py tests/test_morphology.py -v` and verify `<= 95` chars/line.
- [ ] **(Planned — Future Phase)** Run dev-set edge, busbar-suppression, and morphology prototype experiments on `dev_manifest.csv`, logging to `experiments/experiment_log.csv`.
- [ ] **(Planned — Future Phase)** Open PRs and obtain peer approval from **Member 1** (Primary) & **Member 2** (Secondary).

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 4 |
| **Role** | Segmentation, Edge/Line Detection, Morphological Refinement & Defect Measurement |
| **Primary Modules (M3)** | `src/segmentation.py`, `src/morphology.py` |
| **Supporting Artifacts** | `tests/test_segmentation.py`, `tests/test_morphology.py` |
| **Peer Reviewers** | Member 1 (Primary — Pipeline A/B/C integration & metrics), Member 2 (Secondary — border/noise consistency) |

---

## 2. Milestone Objectives

Milestone 3 builds the core defect isolation, structural filtering, and quantitative measurement stages used across Pipelines A, B, and C:
1. Implement all classical edge, line/point, and thresholding operators in `src/segmentation.py`: **Roberts**, **Prewitt**, **Sobel**, **Laplacian**, **LoG**, **Global**, **Otsu**, **Adaptive Thresholding**, **Line/Point detection masks**, and **Hough / edge linking** to distinguish straight conductive PV busbars/fingers from irregular cracks.
2. Implement classical binary morphological operators and defect measurements in `src/morphology.py`: **Erosion**, **Dilation**, **Opening**, **Closing** across **3+ sizes** (`3x3, 5x5, 7x7`) and **2+ shapes** (`rect`, `ellipse`/`cross`), **Hole Filling**, **Small-Object Removal**, **Connecting Broken Cracks**, **Connected-Component Measurement** (count, defect pixels, cell-region denominator area %, bounding boxes), and the **Experimental Image-Based Decision Rule** (explicitly NOT electrical efficiency or safety certification).
3. Deliver **4 pure NumPy implementations** ($\ge 2$ required): `otsu_threshold_numpy`, `sobel_gradients_numpy`, `binary_erosion_numpy`, and `binary_dilation_numpy`, verified against `cv2`/`skimage` under identical border padding/structuring-element anchors and 3x3/5x5 hand examples.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M3 (Member 4) |
| :--- | :--- | :--- |
| **Page 1** | Classical DIP Constraint | Pure morphological, gradient, Hough, and thresholding rules; zero deep segmentation networks. |
| **Page 6** | Edge, Line, Point & Thresholding | Roberts, Prewitt, Sobel, Laplacian, LoG, line/point masks, Hough/edge linking, Global, Otsu, Adaptive thresholding. |
| **Page 6** | Morphology & Measurement | Erosion, dilation, opening, closing (3+ sizes, 2+ shapes), hole filling, small-object removal, crack linking, connected components, decision rule. |
| **Page 7** | Individual NumPy Requirement | $\ge 2$ NumPy ops (`otsu_threshold_numpy`, `sobel_gradients_numpy`, `binary_erosion_numpy`, `binary_dilation_numpy`) with library equivalence & hand examples. |
| **Page 8** | Evaluation & Polarity Contract | Output binary masks `uint8` `{0, 1}` where `1` = dark EL defect foreground. |
| **Page 11** | Grading Rubric | Segmentation & Morphology (20%), Code Quality (10%), Experimental Rigor (15%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 2 Passed (`m2-baselines-ready`) | All | Milestone 2 | Baselines 0 & 1 (`run_baseline_0`, `run_baseline_1`) verified; polarity contract (`raw < T` -> `1`) locked. |
| `src/enhancement.py` (`convolve2d_numpy`) | Member 3 | M3 Week 12 | Optional helper or shared `reflect` border convention (`np.pad(..., mode="reflect")`). |
| `src/metrics.py` | Member 1 | Milestone 2 | `compute_iou`, `compute_dice`, `compute_area_error`, `compute_count_error`. |

---

## 5. Detailed Implementation Tasks

1. **Thresholding & Edge/Line Segmentation (`src/segmentation.py`):**
   - **NumPy op #1 — `otsu_threshold_numpy(image, dark_defects=True)`:** Compute 256-bin histogram, maximize between-class variance $\sigma_B^2(t) = w_0(t)w_1(t)(\mu_0(t) - \mu_1(t))^2$, return `(thresh, binary_mask_u8)` where `binary_mask_u8 = (image < thresh).astype(np.uint8)` (or `<= thresh` matching OpenCV convention—document exact `<` vs `<=`!).
   - **NumPy op #2 — `sobel_gradients_numpy(image, border_mode="reflect")`:** Compute $G_x, G_y, |G| = \sqrt{G_x^2 + G_y^2}$ using $3\times 3$ Sobel kernels and `reflect` padding.
   - Implement `global_threshold`, `adaptive_threshold` (local mean / Gaussian box subtract constant `C` for uneven EL illumination: `image < local_mean - C`), `roberts_edges`, `prewitt_edges`, `laplacian_edges`, `log_edges` (Gaussian blur + Laplacian).
   - Implement `line_point_masks` (horizontal, vertical, $+45^\circ$, $-45^\circ$ line masks + isotropic point mask) and `suppress_busbars_hough(edge_or_mask, ...)` (detect straight conductive busbars/grid fingers via Hough lines and suppress them while preserving irregular branching cracks!).
2. **Morphological Operators & Measurement (`src/morphology.py`):**
   - Implement `make_structuring_element(ksize, shape="rect")` supporting `ksize in {3, 5, 7, ...}` and `shape in {"rect", "ellipse", "cross"}`.
   - **NumPy op #3 — `binary_erosion_numpy(mask, se, border_value=0)`:** Pad binary mask with `border_value`, check where all `se == 1` positions in each window equal `1`.
   - **NumPy op #4 — `binary_dilation_numpy(mask, se, border_value=0)`:** Pad with `0`, check where any `se == 1` position in each window equals `1`.
   - Build `binary_opening(mask, se)` (`dilate(erode(mask))`) and `binary_closing(mask, se)` (`erode(dilate(mask))`).
   - Implement `fill_holes(mask)` (morphological reconstruction / border flood-fill from inverted borders), `remove_small_objects(mask, min_area=20)`, and `connect_broken_cracks(mask, ksize=5, shape="ellipse")` (closing + optional directional linking).
   - Implement `measure_connected_components(mask, cell_mask=None) -> dict`:
     * Use 8-connectivity (`scipy.ndimage.label` / two-pass union-find) to extract `defect_count`, `defect_pixels`, `cell_region_pixels` (full image area or active cell-region mask denominator), `defect_area_pct = 100.0 * defect_pixels / cell_region_pixels`, and `bboxes` `[(x, y, w, h, area), ...]`.
   - Implement `apply_decision_rule(measurements, cfg) -> dict`:
     * Experimental image-based severity triage (`"Pass (Minor/None)"`, `"Inspect (Moderate)"`, `"Reject (Severe)"`) based on `defect_area_pct`, `defect_count`, and max defect component area, carrying mandatory disclaimer: `"Experimental image-based triage only; NOT electrical efficiency or safety certification."`

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Implement** | `src/segmentation.py` | Roberts, Prewitt, Sobel, Laplacian, LoG, Global, Otsu, Adaptive, Line/Point, Hough busbar suppression. |
| **Implement** | `src/morphology.py` | SE factory, NumPy erosion/dilation, opening/closing, hole fill, small-object removal, CC measurement, rule. |
| **Create** | `tests/test_segmentation.py` | Equivalence checks for Otsu & Sobel + 3x3/4x4 hand examples + busbar vs crack synthetic test. |
| **Create** | `tests/test_morphology.py` | Equivalence checks for erosion/dilation + 5x5 hand example + CC count/area/bbox tests. |
| **Update (Append)** | `experiments/experiment_log.csv` | Dev-set segmentation & morphology stage benchmarks (Pipelines B & C). |

---

## 7. Proposed Function Signatures

```python
# src/segmentation.py
def otsu_threshold_numpy(
    image: np.ndarray, dark_defects: bool = True
) -> tuple[int, np.ndarray]: ...
def sobel_gradients_numpy(
    image: np.ndarray, border_mode: str = "reflect"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def global_threshold(
    image: np.ndarray, threshold: int = 127, dark_defects: bool = True
) -> np.ndarray: ...
def adaptive_threshold(
    image: np.ndarray, block_size: int = 35, c_offset: float = 8.0,
    method: str = "gaussian", dark_defects: bool = True,
) -> np.ndarray: ...
def roberts_edges(image: np.ndarray) -> np.ndarray: ...
def prewitt_edges(image: np.ndarray) -> np.ndarray: ...
def laplacian_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray: ...
def log_edges(image: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray: ...
def suppress_busbars_hough(
    mask: np.ndarray, min_line_length: int = 80, max_line_gap: int = 10
) -> np.ndarray: ...

# src/morphology.py
def make_structuring_element(ksize: int = 3, shape: str = "rect") -> np.ndarray: ...
def binary_erosion_numpy(
    mask: np.ndarray, se: np.ndarray, border_value: int = 0
) -> np.ndarray: ...
def binary_dilation_numpy(
    mask: np.ndarray, se: np.ndarray, border_value: int = 0
) -> np.ndarray: ...
def binary_opening(mask: np.ndarray, se: np.ndarray) -> np.ndarray: ...
def binary_closing(mask: np.ndarray, se: np.ndarray) -> np.ndarray: ...
def fill_holes(mask: np.ndarray) -> np.ndarray: ...
def remove_small_objects(mask: np.ndarray, min_area: int = 20) -> np.ndarray: ...
def measure_connected_components(
    mask: np.ndarray, cell_mask: np.ndarray | None = None
) -> dict: ...
def apply_decision_rule(measurements: dict, config: dict) -> dict: ...
```

---

## 8. Input / Output Contracts

| Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| `otsu_threshold_numpy` / `global_threshold` / `adaptive_threshold` | `image`: `(H, W)`, `uint8` `[0, 255]`; `dark_defects=True` | Binary mask `uint8` `{0, 1}`, shape `(H, W)` (`1` = dark defect). `otsu` returns `(int(thresh), mask)`. |
| `sobel_gradients_numpy` | `image`: `(H, W)`, `uint8` `[0, 255]` | `(gx, gy, mag)` all `float64`, shape `(H, W)`. |
| `binary_erosion_numpy` / `binary_dilation_numpy` / `opening` / `closing` | `mask`: `(H, W)`, `uint8` `{0, 1}`; `se`: `(K, K)` odd `uint8` `{0, 1}` | `np.ndarray`, shape `(H, W)`, `dtype=np.uint8`, values `{0, 1}`. |
| `measure_connected_components` | `mask`: `(H, W)`, `uint8` `{0, 1}` | `dict`: `{"defect_count": int, "defect_pixels": int, "cell_region_pixels": int, "defect_area_pct": float, "bboxes": list, "labels": (H,W) int32}`. |

---

## 9. Mathematical Background

1. **Otsu's Between-Class Variance Maximization:**
   For threshold $t \in \{0, \dots, 255\}$, $w_0(t) = \sum_{i=0}^{t} p_i$, $w_1(t) = 1 - w_0(t)$:
   $$\sigma_B^2(t) = w_0(t)\, w_1(t)\, \left[\mu_0(t) - \mu_1(t)\right]^2, \qquad t^* = \arg\max_{t} \sigma_B^2(t)$$
2. **Sobel Gradient Kernels ($3\times 3$):**
   $$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix} * I, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix} * I, \quad |\nabla I| = \sqrt{G_x^2 + G_y^2}$$
3. **Binary Morphological Erosion, Dilation, Opening & Closing:**
   $$A \ominus B = \{z \mid (B)_z \subseteq A\}, \quad A \oplus B = \{z \mid (\hat{B})_z \cap A \neq \emptyset\}, \quad A \circ B = (A \ominus B) \oplus B, \quad A \bullet B = (A \oplus B) \ominus B$$
4. **Connected-Component Area Percentage:**
   $$\text{Defect Area \%} = \frac{N_{\text{defect}}}{N_{\text{cell}}} \times 100\%$$

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for binary_erosion_numpy & binary_dilation_numpy
def binary_erosion_numpy(mask, se, border_value=0):
    validate mask.ndim == 2 and set(np.unique(mask)) <= {0, 1}
    k = se.shape[0]
    pad = k // 2
    padded = np.pad(mask, pad, mode="constant", constant_values=border_value)
    windows = np.lib.stride_tricks.sliding_window_view(padded, se.shape)
    se_bool = se.astype(bool)
    eroded = np.all(windows[:, :, se_bool] == 1, axis=-1)
    return eroded.astype(np.uint8)

def binary_dilation_numpy(mask, se, border_value=0):
    k = se.shape[0]
    pad = k // 2
    padded = np.pad(mask, pad, mode="constant", constant_values=border_value)
    windows = np.lib.stride_tricks.sliding_window_view(padded, se.shape)
    # Reflect SE for strict mathematical dilation if asymmetric
    se_bool = se[::-1, ::-1].astype(bool)
    dilated = np.any(windows[:, :, se_bool] == 1, axis=-1)
    return dilated.astype(np.uint8)
```

---

## 11. NumPy Implementation Requirements

Member 4's mandatory M3 **2+ pure NumPy operations** (4 delivered):
1. `otsu_threshold_numpy` (pure `np.bincount`, vectorized cumulative sums/means, `np.argmax`).
2. `sobel_gradients_numpy` (pure `np.pad(..., mode="reflect")`, `sliding_window_view`, `np.hypot`).
3. `binary_erosion_numpy` (pure `np.pad`, `sliding_window_view`, `np.all`).
4. `binary_dilation_numpy` (pure `np.pad`, `sliding_window_view`, `np.any`).

---

## 12. Library Equivalence Checks

- `otsu_threshold_numpy` vs `cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)`:
  - Exact threshold `t*` difference `<= 1` (due to `<=` vs `<` tie handling); `np.array_equal` on bimodal patches.
- `sobel_gradients_numpy` vs `cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)`:
  - Max abs diff `< 1e-10` for `Gx` and `Gy`.
- `binary_erosion_numpy` & `binary_dilation_numpy` vs `cv2.erode`/`cv2.dilate` (`borderType=cv2.BORDER_CONSTANT, borderValue=0`) and `skimage.morphology.binary_erosion`/`binary_dilation`:
  - `np.array_equal` must be `True` (exact `{0, 1}` pixel-for-pixel match!).

---

## 13. Hand-Calculation Examples

### Example A: 3x3 Sobel Gradient ($G_x, G_y, |G|$) & 4x4 Otsu Threshold
- Sobel on horizontal transition $P = \begin{bmatrix} 20 & 20 & 20 \\ 80 & 80 & 80 \\ 200 & 200 & 200 \end{bmatrix}$:
  $$G_x = (-20 + 20) + (-160 + 160) + (-200 + 200) = 0, \quad G_y = -80 + 800 = 720, \quad |G| = \sqrt{0^2 + 720^2} = 720.0.$$
- Otsu on $4 \times 4$ EL patch (4 dark defect pixels `[20, 20, 30, 20]`, 12 silicon pixels `[200, 210, 220]`):
  - Class 0 ($\le 30$): $w_0 = 4/16 = 0.25$, $\mu_0 = 22.5$.
  - Class 1 ($> 30$): $w_1 = 12/16 = 0.75$, $\mu_1 = 210.0$.
  - $\sigma_B^2 = 0.25 \times 0.75 \times (210.0 - 22.5)^2 = 0.1875 \times 35156.25 = 6591.7969$ (global max for $t \in [30, 199]$).

### Example B: 5x5 Binary Erosion & Dilation with 3x3 Cross SE + Dimension & IoU Check
- Output size formula for $5 \times 5$ mask ($N=5$), $3 \times 3$ SE ($F=3$), padding $P=1$, stride $S=1$:
  $$\frac{N - F + 2P}{S} + 1 = \frac{5 - 3 + 2(1)}{1} + 1 = 5.$$
- Let $M$ be a $5 \times 5$ mask with a 1-pixel noise speck at `(0, 0)` and a $3\times 3$ defect block at rows `2..4, cols 1..3`, eroded by a $3\times 3$ cross SE (`border_value=0`):
  - At `(0, 0)`: neighbors missing -> eroded to `0` (speck removed!).
  - At `(3, 2)` (center of $3\times 3$ block): all 5 cross pixels `(2,2), (3,1), (3,2), (3,3), (4,2)` equal `1` -> eroded output = `1`.
  - Dilating the single pixel `(3, 2)` back with the 3x3 cross restores the 5-pixel cross!
- **IoU & PSNR context:** If raw mask $A_{\text{raw}}$ has $|A_{\text{raw}}| = 10$ (including 1 speck), GT $B$ has $|B| = 9$, overlap $= 9$, then $\text{IoU}_{\text{raw}} = \frac{9}{10} = 0.9000$. Removing the 1-pixel speck via opening yields $\text{IoU}_{\text{morph}} = \frac{9}{9} = 1.0000$. (And upstream restoration PSNR $= 10\log_{10}(255^2/\text{MSE})$ keeps false gradient edges low before thresholding.)

---

## 14. Required Experiments

1. **Edge & Thresholding Comparison (E-M3-4A):** Compare Roberts, Prewitt, Sobel, Laplacian, LoG, Global, Otsu, and Adaptive thresholding on dev EL images (highlighting uneven illumination and dark cracks).
2. **Busbar Line-Suppression vs Crack Preservation (E-M3-4B):** Quantify false-positive reduction when suppressing straight conductive busbars/fingers via Hough/line masks while keeping irregular cracks intact.
3. **Morphology Size & Shape Exploration (E-M3-4C):** Prototype 3 SE sizes (`3x3, 5x5, 7x7`) $\times$ 2 shapes (`rect`, `ellipse`) plus hole filling & small-object removal on Pipeline C dev runs.

---

## 15. Required Tables & Visualizations

1. **Table M3-4.1:** Segmentation Operator Comparison on Dev Set (IoU, Dice, Precision, Recall, Count Error).
2. **Table M3-4.2:** Sample Pipeline C Connected-Component Output Table (Image ID, Defect Count, Defect Pixels, Cell Area %, Experimental Triage Label).
3. **Figure M3-4.1:** Edge Operators Grid (Roberts, Prewitt, Sobel, Laplacian, LoG) + Busbar Suppression Before/After.
4. **Figure M3-4.2:** Morphological Refinement Stages (Raw Adaptive Mask -> Opening -> Closing -> Hole Fill -> Small-Object Removal -> Bounding Box Overlay).

---

## 16. Unit Tests & Acceptance Criteria

- `tests/test_segmentation.py`: Otsu 4x4 hand check & `cv2.threshold` equivalence; Sobel 3x3 hand check & `cv2.Sobel` equivalence; adaptive threshold dark-defect polarity test; Hough busbar synthetic straight-line suppression test.
- `tests/test_morphology.py`: 5x5 erosion/dilation hand check & `cv2`/`skimage` `np.array_equal`; opening/closing across 3 sizes & 2 shapes; hole filling on hollow ring; connected-component count/area/bbox accuracy; decision rule non-certification disclaimer check.

---

## 17. Expected GitHub Branch Names

- `feature/m03-segmentation`
- `feature/m03-morphology-measurement`

---

## 18. Suggested Meaningful Commit Messages

- `feat(segmentation): implement NumPy otsu, sobel, and classical edge detectors`
- `feat(segmentation): add adaptive thresholding and Hough busbar suppression`
- `feat(morphology): implement NumPy erosion, dilation, opening, and closing`
- `feat(morphology): add hole filling, connected components, and triage rule`
- `test(seg-morph): add equivalence and 3x3/5x5 hand-worked unit tests`

---

## 19. Pull Request Checklist

- [ ] Binary masks strictly `uint8` `{0, 1}` with `1` = dark defect foreground.
- [ ] All 4 NumPy ops (`otsu`, `sobel`, `erosion`, `dilation`) pass library equivalence checks.
- [ ] Connected-component area % clearly documents cell-region denominator.
- [ ] Decision rule includes explicit non-certification disclaimer.
- [ ] Lines `<= 95` chars; full docstrings; reviewed by Member 1 & Member 2.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 1 (verifies `pipeline.py` integration, `{0, 1}` mask contract, and decision rule disclaimer).
- **Secondary Reviewer:** Member 2 (verifies `reflect` border handling and noise/speck interaction with morphology).

---

## 21. Report-Section Responsibilities

In Milestone 3, Member 4 drafts technical content and figures for:
- **Section III-D (Segmentation, Busbar Suppression & Morphological Refinement):** Equations, SE comparisons, connected-component metrics, and experimental triage rule definition.

---

## 22. Common Implementation Mistakes

1. **Inverted foreground polarity (`0` vs `1`):** Returning `image > thresh` marks bright silicon as defect! Dark EL defects require `image < thresh` (`1` = defect).
2. **Dilation SE symmetry trap:** For asymmetric SEs, mathematical dilation uses the reflected SE ($\hat{B}$), whereas OpenCV uses an explicit anchor. Keep standard odd symmetric SEs (`rect`, `ellipse`, `cross`) and reflect in `binary_dilation_numpy` to match both math and `cv2.dilate`.
3. **Aggressive Hough line suppression erasing straight cracks:** Short or collinear cracks can align with busbars; enforce minimum line length and orientation tolerances tuned only on `dev_manifest.csv`.
4. **Using total image area without stating denominator:** Always document whether `cell_region_pixels` is full `H * W` or an active-cell mask denominator.

---

## 23. Likely Individual Defense Questions

1. *Own work:* Why does adaptive thresholding outperform global Otsu on EL images with uneven cell illumination?
2. *Own work:* How do you distinguish an interrupted conductive busbar or finger grid from an irregular micro-crack using classical DIP?
3. *Own work:* What is the difference between `Opening -> Closing` and `Closing -> Opening`, and which order prevents small noise specks from being merged into false cracks?
4. *Full pipeline:* Explain why Pipeline C measures defect area percentage and bounding boxes and why our decision rule cannot certify electrical efficiency or module safety.

---

## 24. Definition of Done

- [ ] Gate 2 verified passed prior to M3 work.
- [ ] `src/segmentation.py` and `src/morphology.py` complete with all required classical operators and 4 pure NumPy ops.
- [ ] Equivalence checks and hand-worked unit tests pass.
- [ ] Dev-set segmentation/morphology experiments logged in `experiments/experiment_log.csv`.
- [ ] PRs reviewed and approved by Member 1 & Member 2 and merged to `main`.
