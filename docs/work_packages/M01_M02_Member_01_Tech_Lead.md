# Work Package — Phase 1 (Milestones 1 & 2): Member 1 — Tech Lead, Integration & Metrics

> **Document Status:** Active Phase 1 Specification (Milestones 1 & 2)  
> **Target Tags:** `m1-topic-settled` (Week 9), `m2-baselines-ready` (Week 10)  
> **Project:** SolarEye — Explainable PV Defect Detection & Quantification using Classical DIP  
> **Course:** CSE281 Digital Image Processing (Alamein International University)

---

## Milestone Quick Navigation (M1 vs M2)

| Dimension | Milestone 1 (Topic Settled — Week 9) | Milestone 2 (Baselines Ready — Week 10) |
| :--- | :--- | :--- |
| **Primary Goal** | Lock problem statement, repo skeleton, config contracts, traceability, and GitHub workflow | Implement & verify `src/metrics.py`, experiment logger, Baseline 0/1 pipeline runners, and review M2 PRs |
| **Key Files** | `README.md`, `requirements.txt`, `.gitignore`, `configs/*.yaml`, `src/config.py`, `experiments/experiment_log.csv` | `src/metrics.py`, `src/pipeline.py` (Baseline 0/1 runners), `src/evaluate.py` (summary helper), `tests/test_metrics.py` |
| **Branches** | `feature/m01-repo-setup` | `feature/m02-metrics-and-baselines` |
| **Reviewer** | Member 2 (Peer review of Tech Lead PR) | Member 4 (Peer review of Tech Lead PR) |
| **Release Tag** | `m1-topic-settled` | `m2-baselines-ready` |

---

## 0. Quick Action Checklist

### Milestone 1 (Topic Settled — Week 9)
- [ ] Create branch `feature/m01-repo-setup` from `main` (`git checkout -b feature/m01-repo-setup`).
- [ ] Populate `README.md`, `requirements.txt` (classical DIP only), `.gitignore`, and `LICENSE`.
- [ ] Implement `src/config.py` and baseline YAML configs (`configs/dataset.yaml`, `baseline_0.yaml`, `baseline_1.yaml`).
- [ ] Initialize 16-column `experiments/experiment_log.csv` header and run `pytest tests/test_contracts.py -v` (or `python -m unittest discover -s tests -v`).
- [ ] Open PR reviewed by **Member 2**, merge to `main`, and push tag `m1-topic-settled` after all M1 PRs land.

### Milestone 2 (Baselines Ready — Week 10)
- [ ] Create branch `feature/m02-metrics-and-baselines` from `main`.
- [ ] Implement pure-NumPy metrics in `src/metrics.py` (`MSE`, `PSNR`, `IoU`, `Dice`, `Precision/Recall`, `AreaError`, `CountError`) with empty-mask and `MSE=0` guards.
- [ ] Implement `run_baseline_0` and `run_baseline_1` in `src/pipeline.py` and logger helper in `src/evaluate.py`.
- [ ] Complete `tests/test_metrics.py` (Hand Examples A & B + equivalence checks) and pass `pytest tests/test_contracts.py tests/test_metrics.py -v`.
- [ ] Coordinate dev-set Baseline 0 & 1 runs, log rows in `experiments/experiment_log.csv`, review M2 PRs, get PR approved by **Member 4**, and push tag `m2-baselines-ready`.

---

## 1. Member Identity & Role

- **Member ID:** Member 1
- **Primary Title:** Tech Lead, System Integration, Configuration & Quantitative Metrics
- **Scope in Phase 1 (M1 & M2):**
  - Establish the canonical repository structure, environment dependencies (`requirements.txt`), configuration system (`src/config.py`, `configs/*.yaml`), and GitHub collaboration workflow (`main` + feature branches, PR templates, CI checks).
  - Formulate the scientific research question and map every official CSE281 requirement to owners and files.
  - Implement and rigorously test all quantitative evaluation metrics in `src/metrics.py` (`compute_mse`, `compute_psnr`, `compute_iou`, `compute_dice`, `compute_precision_recall`, `compute_area_error`, `compute_count_error`) with explicit edge-case handling.
  - Provide the experiment logging utility (`experiments/experiment_log.csv`), coordinate Baseline 0 and Baseline 1 end-to-end execution with Member 4, and act as primary PR reviewer/integrator (while ensuring your own PRs are peer-reviewed by another member).
- **Future-Phase Continuity (M3/M4 Preview — Do Not Implement Yet):** You will implement NumPy frequency masks (`src/frequency_masks.py`), integrate Pipelines A/B/C (`src/pipeline.py`, `src/run_pipeline.py`), freeze M4 configs, and coordinate the Streamlit demo and final `v1.0` tag.

---

## 2. Milestone Objectives

### Milestone 1 (Topic Settled — Week 9)
1. Formulate SolarEye's classical DIP problem statement: automated, explainable detection and quantification of electroluminescence (EL) photovoltaic cell defects (micro-cracks, black spots, interrupted busbars) strictly without machine learning or deep learning.
2. Create the clean repository skeleton, `.gitignore`, `LICENSE` (MIT code license, explicitly noting dataset CC BY 4.0 license), `README.md`, and pinned `requirements.txt` compatible with Google Colab CPU (Python 3.10–3.13).
3. Implement `src/config.py` and baseline YAML config files (`configs/dataset.yaml`, `configs/baseline_0.yaml`, `configs/baseline_1.yaml`) enforcing canonical contracts (`seed=42`, `uint8` grayscale, `{0,1}` mask with dark-defect polarity).
4. Initialize `experiments/experiment_log.csv` with the canonical 16-column header and verify GitHub branch protection / PR templates / Issue tracking.

### Milestone 2 (Baselines Ready — Week 10)
1. Implement all 7 metric functions in `src/metrics.py` using pure NumPy (plus connected-component count helper) with zero silent NaNs on edge cases (`MSE == 0`, empty ground truth, empty prediction, both empty).
2. Validate `src/metrics.py` against hand-worked `3x3` and `4x4` numerical examples and library references (`sklearn.metrics` / `skimage.metrics` if available, or exact analytical reference assertions) in `tests/test_metrics.py`.
3. Implement `run_baseline_0` and `run_baseline_1` orchestration hooks in `src/pipeline.py` (calling Member 4's `src/segmentation.py` and `src/morphology.py`) and an append-only experiment logger utility.
4. Coordinate Baseline 0 and Baseline 1 evaluation on the **dev split only** (`data/splits/dev_manifest.csv`), record baseline rows in `experiments/experiment_log.csv`, review M2 PRs from Members 2, 3, and 4, and tag `m2-baselines-ready`.

---

## 3. Official Specification References (Pages 1–11)

| Spec Page | Section / Topic | Relevance to Member 1 (M1 & M2) |
| :--- | :--- | :--- |
| **Page 1** | Project Overview, Team Size (5–6 noted vs 4-member consolidation pending approval), Classical DIP Only | Define 4-member ownership preserving 100% of required work packages; enforce zero ML/DL rule in `README.md` and PR reviews. |
| **Page 2** | Problem Formulation & Dataset Justification | Lead M1 problem formulation: EL defect segmentation & quantification, why classical DIP is interpretable for PV inspection. |
| **Page 3** | Dataset Splitting & Reproducibility (`seed=42`) | Enforce split contract and seed config in `configs/dataset.yaml` and `src/config.py`. |
| **Page 6** | Baseline Setup, Quantitative Metrics (MSE, PSNR, IoU, Dice, Area/Count Error), Runtime `<10 min` CPU | Implement `src/metrics.py` and Baseline 0/1 pipeline runners with stage timing measurement. |
| **Page 7** | Code Quality (`<=95` chars/line, docstrings, no hardcoded paths) & GitHub Workflow | Enforce style rules via CI/templates, manage feature branches, merge policy, and peer review of Tech Lead PRs. |
| **Page 8** | Deliverables, Milestones, Experiment Logging & Config Management | Maintain `experiments/experiment_log.csv` (16-column schema) and YAML configs. |
| **Page 9** | Technical Report Structure (8–10 pages IEEE PDF) | Own Abstract, Introduction, System Architecture, Deployment/Conclusions outline in `report/report_outline.md`. |
| **Page 11** | Grading Rubric (9 criteria + 5% bonus) | Track rubric compliance across M1 and M2 gates before tagging. |

---

## 4. Prerequisites & Dependencies

### Milestone 1 (Week 9)
- Git installed locally with configured `user.name` and `user.email` matching GitHub account.
- Python 3.10–3.13 virtual environment or Google Colab CPU environment with `numpy`, `pyyaml`, `pandas`, `matplotlib`, `pytest`.
- Agreement with Members 2, 3, and 4 on `docs/INTEGRATION_CONTRACT.md` (specifically dark-defect polarity `mask=1`, `uint8` `{0,1}`, `seed=42`, and `BGR->RGB` convention).

### Milestone 2 (Week 10)
- **M1 Gate (`m1-topic-settled`) passed:** `src/config.py`, `configs/`, and `experiments/experiment_log.csv` merged on `main`.
- **From Member 2:** `src/data.py` (`load_image`, `load_mask`) and `data/splits/dev_manifest.csv` merged so Baseline 0/1 runners can load dev images and masks.
- **From Member 4:** `src/segmentation.py` (`global_threshold`, `otsu_threshold_numpy` / `otsu_threshold_cv2`) and `src/morphology.py` (`morph_opening`, `connected_component_stats`) ready for `src/pipeline.py` integration.

---

## 5. Detailed Implementation Tasks

### Milestone 1 (Topic Settled — Week 9)
1. **Repository & Environment Setup:**
   - Verify directory layout: `configs/`, `data/splits/`, `docs/`, `experiments/results/`, `experiments/figures/`, `notebooks/`, `report/`, `src/`, `tests/`, `app/`, `.github/`.
   - Populate `requirements.txt` with pinned classical DIP packages (`numpy`, `scipy`, `opencv-python-headless` or `opencv-python`, `scikit-image`, `matplotlib`, `pandas`, `pillow`, `pyyaml`, `pytest`, `streamlit`). Never include `torch`, `tensorflow`, `keras`, `ultralytics`, `timm`, or `transformers`.
   - Write `README.md` clearly marking `Status: Milestone 1/2 Skeleton`, research question, classical-DIP-only rule, setup commands, and TBD results table.
2. **Configuration System (`src/config.py` & `configs/*.yaml`):**
   - Implement `@dataclass` definitions for `DatasetConfig`, `BaselineConfig`, and `ExperimentConfig` using `pathlib.Path` relative to project root (never hardcoded `C:\Users\...` paths).
   - Implement `load_config(path: str | Path) -> dict` supporting YAML loading with validation of `random_seed == 42`, `dark_defects == True`, and `mask_values == [0, 1]`.
   - Create `configs/dataset.yaml`, `configs/baseline_0.yaml` (`threshold: 127`, `dark_defects: true`), and `configs/baseline_1.yaml` (`method: otsu`, `opening_ksize: 3`, `opening_shape: rect`, `dark_defects: true`).
3. **Experiment Log Schema (`experiments/experiment_log.csv`):**
   - Create `experiments/experiment_log.csv` containing the exact 16-column header:
     `run_id,date,author,pipeline,stage,method,parameters,random_seed,processing_time_s,dataset_split,metric_name,metric_value,secondary_metrics,config_file,git_commit,notes`
4. **GitHub Workflow & Templates:**
   - Verify `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/milestone_task.md`, and `.github/workflows/ci.yml` (enforcing line length `<= 95` characters and running `pytest`).

### Milestone 2 (Baselines Ready — Week 10)
1. **Implement `src/metrics.py` (Core Deliverable):**
   - Write clean, vectorized NumPy implementations for:
     - `compute_mse(ref, target)`
     - `compute_psnr(ref, target, max_val=255.0)`
     - `compute_iou(pred_mask, gt_mask)`
     - `compute_dice(pred_mask, gt_mask)`
     - `compute_precision_recall(pred_mask, gt_mask)`
     - `compute_area_error(pred_mask, gt_mask)`
     - `compute_count_error(pred_mask, gt_mask)`
   - Add strict input validation: check matching shapes, cast images to `np.float64` before subtracting (preventing `uint8` wraparound!), and validate binary masks contain only `{0, 1}` (or raise `ValueError` with a helpful message if `{0, 255}` is accidentally passed).
2. **Implement Experiment Logger Helper (`log_experiment` in `src/evaluate.py` or `src/config.py`):**
   - Append validated rows to `experiments/experiment_log.csv` capturing `git_commit` (`git rev-parse --short HEAD`), ISO date, `random_seed=42`, `processing_time_s`, primary metric, and JSON-serialized `secondary_metrics`.
3. **Implement Baseline Pipeline Runners (`src/pipeline.py`):**
   - `run_baseline_0(image, threshold=127, dark_defects=True)`: calls Member 4's `global_threshold(image, threshold=127, dark_defects=True)`, times execution with `time.perf_counter()`, and returns standardized output dict `{"mask": mask, "stages": {"raw": image, "binary": mask}, "runtime_s": elapsed, "metadata": {"threshold": 127, "dark_defects": True}}`.
   - `run_baseline_1(image, opening_size=3, dark_defects=True)`: calls Member 4's `otsu_threshold_numpy` (or `otsu_threshold_cv2`) followed by **exactly one** `morph_opening(binary, ksize=3, shape="rect")`, times execution, and returns standardized dict with intermediate stages (`raw`, `otsu_binary`, `opened_mask`).
4. **Unit Testing & Baseline Integration Run:**
   - Complete `tests/test_metrics.py` testing all 7 metrics against your hand-worked `3x3` / `4x4` examples, edge cases, and `skimage.metrics` / `cv2.PSNR` equivalence.
   - Coordinate with Member 4 to execute Baseline 0 and Baseline 1 across `data/splits/dev_manifest.csv`, log summary metrics in `experiments/experiment_log.csv`, review all M2 PRs, and create tag `m2-baselines-ready`.

---

## 6. Files to Create / Modify

### Milestone 1 (Week 9)
- `README.md` (create/verify)
- `requirements.txt` (create/verify)
- `.gitignore` (create/verify)
- `LICENSE` (create/verify)
- `src/__init__.py` (create)
- `src/config.py` (implement config loader & dataclasses)
- `configs/dataset.yaml` (create)
- `configs/baseline_0.yaml` (create)
- `configs/baseline_1.yaml` (create)
- `experiments/experiment_log.csv` (initialize header)

### Milestone 2 (Week 10)
- `src/metrics.py` (full implementation of all 7 metric functions)
- `src/pipeline.py` (implement `run_baseline_0` and `run_baseline_1`; keep `run_pipeline_a/b/c` as M3 stubs)
- `src/evaluate.py` (implement `log_experiment` & dev-set metric aggregation helper)
- `tests/test_metrics.py` (full unit test suite for all metrics + edge cases + equivalence checks)
- `experiments/experiment_log.csv` (append Baseline 0 and Baseline 1 dev-set log rows)

---

## 7. Proposed Function Signatures

```python
# src/config.py (Milestone 1)
def get_project_root() -> Path: ...
def load_config(config_path: str | Path) -> dict[str, Any]: ...

# src/metrics.py (Milestone 2)
def compute_mse(ref: np.ndarray, target: np.ndarray) -> float: ...
def compute_psnr(
    ref: np.ndarray,
    target: np.ndarray,
    max_val: float = 255.0,
) -> float: ...
def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float: ...
def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float: ...
def compute_precision_recall(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[float, float]: ...
def compute_area_error(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float: ...
def compute_count_error(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    connectivity: int = 8,
) -> int: ...

# src/pipeline.py (Milestone 2 Baselines)
def run_baseline_0(
    image: np.ndarray,
    threshold: int = 127,
    dark_defects: bool = True,
) -> dict[str, Any]: ...
def run_baseline_1(
    image: np.ndarray,
    opening_size: int = 3,
    dark_defects: bool = True,
) -> dict[str, Any]: ...
```

---

## 8. Input / Output Contracts

1. **Image inputs (`compute_mse`, `compute_psnr`):**
   - `ref`, `target`: `np.ndarray`, identical shape `(H, W)` or `(H, W, C)`, `uint8` in `[0, 255]` (or float castable to `float64`). Raise `ValueError` on shape mismatch.
   - Return: Python `float`. When `MSE == 0.0`, `compute_psnr` returns `float("inf")` (documented explicitly; never divide by zero).
2. **Mask inputs (`compute_iou`, `compute_dice`, `compute_precision_recall`, `compute_area_error`, `compute_count_error`):**
   - `pred_mask`, `gt_mask`: `np.ndarray`, identical 2D shape `(H, W)`, `dtype=np.uint8`, strictly containing values in `{0, 1}` where `1 = dark defect foreground`, `0 = background`.
   - Raise `ValueError` if shape != 2D, shapes mismatch, or `set(np.unique(mask)) - {0, 1}` is non-empty (catches `{0, 255}` mistakes immediately).
   - Edge cases:
     - `IoU` and `Dice`: If `|A| + |B| == 0` (both empty masks, i.e., healthy cell predicted cleanly), return `1.0`. If one is empty and the other is non-empty (`|A \cup B| > 0`, `|A \cap B| == 0`), return `0.0`.
     - `Precision / Recall`: If `TP + FP == 0` and `TP + FN == 0`, return `(1.0, 1.0)`. If `TP + FP == 0` (no predicted defect) while `FN > 0`, precision is `0.0` (or `1.0`? Define explicitly as `0.0` when `GT > 0` to penalize missed defects consistently, and document it in docstring!). If `TP + FN == 0` (healthy GT) while `FP > 0`, recall is `0.0` and precision is `0.0`.
     - `Area Error`: Relative percentage error or signed/absolute pixel-ratio error: define explicitly as `abs(A_pred - A_gt) / A_gt` when `A_gt > 0` (or `0.0` if both `0`, `1.0` if `A_gt == 0` and `A_pred > 0`), OR percentage-point difference `abs(area_pct_pred - area_pct_gt)`. State the chosen formula clearly in docstring and report!
     - `Count Error`: `abs(N_pred - N_gt)` (int) using 8-connectivity connected components on `{0,1}` mask (excluding background label `0`).
3. **Baseline Runner Output Dict (`run_baseline_0`, `run_baseline_1`):**
   - Keys: `"mask"` (`np.ndarray`, `uint8` `{0,1}`), `"stages"` (`dict[str, np.ndarray]`), `"runtime_s"` (`float`), `"metadata"` (`dict[str, Any]`).

---

## 9. Mathematical Background

Let reference image $I$ and processed/noisy image $\hat{I}$ have dimensions $H \times W$ and maximum intensity $L - 1 = 255$:

1. **Mean Squared Error (MSE):**
   $$\text{MSE}(I, \hat{I}) = \frac{1}{HW} \sum_{r=0}^{H-1} \sum_{c=0}^{W-1} \left(I(r,c) - \hat{I}(r,c)\right)^2$$
2. **Peak Signal-to-Noise Ratio (PSNR, dB):**
   $$\text{PSNR}(I, \hat{I}) = \begin{cases} +\infty, & \text{if } \text{MSE} = 0 \\ 10 \log_{10}\left(\dfrac{255^2}{\text{MSE}(I, \hat{I})}\right), & \text{if } \text{MSE} > 0 \end{cases}$$
3. **Confusion Matrix Counts for Binary Masks ($P = \text{pred}$, $G = \text{gt} \in \{0,1\}^{H \times W}$):**
   $$\text{TP} = \sum P \cdot G, \quad \text{FP} = \sum P \cdot (1 - G), \quad \text{FN} = \sum (1 - P) \cdot G$$
4. **Intersection over Union (IoU / Jaccard Index):**
   $$\text{IoU}(P, G) = \frac{|P \cap G|}{|P \cup G|} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}$$
5. **Dice Similarity Coefficient (F1 Score):**
   $$\text{Dice}(P, G) = \frac{2 |P \cap G|}{|P| + |G|} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$$
6. **Precision & Recall:**
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
7. **Defect Area Error & Count Error:**
   Let $A_P = \sum P$, $A_G = \sum G$ (defect pixel counts), and $N_P, N_G$ be the number of 8-connected foreground components in $P$ and $G$:
   $$\text{AreaError}_{\text{abs\_pct}}(P, G) = \frac{|A_P - A_G|}{HW} \times 100\%, \qquad \text{RelAreaError}(P, G) = \frac{|A_P - A_G|}{\max(A_G, 1)}$$
   $$\text{CountError}(P, G) = |N_P - N_G|$$
   *(Use `RelAreaError` when $A_G > 0$, or `AreaError_abs_pct` in percentage points of image/cell area; document whichever canonical metric is returned by `compute_area_error` and keep the other in `secondary_metrics`.)*

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for src/metrics.py (Member 1 writes the actual code)

def _validate_binary_mask(mask, name):
    # 1. Verify mask is a 2D numpy ndarray
    # 2. Check unique values are subset of {0, 1}
    #    (Hint: np.isin(mask, [0, 1]).all())
    # 3. Return mask.astype(bool) for safe logical ops

def compute_mse(ref, target):
    # 1. Verify ref.shape == target.shape
    # 2. Cast BOTH arrays to np.float64 BEFORE subtraction!
    #    diff = ref.astype(np.float64) - target.astype(np.float64)
    # 3. Return float(np.mean(diff ** 2))

def compute_psnr(ref, target, max_val=255.0):
    # 1. mse = compute_mse(ref, target)
    # 2. If mse == 0.0: return float("inf")
    # 3. Return float(10.0 * np.log10((max_val ** 2) / mse))

def compute_iou(pred_mask, gt_mask):
    # 1. pred_b = _validate_binary_mask(pred_mask, "pred_mask")
    #    gt_b = _validate_binary_mask(gt_mask, "gt_mask")
    # 2. Verify pred_b.shape == gt_b.shape
    # 3. intersection = np.logical_and(pred_b, gt_b).sum()
    #    union = np.logical_or(pred_b, gt_b).sum()
    # 4. If union == 0: return 1.0  # both empty
    # 5. Return float(intersection / union)

def compute_count_error(pred_mask, gt_mask, connectivity=8):
    # 1. Validate binary masks as uint8 {0, 1}
    # 2. Count connected components on foreground (1s):
    #    Using cv2.connectedComponents(mask, connectivity=connectivity) -> num_labels - 1
    #    OR scipy.ndimage.label(mask, structure=np.ones((3,3))) -> num_features
    # 3. Return int(abs(n_pred - n_gt))
```

---

## 11. NumPy Implementation Requirements

- **Milestone 2 Requirement:** Implement all core pixel-wise metrics (`compute_mse`, `compute_psnr`, `compute_iou`, `compute_dice`, `compute_precision_recall`, `compute_area_error`) using **100% pure NumPy** (`np.float64`, `np.logical_and`, `np.logical_or`, `np.sum`, `np.mean`, `np.log10`) without delegating to `sklearn.metrics` or `skimage.metrics` inside `src/metrics.py`.
- **Milestone 3 Bridge (Know Now, Implement in M3):** Member 1 satisfies the official "2+ non-trivial NumPy DIP operations" rule in Milestone 3 via `src/frequency_masks.py` (`ideal_frequency_mask` and `butterworth_frequency_mask` using `np.meshgrid` / centered distance $D(u,v)$). In M1/M2, implementing `src/metrics.py` in pure NumPy establishes numerical hygiene (no `uint8` subtraction underflow, exact floating-point precision).

---

## 12. Library Equivalence Checks

In `tests/test_metrics.py`, verify your pure NumPy metric implementations against independent library functions:
1. **`compute_mse` vs `skimage.metrics.mean_squared_error`:**
   `abs(compute_mse(ref, tgt) - mean_squared_error(ref, tgt)) < 1e-9`
2. **`compute_psnr` vs `cv2.PSNR` and `skimage.metrics.peak_signal_noise_ratio`:**
   `abs(compute_psnr(ref, tgt) - cv2.PSNR(ref, tgt)) < 1e-6`
   *(Note: if `cv2` is absent in a headless environment, guard optional import with `pytest.importorskip("cv2")` or fallback to analytical formula assertion.)*
3. **`compute_iou` vs `sklearn.metrics.jaccard_score` (flattened):**
   `abs(compute_iou(pred, gt) - jaccard_score(gt.ravel(), pred.ravel(), zero_division=1)) < 1e-9`
4. **`compute_count_error`:** Verify `cv2.connectedComponents(..., connectivity=8)` and `scipy.ndimage.label(..., structure=np.ones((3,3)))` produce identical component counts (`np.array_equal` / exact `int` equality) on diagonal-touching `3x3` test patches.

---

## 13. Hand-Calculation Examples

### Hand Example A: `3x3` MSE & PSNR
Let `ref` and `target` (`uint8`) be:
$$I = \begin{bmatrix} 100 & 120 & 140 \\ 110 & 130 & 150 \\ 120 & 140 & 160 \end{bmatrix}, \qquad \hat{I} = \begin{bmatrix} 102 & 120 & 137 \\ 110 & 134 & 150 \\ 119 & 140 & 162 \end{bmatrix}$$
1. Signed differences $(I - \hat{I})$:
   $$\begin{bmatrix} -2 & 0 & +3 \\ 0 & -4 & 0 \\ +1 & 0 & -2 \end{bmatrix}$$
2. Squared differences:
   $$(-2)^2 + 0^2 + 3^2 + 0^2 + (-4)^2 + 0^2 + 1^2 + 0^2 + (-2)^2 = 4 + 9 + 16 + 1 + 4 = 34$$
3. Total pixels $HW = 3 \times 3 = 9$:
   $$\text{MSE} = \frac{34}{9} \approx 3.777778$$
4. PSNR ($L - 1 = 255$, $255^2 = 65025$):
   $$\text{PSNR} = 10 \log_{10}\left(\frac{65025}{34 / 9}\right) = 10 \log_{10}(17212.5) \approx 42.3584\text{ dB}$$

### Hand Example B: `4x4` IoU, Dice, Precision, Recall, Area Error & Count Error
Let `gt_mask` ($G$) and `pred_mask` ($P$) be `uint8` `{0, 1}`:
$$G = \begin{bmatrix} 1 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 1 \end{bmatrix}, \qquad P = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 1 & 0 \end{bmatrix}$$
1. Pixel totals:
   - $|G| = 6$ pixels (top-left L-shape of 3 pixels; bottom-right L-shape of 3 pixels -> $N_G = 2$ components under 8-connectivity).
   - $|P| = 5$ pixels (top-row bar of 3 pixels; bottom-right L-shape of 3? Wait: `(2,2),(2,3),(3,2)` = 3 pixels -> total $|P| = 6$? Count carefully: row 0 has 3 ones, row 1 has 0, row 2 has 2 ones, row 3 has 1 one -> $|P| = 3 + 0 + 2 + 1 = 6$, and $N_P = 2$ components!).
2. Overlap counts:
   - $\text{TP}$ (both 1): `(0,0), (0,1), (2,3), (3,2)` = **4** pixels.
   - $\text{FP}$ ($P=1, G=0$): `(0,2), (2,2)` = **2** pixels.
   - $\text{FN}$ ($P=0, G=1$): `(1,0), (3,3)` = **2** pixels.
   - Union $|P \cup G| = \text{TP} + \text{FP} + \text{FN} = 4 + 2 + 2 = 8$.
3. Exact Metrics:
   - $\text{IoU} = 4 / 8 = 0.5000$
   - $\text{Dice} = (2 \times 4) / (6 + 6) = 8 / 12 \approx 0.6667$
   - $\text{Precision} = 4 / (4 + 2) = 4 / 6 \approx 0.6667$
   - $\text{Recall} = 4 / (4 + 2) = 4 / 6 \approx 0.6667$
   - $\text{Area Error (abs pixels)} = |6 - 6| = 0$, $\text{RelAreaError} = 0 / 6 = 0.0$
   - $\text{Count Error} = |2 - 2| = 0$

*(Put both Hand Example A and Hand Example B directly into `tests/test_metrics.py`!)*

---

## 14. Required Experiments

### Milestone 1 (Week 9)
- No image experiments yet; run **contract dry-run check**: verify `src/config.py` loads `configs/baseline_0.yaml` and `configs/baseline_1.yaml`, confirms `seed == 42`, and writes/reads a dummy test row in a temporary CSV buffer matching the 16-column schema.

### Milestone 2 (Week 10)
- **Baseline Integration Experiment (Dev Set Only):**
  - Coordinate with Member 4 to run `run_baseline_0` (raw grayscale `< 127`, zero tuning) and `run_baseline_1` (Otsu on dark-defect polarity + single `3x3` rect opening) over every image in `data/splits/dev_manifest.csv` (never touch `test_manifest.csv`!).
  - Compute mean, median, std, min, max of `IoU`, `Dice`, `Precision`, `Recall`, `AreaError`, `CountError`, and per-image `runtime_s`.
  - Log both baseline runs into `experiments/experiment_log.csv` with `dataset_split="dev"`, `random_seed=42`, and exact Git commit SHA.

---

## 15. Required Tables & Visualizations

### Milestone 1 (Week 9)
1. **Requirements Traceability Table** (in `docs/REQUIREMENTS_TRACEABILITY_MATRIX.md` / `README.md` link): mapping M1–M4 specs to owners and deliverables.
2. **Repository & Config Contract Summary Table**: listing module owners, dtypes, and mask polarity (`1 = dark defect`).

### Milestone 2 (Week 10)
1. **Baseline Benchmark Table (Dev Set):**
   Columns: `Method | Threshold Rule | Post-Processing | Mean IoU (±std) | Mean Dice (±std) | Precision | Recall | Mean Area Err | Mean Count Err | Mean Time (ms/img)`.
2. **Metric Validation & Edge-Case Verification Table:** showing hand-calculated vs computed values for Hand Examples A & B plus all edge cases (`MSE=0`, both empty, pred empty, GT empty).

---

## 16. Unit Tests & Acceptance Criteria

Run locally and in CI before opening PR:
```bash
# 1. Line-length check (<= 95 chars)
python -c "import pathlib, sys; bad=[(str(p),i+1,len(l)) for p in pathlib.Path('src').rglob('*.py') for i,l in enumerate(p.read_text().splitlines()) if len(l)>95]; print(bad); sys.exit(1 if bad else 0)"

# 2. Run metric & contract unit tests
pytest tests/test_contracts.py tests/test_metrics.py -v
```

**Mandatory Test Cases in `tests/test_metrics.py`:**
1. `test_hand_example_mse_psnr`: asserts `MSE == pytest.approx(34/9)` and `PSNR == pytest.approx(42.3584, abs=1e-3)`.
2. `test_psnr_identical_images_returns_inf`: asserts `compute_psnr(img, img) == float("inf")`.
3. `test_uint8_underflow_prevention`: verifies `compute_mse(np.array([[10]], dtype=np.uint8), np.array([[20]], dtype=np.uint8)) == 100.0` (catches `10 - 20 = 246` `uint8` wraparound bug!).
4. `test_hand_example_segmentation_metrics`: asserts `IoU == 0.5`, `Dice == pytest.approx(2/3)`, `Precision == pytest.approx(2/3)`, `Recall == pytest.approx(2/3)`, `CountError == 0`.
5. `test_mask_edge_cases`: tests both-empty (`IoU == 1.0`, `Dice == 1.0`), pred-empty (`IoU == 0.0`), gt-empty (`IoU == 0.0`).
6. `test_invalid_mask_values_raises`: passing `{0, 255}` mask raises `ValueError`.
7. `test_library_equivalence_psnr_iou`: compares `src/metrics.py` against `cv2.PSNR` / `skimage.metrics` / `sklearn.metrics` where installed.

---

## 17. Expected GitHub Branch Names & Exact Git Commands

- **Milestone 1 Branch:** `feature/m01-repo-setup`
- **Milestone 2 Branch:** `feature/m02-metrics-and-baselines`

```bash
# Milestone 1 workflow
git checkout main
git pull origin main
git checkout -b feature/m01-repo-setup
# ... edit README.md, requirements.txt, configs/, src/config.py, experiments/experiment_log.csv ...
git add README.md requirements.txt .gitignore LICENSE configs/ src/config.py experiments/experiment_log.csv
git commit -m "feat(m01): initialize SolarEye repo skeleton, config contracts, and experiment log"
git push -u origin feature/m01-repo-setup

# After peer PR review & merge of all M1 PRs:
git checkout main
git pull origin main
git tag -a m1-topic-settled -m "Milestone 1: Topic settled, contracts and repo skeleton merged"
git push origin m1-topic-settled

# Milestone 2 workflow
git checkout -b feature/m02-metrics-and-baselines
# ... implement src/metrics.py, src/pipeline.py (baselines), src/evaluate.py, tests/test_metrics.py ...
pytest tests/test_contracts.py tests/test_metrics.py -v
git add src/metrics.py src/pipeline.py src/evaluate.py tests/test_metrics.py
git commit -m "feat(m02): implement pure-NumPy metrics, edge-case guards, and baseline runners"
git push -u origin feature/m02-metrics-and-baselines
```

---

## 18. Suggested Meaningful Commit Messages

- **M1:**
  - `chore(m01): add pinned classical-DIP requirements.txt and MIT/CC-BY-4.0 README`
  - `feat(m01): add src/config.py YAML loader and baseline/dataset config schemas`
  - `chore(m01): initialize 16-column experiments/experiment_log.csv`
- **M2:**
  - `feat(m02): implement pure-NumPy MSE, PSNR, IoU, Dice, precision/recall, area and count metrics`
  - `test(m02): add hand-worked 3x3/4x4 metric tests and uint8 wraparound regression test`
  - `feat(m02): add run_baseline_0 and run_baseline_1 integration wrappers in src/pipeline.py`
  - `exp(m02): log dev-set Baseline 0 and Baseline 1 metrics in experiment_log.csv`

---

## 19. Pull Request Checklist

- [ ] Line length `<= 95` characters across every modified `.py` file.
- [ ] All modules and public functions include docstrings with argument types, return types, and contracts.
- [ ] Zero ML/DL imports (`torch`, `tensorflow`, `sklearn` classifiers, etc.).
- [ ] Zero hardcoded local paths (`pathlib.Path` relative to repo root only).
- [ ] `pytest tests/test_contracts.py tests/test_metrics.py -v` passes 100% locally.
- [ ] Hand-worked calculations in `tests/test_metrics.py` match Section 13 values.
- [ ] No `test_manifest.csv` data accessed or logged during M2.
- [ ] Assigned to a **different team member** for review (never self-merge!).

---

## 20. Reviewer Assignment

- **Milestone 1 PR (`feature/m01-repo-setup`):** Reviewed by **Member 2** (verifies data/config contracts and Python 3.10–3.13 environment compatibility).
- **Milestone 2 PR (`feature/m02-metrics-and-baselines`):** Reviewed by **Member 4** (verifies mask `{0,1}` polarity, connected-component count parity, and Baseline 0/1 integration hooks).
- **Member 1 Reviewing Others:** You review M1 and M2 PRs from Members 2, 3, and 4 for contract compliance, line length, and merge order (`M2 data` -> `M1 metrics` -> `M3 analysis` -> `M4 baselines`).

---

## 21. Report-Section Responsibilities

In the final 8–10 page IEEE Technical Report (`report/report_outline.md`), Member 1 owns:
- **Title, Abstract & Section I (Introduction):** PV EL defect problem motivation, explainable classical DIP rationale, key results summary.
- **Section II / III (System Architecture & Integration Contract):** Pipeline diagram, data contracts (`uint8`, `{0,1}` polarity), reproducibility framework (`seed=42`, YAML configs, `experiment_log.csv`).
- **Evaluation Metrics Subsection:** Exact mathematical definitions of MSE, PSNR, IoU, Dice, Area Error, Count Error and edge-case rules.
- **Deployment / Demo & Conclusion + Team Contributions Table.** *(Draft the Problem Statement, Architecture, and Metrics equations during M1/M2 so M4 writing is light.)*

---

## 22. Common Implementation Mistakes

1. **`uint8` Subtraction Underflow in MSE:** Computing `(ref - target) ** 2` directly on `uint8` arrays wraps `10 - 20` to `246`, giving `MSE = 60516` instead of `100`! Always cast to `np.float64` first.
2. **Evaluating `{0, 255}` Masks Instead of `{0, 1}`:** Multiplying `{0, 255}` masks overflows `uint8` and breaks `sum(P)` and `IoU`. Enforce `_validate_binary_mask` checking `set <= {0, 1}`.
3. **Division by Zero on Healthy Cells (`MSE=0` or Empty Masks):** Empty ground truth + empty prediction must return `IoU = 1.0`, not `NaN` or `ZeroDivisionError`.
4. **Inconsistent Connectivity in `compute_count_error`:** Using 4-connectivity in one place and 8-connectivity in another splits diagonal micro-cracks into multiple components. Lock `connectivity=8` across `metrics.py` and `morphology.py`.
5. **Self-Merging Tech Lead PRs:** Even as Tech Lead, never bypass peer review—Member 2 (M1) or Member 4 (M2) must approve your PR before merge.

---

## 23. Likely Individual Defense Questions (Own Work + Full Pipeline)

1. **Own Work:** *"Why did `compute_mse` have to cast `uint8` arrays to `float64` before subtracting, and what happens to `compute_psnr` when two images are identical?"*
   - *Key points:* `uint8` is unsigned `[0, 255]`, so `10 - 20` wraps modulo 256 to `246`; `MSE=0` makes `255^2 / MSE` undefined, so we explicitly return `+inf`.
2. **Own Work:** *"How do you handle empty masks (a healthy solar cell with zero defect pixels) in `compute_iou` and `compute_area_error`?"*
   - *Key points:* Both empty -> `IoU=1.0, Dice=1.0, AreaError=0.0`. One empty -> `IoU=0.0, Dice=0.0`.
3. **Own Work:** *"Why are `IoU` and `Dice` both tracked, and how can `IoU` look low on thin 1–2 pixel EL micro-cracks even when the defect is localized?"*
   - *Key points:* Thin structures have high perimeter-to-area ratio; a 1-pixel morphological shift sharply drops IoU, which motivates tracking `CountError` and `AreaError` alongside `IoU`/`Dice`.
4. **Full Pipeline:** *"Why is Baseline 0 `raw < 127` and why must Baseline 1 use `dark_defects=True` polarity?"*
   - *Key points:* In PV EL images, damaged/inactive silicon emits fewer photons and appears dark; cracks and black spots have low intensities while healthy silicon is bright.
5. **Full Pipeline:** *"How do you prevent data leakage between Milestone 2 exploration/baselines and Milestone 4 test evaluation?"*
   - *Key points:* Member 2 freezes immutable `dev_manifest.csv` (from MSPS's official `1,000 train` split, or `70/30` fallback on unsplit datasets) and `test_manifest.csv` (MSPS's official `500 test` split, `seed=42`); all M2 baselines, M3 tuning, and M4 ablations run strictly on `dev_manifest.csv` until M4 config freeze.

---

## 24. Definition of Done

### Milestone 1 (Topic Settled — Week 9) DoD
- [ ] `README.md`, `requirements.txt`, `.gitignore`, `LICENSE`, `configs/*.yaml`, `src/config.py`, and `experiments/experiment_log.csv` merged to `main` via peer-reviewed PR (`Member 2` approved).
- [ ] `pytest tests/test_contracts.py` passes with zero errors and all `.py` files pass `<= 95` char line check.
- [ ] All 4 member M1 PRs merged and `m1-topic-settled` tag pushed.

### Milestone 2 (Baselines Ready — Week 10) DoD
- [ ] `src/metrics.py`, `src/pipeline.py` (`run_baseline_0`, `run_baseline_1`), `src/evaluate.py` logger, and `tests/test_metrics.py` merged to `main` via peer-reviewed PR (`Member 4` approved).
- [ ] All hand-worked `3x3` / `4x4` examples, edge cases, and library equivalence checks pass in `pytest tests/test_metrics.py -v`.
- [ ] Baseline 0 and Baseline 1 dev-set results logged in `experiments/experiment_log.csv` (with `test_manifest.csv` untouched).
- [ ] All 4 member M2 PRs merged and `m2-baselines-ready` tag pushed.
