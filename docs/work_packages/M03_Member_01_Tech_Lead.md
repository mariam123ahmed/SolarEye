# Work Package M03 — Member 1: Tech Lead, Integration & Metrics

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 2 Passes)**
> **Phase / Milestone:** Phase 2 — Milestone 3 (Stages Working — Week 12)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 3 complete until Gate 2 (Milestone 2 Baselines Ready) passes and is tagged (`m2-baselines-ready`).
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = official 1,000 train; `test_manifest.csv` = official 500 test, strictly untouched in M3).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 2 (`m2-baselines-ready`) is tagged and `dev_manifest.csv` (official 1,000 MSPS train) is verified.
- [ ] **(Planned — Future Phase)** Branch `feature/m03-frequency-masks` from `main` early Week 12.
- [ ] **(Planned — Future Phase)** Implement pure NumPy `ideal_frequency_mask(...)` and `butterworth_frequency_mask(...)` (+ `gaussian_frequency_mask(...)`) in `src/frequency_masks.py`.
- [ ] **(Planned — Future Phase)** Verify 5x5 hand-worked mask values (`D0=1.5, n=2`) and `lowpass + highpass == 1.0` in `tests/test_frequency_masks.py`.
- [ ] **(Planned — Future Phase)** Run `python -m unittest tests/test_frequency_masks.py -v` and open PR for peer review by **Member 2** (Primary) & **Member 4** (Secondary).
- [ ] **(Planned — Future Phase)** Branch `feature/m03-pipeline-integration` once M2/M3/M4 member modules land on `main`.
- [ ] **(Planned — Future Phase)** Implement `run_pipeline_a`, `run_pipeline_b`, and `run_pipeline_c` in `src/pipeline.py` (strictly separate from Baselines 0 & 1).
- [ ] **(Planned — Future Phase)** Create dev-tuned `configs/pipeline_a.yaml`, `configs/pipeline_b.yaml`, and `configs/pipeline_c.yaml`.
- [ ] **(Planned — Future Phase)** Implement `src/run_pipeline.py` CLI with stage timing (`perf_counter`), test-split guard, and 16-column `experiments/experiment_log.csv` logging.
- [ ] **(Planned — Future Phase)** Verify `python -m unittest discover -s tests -v`, run dev-only benchmark on 1,000 train images, and verify `<= 95` chars/line.
- [ ] **(Planned — Future Phase)** Open integration PR, secure peer approval from **Member 2** & **Member 4**, and prepare Gate 3 tag `m3-stages-working`.

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 1 |
| **Role** | Tech Lead, Pipeline Integration, Frequency Masks & Experiment Logging |
| **Primary Modules (M3)** | `src/frequency_masks.py`, `src/pipeline.py` (Pipelines A, B, C), `src/run_pipeline.py`, `configs/pipeline_{a,b,c}.yaml` |
| **Shared Support Modules** | `src/config.py`, `src/metrics.py`, `experiments/experiment_log.csv` |
| **Peer Reviewers** | Member 2 (Primary — consumes `src/frequency_masks.py`), Member 4 (Secondary — verifies Pipeline C integration) |

---

## 2. Milestone Objectives

Milestone 3 moves SolarEye from raw baselines (Baseline 0 and Baseline 1) to full, modular, config-driven classical DIP pipelines:
1. Implement **at least 2 core NumPy operations** in `src/frequency_masks.py`: `ideal_frequency_mask(...)` and `butterworth_frequency_mask(...)` (plus `gaussian_frequency_mask(...)` for completeness), verified against analytical formulas and a 5x5 hand-worked example.
2. Integrate Member 2 (`restoration.py`, `frequency.py`), Member 3 (`enhancement.py`), and Member 4 (`segmentation.py`, `morphology.py`) into **Pipelines A, B, and C** inside `src/pipeline.py`, keeping them strictly separate from Baselines 0 and 1.
3. Author deterministic configuration files `configs/pipeline_a.yaml`, `configs/pipeline_b.yaml`, and `configs/pipeline_c.yaml` tuned **strictly on `data/splits/dev_manifest.csv`** (zero access to `test_manifest.csv`).
4. Build `src/run_pipeline.py` CLI entry point with stage-by-stage `time.perf_counter()` timing, exact intermediate dtype/range assertions, and standardized 16-column logging to `experiments/experiment_log.csv`.
5. Produce stage-level block diagrams documenting exact intermediate dtypes, value ranges, and spatial shapes across Pipelines A, B, and C.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M3 (Member 1) |
| :--- | :--- | :--- |
| **Page 1** | Course Rules & Classical Constraint | 100% classical DIP only — zero ML/DL/pretrained models in Pipelines A, B, C. |
| **Page 2** | Multi-Stage Pipeline Design | Progression from simple baselines to enhancement, restoration, segmentation, morphology, and measurement. |
| **Page 3** | Engineering & Reproducibility | Modular Python, YAML config-driven runs, `seed=42`, Google Colab CPU `< 10 min` budget awareness. |
| **Page 5** | Frequency Domain Filtering | Ideal, Butterworth, and Gaussian low-pass/high-pass frequency masks parameterized by cutoff $D_0$ and order $n$. |
| **Page 6** | Measurement & Rule Integration | Pipeline C connected-component defect count, area %, bounding boxes, and experimental image-based decision rule (non-certification). |
| **Page 7** | Team Accountability | Member 1 delivers $\ge 2$ NumPy operations (`ideal_frequency_mask`, `butterworth_frequency_mask`) with equivalence checks and hand example. |
| **Page 8** | Evaluation Hygiene | All M3 tuning and dev experiments restricted exclusively to `dev_manifest.csv`; `test_manifest.csv` remains untouched. |
| **Page 11** | Grading Rubric | Integration & Pipeline Architecture (20%), Code Quality & Reproducibility (10%), Experimental Rigor (15%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 2 Passed (`m2-baselines-ready`) | All | Milestone 2 | Baselines 0 & 1 dev metrics logged; `src/metrics.py` & `src/data.py` verified. |
| `src/enhancement.py` | Member 3 | M3 PR (`feature/m03-enhancement`) | Required for Pipeline A & Pipeline C. |
| `src/restoration.py` & `src/frequency.py` | Member 2 | M3 PR (`feature/m03-restoration-freq`) | `frequency.py` consumes Member 1's `src/frequency_masks.py`; required for Pipeline B & C. |
| `src/segmentation.py` & `src/morphology.py` | Member 4 | M3 PR (`feature/m03-seg-morph`) | Required for Pipelines A, B, C and Pipeline C measurement/decision rule. |

> **Critical Sequencing Note:** Member 1 should land `src/frequency_masks.py` **first** in early Week 12 so Member 2 can import `ideal_frequency_mask`, `butterworth_frequency_mask`, and `gaussian_frequency_mask` directly inside `src/frequency.py`.

---

## 5. Detailed Implementation Tasks

1. **Frequency Mask Module (`src/frequency_masks.py`):**
   - Implement vectorized 2D centered Euclidean distance matrix $D(u, v)$ for arbitrary `(H, W)` shapes (handling both odd and even dimensions via `(H // 2, W // 2)` shift convention matching `np.fft.fftshift`).
   - Implement `ideal_frequency_mask(shape, cutoff, filter_type="lowpass")`.
   - Implement `butterworth_frequency_mask(shape, cutoff, order=2, filter_type="lowpass")`.
   - Implement `gaussian_frequency_mask(shape, cutoff, filter_type="lowpass")`.
   - Enforce input validation (`cutoff > 0`, `order >= 1`, `filter_type in {"lowpass", "highpass"}`, `H > 0, W > 0`).
2. **YAML Configuration Templates (`configs/pipeline_{a,b,c}.yaml`):**
   - `configs/pipeline_a.yaml`: Enhancement -> Threshold (`gamma` or `contrast_stretch` / `hist_eq` -> `global` or `otsu`), no restoration, no morphology.
   - `configs/pipeline_b.yaml`: Restoration (`median` / `gaussian` / frequency LP) -> `adaptive` or `sobel`/`log` edge-based segmentation, no spatial contrast preprocessing or tuned morphology.
   - `configs/pipeline_c.yaml`: Full SolarEye pipeline: Spatial enhancement -> Spatial/Frequency restoration -> Adaptive/Edge segmentation (+ optional busbar line suppression) -> Tuned morphology (opening/closing, hole filling, small-object removal) -> Connected-component measurements -> Experimental image-based decision rule.
3. **Pipeline Integration (`src/pipeline.py`):**
   - Implement `run_pipeline_a(image, config) -> dict`.
   - Implement `run_pipeline_b(image, config) -> dict`.
   - Implement `run_pipeline_c(image, config) -> dict`.
   - Keep `run_baseline_0` and `run_baseline_1` completely untouched and separate.
   - Return standardized dictionary containing `"mask"` (`uint8` `{0, 1}`), `"stages"` (intermediate arrays), `"timings_s"` (per-stage seconds), and (for Pipeline C) `"measurements"` & `"decision"`.
4. **CLI Runner & Experiment Logger (`src/run_pipeline.py`):**
   - Support CLI args: `--pipeline {baseline_0,baseline_1,a,b,c}`, `--config`, `--split {dev,test}` (block `--split test` unless `--allow-test-freeze` flag is explicitly enabled after Gate 3), `--output-dir`, `--log-csv`.
   - Compute dev-set aggregate metrics using `src/metrics.py` and append a clean row to `experiments/experiment_log.csv` using the exact 16-column contract.
5. **Architecture Block Diagram & Dtype Audit:**
   - Document exact stage-by-stage dtypes and ranges (e.g., `uint8 [0,255]` -> `float64 [0.0,1.0]` -> `uint8 {0,1}`) in `docs/` or module docstrings and verify zero silent clipping or polarity flips (`1` = dark defect).

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Implement** | `src/frequency_masks.py` | Ideal, Butterworth, and Gaussian LP/HP frequency masks (`float64` `[0.0, 1.0]`). |
| **Implement** | `src/pipeline.py` | Integrate `run_pipeline_a`, `run_pipeline_b`, `run_pipeline_c` cleanly alongside baselines. |
| **Implement** | `src/run_pipeline.py` | CLI runner, per-stage timing, manifest loop, and 16-column CSV experiment logger. |
| **Create / Update** | `configs/pipeline_a.yaml` | Pipeline A hyperparameters (enhancement + global/Otsu). |
| **Create / Update** | `configs/pipeline_b.yaml` | Pipeline B hyperparameters (restoration + adaptive/edge segmentation). |
| **Create / Update** | `configs/pipeline_c.yaml` | Pipeline C hyperparameters (full 5-stage pipeline + measurement + rule). |
| **Create** | `tests/test_frequency_masks.py` | Unit tests for Ideal, Butterworth, Gaussian masks + 5x5 hand example + HP/LP symmetry. |
| **Create** | `tests/test_pipelines_abc.py` | Contract, dtype, timing, polarity, and smoke integration tests for Pipelines A, B, C. |
| **Update (Append)** | `experiments/experiment_log.csv` | Dev-set integration benchmark rows for Pipelines A, B, C. |

---

## 7. Proposed Function Signatures

```python
# src/frequency_masks.py
def compute_distance_matrix(shape: tuple[int, int]) -> np.ndarray: ...

def ideal_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    filter_type: str = "lowpass",
) -> np.ndarray: ...

def butterworth_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    order: int = 2,
    filter_type: str = "lowpass",
) -> np.ndarray: ...

def gaussian_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    filter_type: str = "lowpass",
) -> np.ndarray: ...

# src/pipeline.py
def run_pipeline_a(image: np.ndarray, config: dict) -> dict: ...
def run_pipeline_b(image: np.ndarray, config: dict) -> dict: ...
def run_pipeline_c(image: np.ndarray, config: dict) -> dict: ...

# src/run_pipeline.py
def log_experiment_row(csv_path: Path, row: dict) -> None: ...
def main(argv: list[str] | None = None) -> int: ...
```

---

## 8. Input / Output Contracts

| Function | Inputs | Output Contract |
| :--- | :--- | :--- |
| `ideal_frequency_mask` / `butterworth_frequency_mask` / `gaussian_frequency_mask` | `shape=(H, W)` with `H>0, W>0`; `cutoff > 0.0`; `order >= 1`; `filter_type in {"lowpass", "highpass"}` | `np.ndarray`, shape `(H, W)`, `dtype=np.float64`, range `[0.0, 1.0]`, centered at `(H // 2, W // 2)`. |
| `run_pipeline_a` | `image`: `(H, W)` `uint8` `[0, 255]`; `config`: parsed YAML `dict` | `dict`: `{"mask": (H, W) uint8 {0,1}, "stages": dict[str, ndarray], "timings_s": dict[str, float]}` |
| `run_pipeline_b` | `image`: `(H, W)` `uint8` `[0, 255]`; `config`: parsed YAML `dict` | `dict`: `{"mask": (H, W) uint8 {0,1}, "stages": dict[str, ndarray], "timings_s": dict[str, float]}` |
| `run_pipeline_c` | `image`: `(H, W)` `uint8` `[0, 255]`; `config`: parsed YAML `dict` | `dict`: `{"mask": uint8 {0,1}, "stages": dict, "timings_s": dict, "measurements": dict, "decision": dict}` |

### Pipeline C Stage-by-Stage Dtype & Range Flow

```text
Input Image: uint8 [0, 255], shape (H, W)
   │
   ├─► Stage 1 (Enhancement, e.g., contrast_stretch / gamma): uint8 [0, 255], shape (H, W)
   │
   ├─► Stage 2 (Restoration, e.g., median / Butterworth LP):   uint8 [0, 255], shape (H, W)
   │      (internal DFT uses complex128; clipped/rounded to uint8 [0, 255] at stage exit)
   │
   ├─► Stage 3 (Segmentation, e.g., adaptive / Sobel + Otsu): uint8 {0, 1}, 1 = dark defect
   │
   ├─► Stage 4 (Morphology: opening/closing, hole fill, clean): uint8 {0, 1}, shape (H, W)
   │
   └─► Stage 5 (Measurements & Experimental Decision Rule):
          count: int, defect_pixels: int, cell_area_pct: float, bboxes: list[tuple],
          decision: {"label": str, "disclaimer": "Experimental image-based triage only..."}
```

---

## 9. Mathematical Background

1. **Centered Euclidean Distance Matrix:**
   For an image of height $H$ and width $W$ with frequency center $(c_u, c_v) = (\lfloor H/2 \rfloor, \lfloor W/2 \rfloor)$:
   $$D(u, v) = \sqrt{(u - c_u)^2 + (v - c_v)^2}$$
2. **Ideal Frequency Masks ($D_0 > 0$):**
   $$H_{\text{ILPF}}(u, v) = \begin{cases} 1 & D(u, v) \le D_0 \\ 0 & D(u, v) > D_0 \end{cases}, \qquad H_{\text{IHPF}}(u, v) = 1 - H_{\text{ILPF}}(u, v)$$
3. **Butterworth Frequency Masks ($D_0 > 0$, order $n \ge 1$):**
   $$H_{\text{BLPF}}(u, v) = \frac{1}{1 + \left(\frac{D(u, v)}{D_0}\right)^{2n}}, \qquad H_{\text{BHPF}}(u, v) = 1 - H_{\text{BLPF}}(u, v)$$
   Note: When $D(u,v) = 0$, $H_{\text{BLPF}}(0) = 1$ and $H_{\text{BHPF}}(0) = 0$ (no division by zero when written in lowpass-first form!).
4. **Gaussian Frequency Masks:**
   $$H_{\text{GLPF}}(u, v) = \exp\!\left(-\frac{D(u, v)^2}{2 D_0^2}\right), \qquad H_{\text{GHPF}}(u, v) = 1 - H_{\text{GLPF}}(u, v)$$
5. **Evaluation & Spatial Size Formulas:**
   $$\text{MSE} = \frac{1}{HW}\sum_{x,y}(I(x,y) - \hat{I}(x,y))^2, \quad \text{PSNR} = 10\log_{10}\!\left(\frac{255^2}{\text{MSE}}\right), \quad \text{IoU} = \frac{|A \cap B|}{|A \cup B|}$$

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for src/frequency_masks.py
def compute_distance_matrix(shape):
    H, W = shape
    validate H > 0 and W > 0
    u = np.arange(H, dtype=np.float64) - (H // 2)
    v = np.arange(W, dtype=np.float64) - (W // 2)
    U, V = np.meshgrid(u, v, indexing="ij")
    return np.sqrt(U ** 2 + V ** 2)

def butterworth_frequency_mask(shape, cutoff, order=2, filter_type="lowpass"):
    validate cutoff > 0 and order >= 1
    D = compute_distance_matrix(shape)
    lowpass = 1.0 / (1.0 + (D / float(cutoff)) ** (2 * int(order)))
    if filter_type == "lowpass":
        return lowpass
    elif filter_type == "highpass":
        return 1.0 - lowpass
    raise ValueError(...)
```

```python
# Pseudocode for src/pipeline.py (Pipeline C)
def run_pipeline_c(image, config):
    validate image.ndim == 2 and image.dtype == np.uint8
    timings = {}
    t0 = perf_counter()
    enhanced = apply_enhancement(image, config["enhancement"])
    timings["enhancement"] = perf_counter() - t0

    t1 = perf_counter()
    restored = apply_restoration(enhanced, config["restoration"])
    timings["restoration"] = perf_counter() - t1

    t2 = perf_counter()
    raw_mask = apply_segmentation(restored, config["segmentation"])
    timings["segmentation"] = perf_counter() - t2

    t3 = perf_counter()
    clean_mask = apply_morphology(raw_mask, config["morphology"])
    timings["morphology"] = perf_counter() - t3

    t4 = perf_counter()
    measurements = measure_connected_components(clean_mask, image_shape=image.shape)
    decision = apply_decision_rule(measurements, config["decision_rule"])
    timings["measurement"] = perf_counter() - t4
    return {"mask": clean_mask, "stages": {...}, "timings_s": timings,
            "measurements": measurements, "decision": decision}
```

---

## 11. NumPy Implementation Requirements

Member 1's mandatory M3 **2+ pure NumPy operations** (using zero `cv2` / `scipy` / `skimage` calls):
1. `ideal_frequency_mask(shape, cutoff, filter_type)`: pure vectorized `np.arange`, `np.meshgrid`, `np.sqrt`, boolean thresholding cast to `np.float64`.
2. `butterworth_frequency_mask(shape, cutoff, order, filter_type)`: pure vectorized NumPy arithmetic with zero-division-safe `lowpass` formulation.
3. *(Additional)* `gaussian_frequency_mask(shape, cutoff, filter_type)`: pure `np.exp`.

---

## 12. Library Equivalence Checks

Because OpenCV/SciPy do not ship standalone named `ideal_frequency_mask` / `butterworth_frequency_mask` constructors, verify against an independent element-wise scalar loop reference implementation (using `math.sqrt`, `math.exp`, `math.pow`) and verify **even/odd center alignment** against `np.fft.fftshift(np.fft.fftfreq(...))` grid center:
- `np.array_equal(ideal_frequency_mask(shape, D0), ref_ideal)` must be `True` (exact float64 match, max abs diff `0.0`).
- `np.max(np.abs(butterworth_frequency_mask(shape, D0, n) - ref_butter)) < 1e-12`.
- `np.max(np.abs((lp + hp) - 1.0)) < 1e-12` for all three mask families.
- Center pixel `(H // 2, W // 2)` must equal `1.0` for all low-pass masks and `0.0` for all high-pass masks.

---

## 13. Hand-Calculation Examples

### Example A: 5x5 Frequency Masks ($D_0 = 1.5$, Butterworth order $n = 2$)
Grid indices $u, v \in \{-2, -1, 0, 1, 2\}$ centered at $(2, 2)$:

1. **Distance Matrix $D(u,v) = \sqrt{u^2 + v^2}$:**
   $$\begin{bmatrix} 2.8284 & 2.2361 & 2.0000 & 2.2361 & 2.8284 \\ 2.2361 & 1.4142 & 1.0000 & 1.4142 & 2.2361 \\ 2.0000 & 1.0000 & 0.0000 & 1.0000 & 2.0000 \\ 2.2361 & 1.4142 & 1.0000 & 1.4142 & 2.2361 \\ 2.8284 & 2.2361 & 2.0000 & 2.2361 & 2.8284 \end{bmatrix}$$
2. **Ideal Low-Pass ($D \le 1.5$):**
   Only the inner $3 \times 3$ values ($0, 1, \sqrt{2}=1.4142$) satisfy $D \le 1.5$:
   $$\begin{bmatrix} 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 1 & 1 & 0 \\ 0 & 1 & 1 & 1 & 0 \\ 0 & 1 & 1 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 \end{bmatrix}$$
3. **Butterworth Low-Pass ($H = 1 / (1 + (D/1.5)^4)$):**
   - $D=0$: $1/(1+0) = 1.0000$
   - $D=1$: $1/(1+(2/3)^4) = 81/97 = 0.8351$
   - $D=\sqrt{2}$: $1/(1+(8/9)^2) = 81/145 = 0.5586$
   - $D=2$: $1/(1+(4/3)^4) = 81/337 = 0.2404$
   - $D=\sqrt{5}$: $1/(1+(20/9)^2) = 81/481 = 0.1684$
   - $D=\sqrt{8}$: $1/(1+(32/9)^2) = 81/1105 = 0.0733$

### Example B: Pipeline Dimension, PSNR, and IoU Integration Check
- If Pipeline C applies a $3 \times 3$ smoothing kernel on a $5 \times 5$ patch with padding $P=1$, stride $S=1$:
  $$\text{Output size} = \frac{N - F + 2P}{S} + 1 = \frac{5 - 3 + 2(1)}{1} + 1 = 5.$$
- If restoration stage produces $\text{MSE} = 25.0$ on a restored patch:
  $$\text{PSNR} = 10 \log_{10}\!\left(\frac{255^2}{25.0}\right) = 10 \log_{10}(2601.0) = 34.1514\text{ dB}.$$
- If final Pipeline C mask $A$ and ground truth $B$ on a $4 \times 4$ patch have $|A| = 5$, $|B| = 4$, and overlap $|A \cap B| = 3$:
  $$|A \cup B| = 5 + 4 - 3 = 6 \implies \text{IoU} = \frac{3}{6} = 0.5000.$$

---

## 14. Required Experiments

1. **Dev-Set Pipeline Progression Benchmark (E-M3-1):** Run Baseline 0, Baseline 1, Pipeline A, Pipeline B, and Pipeline C on `data/splits/dev_manifest.csv` using `src/run_pipeline.py`. Log mean IoU, Dice, Precision, Recall, Area Error, Count Error, and runtime per image to `experiments/experiment_log.csv`.
2. **Stage-by-Stage Runtime Profiling (E-M3-2):** Measure per-stage CPU latency (`enhancement`, `restoration`, `segmentation`, `morphology`, `measurement`) across 50 dev images to project full test-set runtime and verify safe margin under the 10-minute Colab CPU budget.

---

## 15. Required Tables & Visualizations

1. **Table M3-1.1:** Dev-Set Progression Table (Baseline 0 vs Baseline 1 vs Pipeline A vs Pipeline B vs Pipeline C — IoU, Dice, Area Error %, Count Error, mean ms/image).
2. **Table M3-1.2:** Per-Stage Runtime Breakdown & Dtype/Range Audit Table for Pipeline C.
3. **Figure M3-1.1:** System Architecture & Stage-by-Stage Block Diagram (Pipelines A, B, C vs Baselines 0 & 1).
4. **Figure M3-1.2:** Side-by-Side Qualitative Progression Montage (Raw EL -> Baseline 0 -> Baseline 1 -> Pipeline A -> Pipeline B -> Pipeline C -> GT Mask) on 3 dev images (crack, black spot, interrupted busbar).

---

## 16. Unit Tests & Acceptance Criteria

- `tests/test_frequency_masks.py`:
  - Matches 5x5 hand-calculated Ideal and Butterworth matrices within `1e-12`.
  - Tests odd `(5, 5)` and even `(6, 8)` shapes, `lowpass + highpass == 1.0`, invalid `cutoff <= 0` / `order < 1` raises `ValueError`.
- `tests/test_pipelines_abc.py`:
  - Synthetic dark-crack image (`uint8`) passes cleanly through `run_pipeline_a`, `run_pipeline_b`, `run_pipeline_c`.
  - Asserts output mask is `np.uint8` with values subset of `{0, 1}`, `"timings_s"` keys are non-negative floats, and Pipeline C `"decision"` includes the non-certification disclaimer.
- **Line Length & Style Check:** All edited `.py` files pass `<= 95` chars/line, `py_compile`, and docstrings check.

---

## 17. Expected GitHub Branch Names

- `feature/m03-frequency-masks` (landed early for Member 2)
- `feature/m03-pipeline-integration` (Pipelines A, B, C, configs, CLI runner)

---

## 18. Suggested Meaningful Commit Messages

- `feat(frequency): implement NumPy ideal, butterworth, and gaussian masks`
- `test(frequency): add 5x5 hand-worked and symmetry tests for masks`
- `feat(pipeline): integrate pipelines A, B, and C with stage timing`
- `feat(cli): add run_pipeline entry point and 16-col CSV logger`
- `docs(configs): add dev-tuned pipeline_a, pipeline_b, pipeline_c YAMLs`

---

## 19. Pull Request Checklist

- [ ] Code uses 100% classical DIP (no ML/DL imports).
- [ ] All lines `<= 95` characters; all modules/functions have docstrings.
- [ ] Zero hard-coded local paths; `pathlib.Path` used throughout.
- [ ] `src/frequency_masks.py` tests pass with exact hand-calculated verification.
- [ ] `run_pipeline.py` refuses `test_manifest.csv` unless explicit freeze override is passed.
- [ ] `experiments/experiment_log.csv` contains valid 16-column dev-set entries for Pipelines A, B, C.
- [ ] Peer review requested and approved before merge into `main`.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 2 (verifies `src/frequency_masks.py` interface compatibility with `src/frequency.py` and checks `run_pipeline.py` logging).
- **Secondary Reviewer:** Member 4 (verifies Pipeline C calls into `segmentation.py` and `morphology.py` preserve `{0, 1}` dark-defect polarity).
- *(Note: Team Leader's PRs must NEVER self-merge without peer approval.)*

---

## 21. Report-Section Responsibilities

In Milestone 3, Member 1 prepares draft figures and tables for:
- **Section III (Methodology — System Architecture & Pipelines A/B/C):** Block diagram, stage interfaces, and frequency mask equations.
- **Section IV (Experimental Setup — Reproducibility & Timing Protocol):** Hardware/CPU timing table and config provenance.

---

## 22. Common Implementation Mistakes

1. **Center shift mismatch in frequency masks:** Using `(H - 1) / 2` instead of `H // 2` on even-sized images (e.g., `640x590` MSPS images!) misaligns the mask DC center relative to `np.fft.fftshift`. Always use `H // 2, W // 2`.
2. **Division by zero in Butterworth High-Pass:** Computing `(D0 / D)**(2n)` directly crashes at `D = 0`. Always compute `lowpass = 1 / (1 + (D / D0)**(2n))` and set `highpass = 1.0 - lowpass`.
3. **Leaking test set in M3:** Running `run_pipeline.py` over `test_manifest.csv` during M3 parameter tuning violates experimental integrity.
4. **Silent dtype coercion between stages:** Passing `float64` `[0, 1]` output from a transform into a stage expecting `uint8` `[0, 255]` turns thresholds completely wrong. Enforce explicit boundary assertions.

---

## 23. Likely Individual Defense Questions

1. *Own work:* Why does `Butterworth` avoid the ringing artifacts of an `Ideal` frequency mask, and what happens as order $n \to \infty$?
2. *Own work:* On an even-dimension image like $640 \times 590$, where does `np.fft.fftshift` place the DC component `(0, 0)`, and how does `compute_distance_matrix` match it?
3. *Full pipeline:* Why are Pipelines A and B kept separate from Pipeline C instead of only submitting Pipeline C?
4. *Full pipeline:* Why is Pipeline C's decision rule explicitly labeled an *experimental image-based triage rule* rather than electrical efficiency or safety certification?

---

## 24. Definition of Done

- [ ] Gate 2 was verified passed prior to M3 work.
- [ ] `src/frequency_masks.py` implemented with 3 NumPy masks, equivalence checks, and passing unit tests.
- [ ] `src/pipeline.py` runs Baseline 0, Baseline 1, Pipeline A, Pipeline B, and Pipeline C cleanly with per-stage timing.
- [ ] `configs/pipeline_{a,b,c}.yaml` committed and validated on `dev_manifest.csv` only.
- [ ] `experiments/experiment_log.csv` updated with M3 dev-set results; CPU runtime projections verify `< 10 min` Colab budget.
- [ ] PRs reviewed and approved by Member 2 / Member 4 and merged to `main`; Gate 3 tag `m3-stages-working` ready for coordinator sign-off.
