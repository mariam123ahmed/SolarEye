# Work Package M04 — Member 2: Restoration & Frequency Studies (and Optional Bonus)

> **Status: Planned (Future Phase — Do Not Mark Complete Until Gate 3 Passes)**
> **Phase / Milestone:** Phase 3 — Milestone 4 (Results Frozen & Final Submission — Weeks 13–14)
> **Project:** SolarEye — Explainable PV Electroluminescence Defect Detection & Quantification (Classical DIP)
> **Scope Guard:** Do NOT execute or mark Milestone 4 complete until Gate 3 (`m3-stages-working`) passes. Perform all parameter sweeps **strictly on `data/splits/dev_manifest.csv` BEFORE the Member 1 config freeze**!
> **Dataset Split Guard:** MSPS uses its official `1,000 train (dev) / 500 test (held-out)` split (`dev_manifest.csv` = 1,000 train; `test_manifest.csv` = 500 held-out test).

---

## 0. Quick Action Checklist (Planned — Future Phase)

- [ ] **(Planned — Future Phase)** Confirm Gate 3 (`m3-stages-working`) passes and work strictly on `dev_manifest.csv` (1,000 official MSPS train) before Member 1 freezes configs.
- [ ] **(Planned — Future Phase)** Branch `feature/m04-restoration-ablations` from `main`.
- [ ] **(Planned — Future Phase)** Run cutoff $D_0 \in \{20, 40, 80\}$ sweep (Ideal, Butterworth, Gaussian) in `experiments/ablation_restoration_freq.py`.
- [ ] **(Planned — Future Phase)** Run spatial Gaussian ($5\times 5$) vs frequency Gaussian LP ablation and Mean vs Median S&P noise ablation.
- [ ] **(Planned — Future Phase)** Run 3-noise-level $\times$ 3-seed (`[42, 123, 999]`) restoration PSNR/MSE study using pure NumPy `median_filter_numpy` & `alpha_trimmed_mean_filter_numpy` (`mean ± std`).
- [ ] **(Planned — Future Phase)** Verify `python -m unittest tests/test_restoration.py tests/test_frequency.py -v` and log dev ablations to `experiments/experiment_log.csv`.
- [ ] **(Planned — Future Phase)** Recommend frozen restoration hyperparameters to Member 1 prior to `m4-config-frozen`.
- [ ] **(Planned — Future Phase)** *(Optional Bonus ONLY if all mandatory work passes)* Branch `feature/m04-bonus-compression` for pure NumPy RLE mask compression (`src/compression.py`) or zero-shot Kaggle `SolarCells` check.
- [ ] **(Planned — Future Phase)** Draft Restoration & Frequency Domain IEEE report sections (`report/sections/restoration_frequency.md`).
- [ ] **(Planned — Future Phase)** Open PR and obtain peer approval from **Member 1** (Primary) & **Member 3** (Secondary).

---

## 1. Member Identity & Role

| Field | Value |
| :--- | :--- |
| **Member ID** | Member 2 |
| **Role** | Data Engineering, Restoration & Frequency Ablations, Optional Bonus & Report Authoring |
| **Primary Deliverables (M4)** | Dev-set cutoff $D_0$ sweep, spatial vs frequency smoothing ablation, mean vs median S&P ablation, 3-level $\times$ 3-seed restoration PSNR/MSE study, optional Kaggle generalization or RLE/Huffman mask compression, Restoration & Frequency IEEE report sections |
| **Peer Reviewers** | Member 1 (Primary — config freeze & log consistency), Member 3 (Secondary — spatial vs frequency smoothing parity) |

---

## 2. Milestone Objectives

Milestone 4 validates the scientific necessity and optimal hyperparameters of SolarEye's restoration and frequency-domain stages prior to the test freeze, and produces publication-ready report sections:
1. Run **dev-set parameter & ablation studies** covering:
   - **3+ cutoff frequencies $D_0$** (e.g., $D_0 \in \{20, 40, 80\}$) across Ideal, Butterworth ($n=2$), and Gaussian frequency filters.
   - **Spatial vs Frequency smoothing ablation** (e.g., spatial $5\times 5$ Gaussian smoothing vs frequency Gaussian low-pass filter).
   - **Mean vs Median under Salt-and-Pepper noise ablation** ($p \in \{0.02, 0.05, 0.10\}$).
   - **3-noise-level $\times$ 3-seed restoration PSNR/MSE study** reporting `mean ± std` (`seeds=[42, 123, 999]`).
2. Recommend final restoration hyperparameters to Member 1 for the Pipeline B & C config freeze.
3. *(Optional Bonus — ONLY if all mandatory tasks & CI tests pass):* Execute either (a) cross-dataset generalization check on Kaggle `SolarCells` (`xiaoyunchen666/dataset-of-solar-cells-defect-segmentation`, only if modality & mask compatibility verified) or (b) lossless RLE / Huffman binary mask compression benchmark (`src/compression.py`).
4. Draft the **Restoration & Frequency Domain** sections of the 8–10 page IEEE report and prepare corresponding pitch/defense slides.

---

## 3. Official Specification References

| Spec Page | Section | Requirement Addressed in M4 (Member 2) |
| :--- | :--- | :--- |
| **Page 1** | Classical DIP & Bonus | 100% classical DIP; optional bonus features up to 5% only after mandatory work passes. |
| **Page 5** | Restoration & Frequency Ablations | Cutoff $D_0$ ringing/blurring trade-off, spatial vs frequency equivalence, order-statistic noise suppression. |
| **Page 8** | Controlled Ablation & Robustness | Parameter sweeps strictly on dev set; 3 noise levels $\times$ 3 seeds with mean $\pm$ std. |
| **Page 9** | Technical Report | Co-author IEEE sections on Noise Modeling, Spatial Restoration, and Frequency Filtering. |
| **Page 10** | Pitch & Individual Defense | Defend restoration/frequency choices and explain full SolarEye pipeline. |
| **Page 11** | Grading Rubric & Bonus | Experimental Rigor (15%), Restoration & Frequency (10%), Bonus (5%). |

---

## 4. Prerequisites & Dependencies

| Dependency | Owner | Gate / Source | Required Before Starting |
| :--- | :--- | :--- | :--- |
| Gate 3 Passed (`m3-stages-working`) | All | Milestone 3 | `src/restoration.py`, `src/frequency.py`, `src/frequency_masks.py` verified & merged. |
| `src/enhancement.py` (`gaussian_smooth`) | Member 3 | Milestone 3 | Needed for Spatial vs Frequency Gaussian smoothing ablation. |
| Pre-Freeze Deadline | Member 1 | Early Week 13 | Member 2's dev ablations must merge before Member 1 tags `m4-config-frozen`. |

---

## 5. Detailed Implementation Tasks

1. **Cutoff Frequency $D_0$ Sweep (Dev Set Only):**
   - Evaluate Ideal, Butterworth ($n=2$), and Gaussian LP/HP filters at $D_0 \in \{20, 40, 80\}$ on noisy and clean dev images; measure restoration PSNR/MSE, downstream Pipeline B/C IoU, and CPU latency.
2. **Spatial vs Frequency Smoothing Ablation (Dev Set Only):**
   - Compare spatial Gaussian smoothing ($5 \times 5, \sigma=1.5$) against frequency Gaussian LP ($D_0$ matched via $\sigma_{\text{freq}} = N / (2\pi \sigma_{\text{spatial}})$), comparing MSE/PSNR, edge preservation on cracks, and CPU milliseconds/image (O($N^2 k^2$) vs O($N^2 \log N$)).
3. **Mean vs Median Under Salt-and-Pepper Noise Ablation (Dev Set Only):**
   - Quantify PSNR/MSE and downstream segmentation IoU when denoising S&P corruption ($p=0.05$) with `mean_filter` vs `median_filter_numpy` vs `alpha_trimmed_mean_filter_numpy`.
4. **3-Noise-Level $\times$ 3-Seed Restoration Study:**
   - Run all restoration candidates across Gaussian $\sigma \in \{10, 20, 30\}$ and Salt-and-Pepper $p \in \{0.02, 0.05, 0.10\}$ with seeds `[42, 123, 999]`, logging `mean ± std` PSNR/MSE to `experiments/experiment_log.csv`.
5. **Optional Bonus (Only After Mandatory Checks Pass):**
   - *Option A (RLE/Huffman Compression):* Implement pure-Python/NumPy Run-Length Encoding (`encode_rle`, `decode_rle`) on binary defect masks `{0, 1}`, verify lossless `np.array_equal(decoded, mask) == True`, and report compression ratio across test masks.
   - *Option B (Kaggle `SolarCells` Generalization):* Only if modality (EL grayscale) and mask schema pass `data/validate_dataset.py`, run frozen Pipeline C zero-shot without tuning and report honest IoU/Dice.

---

## 6. Files to Create / Modify

| Action | File Path | Purpose |
| :--- | :--- | :--- |
| **Create** | `experiments/ablation_restoration_freq.py` | Reproducible dev-set scripts for $D_0$ sweep, spatial vs frequency, mean vs median, and 3x3 PSNR study. |
| **Create** | `experiments/results/m04_restoration_ablations.csv` | Aggregated ablation tables (`mean ± std`) for IEEE report & `notebooks/02_results.ipynb`. |
| **Update (Append)** | `experiments/experiment_log.csv` | Log all M4 dev-set restoration & frequency ablation runs (16-col contract). |
| **Create (Optional)** | `src/compression.py` & `tests/test_compression.py` | Bonus lossless RLE/Huffman mask codec (only if all mandatory tasks pass). |
| **Draft** | `report/sections/restoration_frequency.md` (or `.tex`) | Draft IEEE text, equations, and figure/table captions for Member 1 integration. |

---

## 7. Proposed Function Signatures

```python
# experiments/ablation_restoration_freq.py
def run_cutoff_d0_study(
    dev_manifest: Path,
    cutoffs: tuple[float, ...] = (20.0, 40.0, 80.0),
) -> pd.DataFrame: ...

def run_spatial_vs_frequency_ablation(
    dev_manifest: Path,
    spatial_ksize: int = 5,
    spatial_sigma: float = 1.5,
    freq_cutoff: float = 40.0,
) -> pd.DataFrame: ...

# Optional Bonus: src/compression.py
def encode_rle(mask: np.ndarray) -> dict: ...
def decode_rle(encoded: dict) -> np.ndarray: ...
```

---

## 8. Input / Output Contracts

| Artifact / Function | Input Contract | Output Contract |
| :--- | :--- | :--- |
| Ablation scripts | `dev_manifest.csv` ONLY (assert `"test"` not in path unless explicit frozen bonus check!) | Clean `DataFrame` + rows appended to `experiments/experiment_log.csv`. |
| `encode_rle` / `decode_rle` *(Bonus)* | `mask`: `(H, W)`, `uint8` `{0, 1}` | `encode_rle` -> `{"shape": (H, W), "counts": list[int], "start_val": int}`; `decode_rle` -> exact `(H, W)` `uint8` `{0, 1}`. |

---

## 9. Mathematical Background

1. **Spatial-Frequency Gaussian Duality:**
   A spatial Gaussian kernel with standard deviation $\sigma_s$ corresponds to a frequency Gaussian low-pass filter with cutoff $D_0 \approx \frac{N}{2\pi \sigma_s}$ (up to circular vs `reflect` boundary wrap-around).
2. **PSNR & Multi-Seed Mean/Std:**
   $$\text{MSE} = \frac{1}{HW}\sum_{x,y} \left(I_{\text{clean}}(x,y) - I_{\text{restored}}(x,y)\right)^2, \quad \text{PSNR} = 10\log_{10}\!\left(\frac{255^2}{\text{MSE}}\right)$$
   $$\bar{x} = \frac{1}{3}\sum_{k=1}^{3} x_k, \qquad s = \sqrt{\frac{1}{2}\sum_{k=1}^{3}(x_k - \bar{x})^2}$$
3. **Lossless Compression Ratio (Optional Bonus):**
   $$\text{Compression Ratio} = \frac{\text{Raw Bits } (H \times W)}{\text{Encoded Bits}}$$

---

## 10. Pseudocode / Implementation Guidance

```python
# Pseudocode for Mean vs Median S&P Ablation across 3 levels x 3 seeds
for p in (0.02, 0.05, 0.10):
    for seed in (42, 123, 999):
        for img_path, mask_path in dev_items:
            clean = load_image(img_path, grayscale=True)
            noisy = add_salt_pepper_noise(clean, density=p, salt_ratio=0.5, seed=seed)
            rest_mean = mean_filter(noisy, ksize=3)
            rest_med = median_filter_numpy(noisy, ksize=3)
            psnr_mean = compute_psnr(clean, rest_mean)
            psnr_med = compute_psnr(clean, rest_med)
            # Record both + downstream Pipeline B/C IoU impact
```

---

## 11. NumPy Implementation Requirements

Member 2 executes and benchmarks M3's pure NumPy `median_filter_numpy` and `alpha_trimmed_mean_filter_numpy` (plus `np.fft` DFT pipeline) across all M4 ablations. If the optional RLE bonus is pursued, `encode_rle` / `decode_rle` must also be implemented cleanly in pure NumPy (`np.flatnonzero`, `np.diff`, `np.repeat`) with zero external compression libraries.

---

## 12. Library Equivalence Checks

- Verify `median_filter_numpy` retains exact `np.array_equal` parity against `scipy.ndimage.median_filter(..., mode="mirror")` across all dev ablation kernel sizes (`3x3, 5x5`).
- Verify spatial Gaussian (`convolve2d_numpy`) vs frequency Gaussian LP (`apply_frequency_filter`) equivalence check explains boundary-padding differences (`reflect` spatial vs periodic wrap-around DFT unless zero-padded to $2H \times 2W$).
- *(If RLE bonus implemented):* `assert np.array_equal(decode_rle(encode_rle(mask)), mask)` on all test masks.

---

## 13. Hand-Calculation Examples

### Example A: Spatial vs Frequency Dimension & PSNR/IoU Restoration Check
- For a $5 \times 5$ patch ($N=5$) filtered by a $3 \times 3$ median or mean filter ($F=3$, `reflect` pad $P=1$, stride $S=1$):
  $$\text{Output size} = \frac{5 - 3 + 2(1)}{1} + 1 = 5.$$
- Under Salt-and-Pepper corruption on a $3 \times 3$ neighborhood where 1 center pixel flips from `15` to `255` (salt):
  - **Raw noisy MSE:** $\frac{(255 - 15)^2}{9} = \frac{57600}{9} = 6400.0 \implies \text{PSNR} = 10\log_{10}(255^2 / 6400) = 10.0691\text{ dB}$.
  - **Mean filter output at center** (if surrounding 8 pixels are `15`): $\frac{8(15) + 255}{9} = \frac{375}{9} = 41.67 \to 42$, residual error $= 27$, center-only $\text{MSE} = \frac{27^2}{9} = 81.0 \implies \text{PSNR} = 10\log_{10}(65025 / 81) = 29.0460\text{ dB}$.
  - **Median filter output at center:** sorted `[15, 15, 15, 15, 15, 15, 15, 15, 255]` $\to$ `15`, residual error $= 0$ (exact recovery!).
- **Downstream IoU effect:** On a $4 \times 4$ GT mask $B$ (`|B| = 4` crack pixels), if pepper impulses cause 2 false-positive defect pixels in Mean-filtered segmentation ($|A|=6, |A \cap B|=4$), $\text{IoU}_{\text{mean}} = \frac{4}{6} = 0.6667$, whereas Median suppression preserves $\text{IoU}_{\text{median}} = \frac{4}{4} = 1.0000$.

---

## 14. Required Experiments

1. **Cutoff Frequency $D_0$ Study (E-M4-2A):** $D_0 \in \{20, 40, 80\}$ for Ideal, Butterworth ($n=2$), and Gaussian LP/HP on dev set.
2. **Spatial vs Frequency Smoothing Ablation (E-M4-2B):** $5\times 5$ spatial Gaussian vs frequency Gaussian LP (PSNR, crack edge retention, ms/image).
3. **Mean vs Median under Salt-and-Pepper Ablation (E-M4-2C):** Mean vs Median vs Alpha-Trimmed Mean at $p=0.05$.
4. **3-Level $\times$ 3-Seed Restoration Study (E-M4-2D):** Gaussian $\sigma \in \{10, 20, 30\}$ and S&P $p \in \{0.02, 0.05, 0.10\}$ across seeds `[42, 123, 999]` (`mean ± std`).
5. *(Optional Bonus E-M4-2E):* RLE/Huffman lossless mask compression OR zero-shot Kaggle `SolarCells` generalization check.

---

## 15. Required Tables & Visualizations

1. **Table M4-2.1:** Cutoff $D_0$ Sweep Table (Filter Type $\times D_0 \to$ PSNR, Dev IoU, Ringing Artifact Note, ms/img).
2. **Table M4-2.2:** Spatial vs Frequency & Mean vs Median Ablation Table (`mean ± std` across 3 seeds).
3. **Figure M4-2.1:** PSNR vs Noise Level Line Plots with Error Bars (`mean ± std` across 3 seeds) for Mean, Median, Alpha-Trimmed, and Butterworth LP.
4. **Figure M4-2.2:** Spectral Cutoff $D_0$ Visual Comparison (Ringing in Ideal $D_0=20$ vs smooth Butterworth/Gaussian $D_0=40$).

---

## 16. Unit Tests & Acceptance Criteria

- All M3 `tests/test_restoration.py` and `tests/test_frequency.py` tests pass without regression.
- Ablation runner asserts `dev_manifest.csv` only (fails fast if `test_manifest.csv` passed during dev sweeps).
- All CSV result tables contain numeric `mean` and `std` computed with `ddof=1` across 3 seeds.
- *(If bonus added):* `tests/test_compression.py` verifies lossless `np.array_equal` roundtrip.

---

## 17. Expected GitHub Branch Names

- `feature/m04-restoration-ablations`
- `feature/m04-bonus-compression` *(optional, separate PR)*

---

## 18. Suggested Meaningful Commit Messages

- `exp(m04): run D0 cutoff and spatial vs frequency ablations on dev set`
- `exp(m04): run 3-level x 3-seed mean vs median restoration study`
- `docs(report): draft restoration and frequency domain IEEE sections`
- `feat(bonus): add lossless NumPy RLE binary mask compression benchmark` *(optional)*

---

## 19. Pull Request Checklist

- [ ] All parameter studies ran strictly on `dev_manifest.csv` prior to Member 1's config freeze.
- [ ] `experiments/experiment_log.csv` updated with clean 16-column ablation rows.
- [ ] Optimal restoration config recommendation documented clearly in PR description for Member 1 freeze.
- [ ] Optional bonus (if included) isolated cleanly and did not delay mandatory deliverables.
- [ ] Lines `<= 95` chars; reviewed by Member 1 and Member 3.

---

## 20. Reviewer Assignment

- **Primary Reviewer:** Member 1 (verifies dev-only hygiene, `experiment_log.csv` schema, and recommended frozen parameters).
- **Secondary Reviewer:** Member 3 (cross-checks spatial Gaussian smoothing baseline in the spatial-vs-frequency ablation).

---

## 21. Report-Section Responsibilities

In Milestone 4, Member 2 finalizes:
- **Section II-B (Dataset Validation & Split Hygiene)**
- **Section III-B & III-C (Restoration & Frequency Filtering Methodology)**
- **Section V-B (Restoration & Frequency Ablation Results + 3x3 Robustness Analysis)**

---

## 22. Common Implementation Mistakes

1. **Running ablations on `test_manifest.csv`:** Never tune $D_0$ or filter choice on the test split!
2. **Unfair Spatial vs Frequency comparison:** Comparing an unpadded spatial filter against a circularly wrapped DFT without noting boundary periodicity skews edge MSE. Document boundary handling explicitly.
3. **Starting optional bonus before mandatory ablations pass:** Kaggle `SolarCells` or RLE compression must NEVER delay mandatory M4 deliverables or report writing.
4. **Inconsistent seed lists:** Use exact `[42, 123, 999]` seeds matching Member 1's robustness suite.

---

## 23. Likely Individual Defense Questions

1. *Own work:* Across $D_0 \in \{20, 40, 80\}$, what exact trade-off did you observe between noise suppression (PSNR) and hairline crack preservation (IoU)?
2. *Own work:* Compare the time complexity and practical CPU runtime of $5\times 5$ spatial Gaussian smoothing vs frequency-domain Gaussian low-pass filtering on $640\times 590$ EL images.
3. *Own work:* Why did Median / Alpha-Trimmed Mean outperform Arithmetic Mean so strongly under Salt-and-Pepper noise, and how did that affect downstream segmentation?
4. *Full pipeline:* If an EL image has low contrast AND sensor noise, should enhancement or restoration run first—and what does your frozen Pipeline C order do?

---

## 24. Definition of Done

- [ ] Gate 3 verified passed prior to M4 work.
- [ ] All 4 mandatory dev-set restoration/frequency studies completed and logged before Member 1 config freeze.
- [ ] Frozen restoration parameters verified in `configs/pipeline_{b,c}.yaml`.
- [ ] Report sections & visualizations drafted and integrated into `report/`.
- [ ] Optional bonus (if attempted) tested & documented without blocking mandatory work.
- [ ] PRs reviewed by Member 1 & Member 3 and merged to `main`.
