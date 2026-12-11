# SolarEye — Complete Mathematical & NumPy Parity Verification

**Verified Script:** [`experiments/verify_hand_math.py`](../experiments/verify_hand_math.py)  
**Verified Output:** [`experiments/results/hand_math_verification.json`](../experiments/results/hand_math_verification.json)  
**Scope:** Every team member (**Mariam, Fatma, Fatima, Habiba**) owns $\ge 2$ pure NumPy implementations accompanied by closed-form equations, hand-worked small-grid derivations, edge-case behavior, and automated parity checks against OpenCV / SciPy / scikit-image.

---

## 1. Mariam (Member 1) — Evaluation Metrics & Frequency Masks

### 1.1 MSE and PSNR (`src/metrics.py`)

**Formulas:** Given ground-truth / clean `uint8` image $I$ and restored image $\hat{I}$ of size $H \times W$ cast to `float64` (preventing `uint8` modular wraparound):
$$\text{MSE} = \frac{1}{HW}\sum_{x=0}^{H-1}\sum_{y=0}^{W-1}\bigl(I(x,y) - \hat{I}(x,y)\bigr)^2, \qquad \text{PSNR} = 10\log_{10}\!\left(\frac{255^2}{\text{MSE}}\right)\text{ dB}$$

**Hand-Worked `4x4` Example (`verify_hand_math.py`):**
- Let $A = 100 \cdot \mathbf{1}_{4\times 4}$ and $B = A$ except $B_{0,0}=B_{0,1}=104$ ($\Delta = 4$ on 2 pixels, $\Delta = 0$ on 14 pixels).
- $\sum \Delta^2 = 4^2 + 4^2 = 32 \implies \text{MSE} = 32 / 16 = 2.0$.
- $\text{PSNR} = 10\log_{10}(65025 / 2.0) = 10\log_{10}(32512.5) = 45.12050365203929\text{ dB}$.
- **Edge Case:** Identical images ($\text{MSE} = 0$) return `float("inf")`.
- **Executed Parity Check:** `mse_4x4 = 2.0` (`skimage_mse_diff = 0.0`), `psnr_4x4 = 45.12050365203929` (`skimage_psnr_diff = 0.0`), `psnr_identical = "inf"`.

### 1.2 Binary Segmentation Metrics (`src/metrics.py`)

**Formulas:** For binary masks $P, G \in \{0, 1\}^{H \times W}$ with $\text{TP} = |P \cap G|$, $\text{FP} = |P \setminus G|$, $\text{FN} = |G \setminus P|$:
$$\text{IoU} = \frac{\text{TP}}{\text{TP}+\text{FP}+\text{FN}}, \quad \text{Dice} = \frac{2\,\text{TP}}{2\,\text{TP}+\text{FP}+\text{FN}}, \quad \text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}}$$

**Hand-Worked `4x4` Example (`verify_hand_math.py`):**
- $G$ has a `2x2` foreground block (`rows 0..1, cols 0..1`, area = 4).
- $P$ has `[(0,0), (0,1), (0,2), (1,0)]` (area = 4):
  - $\text{TP} = 3$, $\text{FP} = 1$, $\text{FN} = 1$, $|P \cup G| = 5$.
  - $\text{IoU} = 3 / 5 = 0.6$, $\text{Dice} = 6 / 8 = 0.75$, $\text{Precision} = 3/4 = 0.75$, $\text{Recall} = 3/4 = 0.75$.
  - $\text{Area Error} = |4 - 4| / 16 \times 100\% = 0.0\%$, $\text{Count Error} = |1 - 1| = 0$.
  - **Edge Case:** When both $P$ and $G$ are all zeros (`union = 0`), IoU = Dice = Precision = Recall = `1.0` (verified: `empty_mask_iou = 1.0`).

### 1.3 Frequency-Domain Filters (`src/frequency_masks.py`)

With centered frequency coordinates $(u, v)$ measured from the DC center $(2, 2)$ on a `5x5` grid and radial distance $D(u,v) = \sqrt{(u - 2)^2 + (v - 2)^2}$:
- **Ideal LPF ($D_0=1.5$):** $H_{\text{ILPF}}(u,v) = \mathbb{1}[D(u,v) \le 1.5]$, passing all points within radius $\sqrt{2} \approx 1.414 \le 1.5$ (inner `3x3` block = `1.0`, corners/outer ring = `0.0`).
- **Butterworth LPF ($D_0=1.5, n=2$):**
  $$H_{\text{BLPF}}(u,v) = \frac{1}{1 + (D(u,v)/D_0)^{2n}}$$
  At distance $D=1$ (4-neighbors): $1 / (1 + (1/1.5)^4) = 1 / (1 + 16/81) = 81/97 \approx 0.8351$.
  At distance $D=\sqrt{2}$ (diagonal): $1 / (1 + (\sqrt{2}/1.5)^4) = 1 / (1 + 4/5.0625) \approx 0.5586$.
- **Gaussian LPF ($D_0=1.5$):**
  $$H_{\text{GLPF}}(u,v) = \exp\!\left(-\frac{D(u,v)^2}{2 D_0^2}\right)$$
  At $D=1$: $\exp(-1 / 4.5) \approx 0.8007$; at $D=\sqrt{2}$: $\exp(-2 / 4.5) \approx 0.6412$.

**Executed Parity Output (`verify_hand_math.py`):**
- `ideal_5x5_d0_1.5`: center `3x3` = `1.0`, outer border = `0.0`.
- `butterworth_5x5_d0_1.5_n2` row 2: `[0.2404, 0.8351, 1.0, 0.8351, 0.2404]`.
- `gaussian_5x5_d0_1.5` row 2: `[0.4111, 0.8007, 1.0, 0.8007, 0.4111]`.

---

## 2. Fatma (Member 2) — Noise Synthesis, Order-Statistic Restoration & 2D DFT

### 2.1 Deterministic Noise Synthesis (`src/data.py`)

On a constant `64x64` intensity-`128` image (`seed=42`):
- `add_gaussian_noise(sigma=15.0)`: empirical mean = `127.7095`, empirical std = `14.969`.
- `add_salt_pepper_noise(density=0.05, salt_ratio=0.5)`: empirical salt fraction (`== 255`) = `0.02173`, pepper fraction (`== 0`) = `0.02637` (combined `0.04810` $\approx 0.05$).

### 2.2 Pure NumPy Median & Alpha-Trimmed Mean (`src/restoration.py`)

**Formulas:** Given `ksize x ksize` reflect-padded window $W_{x,y}$ of $K^2$ sorted intensities $w_{(0)} \le w_{(1)} \le \dots \le w_{(K^2-1)}$:
$$\text{Median}(W_{x,y}) = w_{((K^2 - 1)/2)}, \qquad \text{AlphaTrim}_{d}(W_{x,y}) = \frac{1}{K^2 - d}\sum_{k=d/2}^{K^2 - 1 - d/2} w_{(k)}$$

**Hand-Worked `5x5` Examples:**
- **Single impulse spike (`255`)** at $(2,2)$ surrounded by `100`s: sorted `3x3` window = `[100, 100, 100, 100, 100, 100, 100, 100, 255]` $\implies$ median (`idx=4`) = `100`.
  - Executed: `median_center_spike_255 = 100`, `median_parity_scipy_mirror = true` (matches `scipy.ndimage.median_filter(..., mode="mirror")`, equivalent to NumPy `"reflect"` / OpenCV `BORDER_REFLECT_101`).
- **Dual outlier pair (`0` and `255`)** inside `3x3` window at $(2,2)$ with `d=2` (trim lowest 1 & highest 1): sorted = `[0, 100, 100, 100, 100, 100, 100, 100, 255]`, trimmed mean over remaining 7 elements = `700 / 7 = 100`.
  - Executed: `alpha_trimmed_center_0_255_d2 = 100`.

### 2.3 Pure NumPy 2D DFT & IDFT (`src/frequency.py`)

**Formulas (Separable Matrix Multiplication $W_M \, I \, W_N^T$):**
$$F(u, v) = \sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x, y)\,\exp\!\left(-j2\pi\!\left(\frac{ux}{M} + \frac{vy}{N}\right)\right)$$

**Hand-Worked `4x4` Example:**
- Constant-column matrix with rows `[10, 20, 30, 40]` (`4` rows $\times$ sum `100` per row):
  - DC component $F(0, 0) = \sum_{x,y} f(x, y) = 4 \times (10 + 20 + 30 + 40) = 400 + 0j$.
- **Executed Parity Check (`verify_hand_math.py`):**
  - `dft_dc_real = 400.0`, `dft_dc_imag = 0.0`.
  - `dft_max_abs_diff_vs_fft2 = 8.286281022897839e-14`.
  - `idft_roundtrip_max_err = 1.0120036884387327e-14`.

---

## 3. Fatima (Member 3) — 2D Convolution & Histogram Equalization

### 3.1 Pure NumPy 2D Convolution (`src/enhancement.py`)

**Formulas:** Output shape satisfies $(N - F + 2P)/S + 1 = N$ for $S=1, P = \lfloor F/2 \rfloor$, and true convolution flips $K$ by $180^\circ$:
$$(I * K)(x, y) = \sum_{i=-P}^{P}\sum_{j=-P}^{P} I_{\text{reflect}}(x+i, y+j)\,K(P-i, P-j)$$

**Border Parity Rule:**
NumPy `np.pad(..., mode="reflect")` mirrors without duplicating edge elements (`d c b | a b c d | c b a`), matching OpenCV `cv2.BORDER_REFLECT_101` (`mode="mirror"` in `scipy.ndimage`).

**Hand-Worked `4x4` Box `3x3` Mean Example (`conv_in`):**
- At center `(1, 1)`, neighbors are `[10,20,30; 50,60,70; 90,100,110]`, mean = `540 / 9 = 60.0`.
- At top-left corner `(0, 0)`, reflect-101 padding forms `[60,50,60; 20,10,20; 60,50,60]`? Wait — row 1 reflects row 1 above row 0 (`[50,60,70]` -> top-left padded `3x3` = `[[60, 50, 60], [20, 10, 20], [60, 50, 60]]`), sum = `390 / 9 = 43.333333`.
- **Executed Parity Check:** `conv_top_left_corner = 43.333333`, `conv_center_1_1 = 60.0`, `conv_max_diff_vs_cv2_reflect101 = 0.0`.

### 3.2 Pure NumPy Histogram Equalization (`src/enhancement.py`)

**Formula (Min-Normalized CDF LUT):**
$$\text{LUT}[k] = \text{round}\!\left(255 \cdot \frac{\text{CDF}[k] - \text{CDF}_{\min}}{N - \text{CDF}_{\min}}\right)$$

**Hand-Worked `4x4` Example (`he_in = 30 * [[0,0,1,1],[1,1,2,2],[2,3,3,4],[4,5,6,7]]`):**
- Counts ($N=16$): level `0`: 2 ($\text{CDF}=2=\text{CDF}_{\min}$), `30`: 4 ($\text{CDF}=6$), `60`: 3 ($\text{CDF}=9$), `90`: 2 ($\text{CDF}=11$), `120`: 2 ($\text{CDF}=13$), `150`: 1 ($\text{CDF}=14$), `180`: 1 ($\text{CDF}=15$), `210`: 1 ($\text{CDF}=16$).
- Denominator $N - \text{CDF}_{\min} = 16 - 2 = 14$.
- For `60`: $255 \times (9 - 2) / 14 = 255 \times 0.5 = 127.5$.
- **Rounding Nuance:** NumPy `np.rint(127.5) = 128` (IEEE-754 round-half-to-even), whereas OpenCV `cv2.equalizeHist` integer arithmetic produces `127` (`he_max_abs_diff_vs_cv2_u8 = 1`), documented and regression-tested in `tests/test_enhancement.py`.

---

## 4. Habiba (Member 4) — Otsu Thresholding, Sobel Gradients & Binary Morphology

### 4.1 Pure NumPy Otsu Thresholding (`src/segmentation.py`)

**Formula:** Maximize between-class variance over thresholds $t \in [0, 255]$:
$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2$$
Defect polarity is applied via $M = (I < t)$ (`uint8 {0, 1}`) when `dark_defects=True` (`thresh` matches `cv2.THRESH_BINARY_INV` dark-foreground convention).
- **Tie-Breaking & Parity:** On an exact 2-intensity bimodal array `{40, 200}`, all $t \in [40, 199]$ tie at maximal $\sigma_B^2(t)$, so midpoint tie-breaking returns `119` (while OpenCV returns the first optimal bin), yielding identical binary masks (`otsu_tex_mask_parity = true`). On continuous/textured EL images with a unique histogram maximum, `abs(t_numpy - t_cv2) == 0` (`tests/test_segmentation.py`).

### 4.2 Pure NumPy Sobel Gradients (`src/segmentation.py`)

Using $G_x$ kernel `[[-1,0,1],[-2,0,2],[-1,0,1]]` and $G_y = G_x^T$ under `reflect` (`BORDER_REFLECT_101`):
- On a `5x5` vertical step edge `[0, 0, 0, 100, 100]`: row 2 response `gx_row2 = [0.0, 0.0, 400.0, 400.0, 0.0]`.
- **Executed Parity Check:** `sobel_gx_max_diff_vs_cv2 = 0.0`, `sobel_gy_max_diff_vs_cv2 = 0.0`.

### 4.3 Pure NumPy Binary Erosion & Dilation (`src/morphology.py`)

**Definitions (Zero-Padded Boundary Matching `cv2.BORDER_CONSTANT=0`):**
$$(A \ominus B)(x,y) = \min_{(i,j)\in B} A(x+i, y+j), \qquad (A \oplus B)(x,y) = \max_{(i,j)\in B} A(x+i, y+j)$$

**Hand-Worked `5x5` Example:**
- Mask has an isolated 1-pixel noise dot at `(0, 0)` and a broken crack across row 2 (`cols 0..1` and `3..4`, 1-pixel gap at `(2, 2)`).
- `binary_erosion_numpy(..., ksize=3, shape="rect")`: completely removes the 1-pixel dot (`erosion_noise_dot_sum = 0`).
- `binary_dilation_numpy(..., ksize=3, shape="rect")`: bridges the 1-pixel gap at `(2, 2)` (`dilation_crack_bridge_center = 1`).
- **Executed Parity Check:** `erosion_exact_parity_cv2 = true`, `dilation_exact_parity_cv2 = true` against `cv2.erode` / `cv2.dilate`.
