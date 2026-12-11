# SolarEye — Complete CSE281 Defense Questions & Answers (55 Q&As)

**Team:** Mariam (M1 Lead/Metrics/Freq/Integration), Fatma (M2 Data/Restoration/Freq), Fatima (M3 EDA/Enhancement), Habiba (M4 Segmentation/Morphology/Failure)  
**Scope:** Covers architecture, pure-NumPy math derivations, dataset hygiene, parameter choices, ablations, classical limitations, deployment ethics, and individual member accountability.

---

## Section A — Project Scope, Academic Integrity & Architecture (Q01–Q08)

**Q01. Why does SolarEye strictly exclude machine learning and deep learning?**  
CSE281 evaluates mastery of classical Digital Image Processing (spatial/frequency filtering, enhancement, segmentation, morphology, measurement). SolarEye enforces zero ML/DL/neural dependencies in `requirements.txt`, `src/`, `app/`, and CI so every prediction is deterministically explainable pixel-by-pixel via classical mathematics.

**Q02. What is your central research question?**  
How accurately can an explainable, classical-DIP pipeline combining order-statistic restoration, frequency notching, illumination flattening, active-cell ROI isolation, local thresholding, and morphological post-processing detect and quantify real EL defects on MSPS compared to naive global thresholding (Baseline 0 & Baseline 1), while running in `< 10 minutes` on Google Colab CPU?

**Q03. Why did the team consolidate 5–6 specification roles into 4 members, and did you drop any requirements?**  
Pending formal instructor approval, we mapped 100% of mandatory and bonus requirements across Mariam (Metrics, Frequency Masks, Integration, App), Fatma (Data Validation, Restoration, Frequency Filtering, Compression), Fatima (EDA, Spatial Enhancement, Figures), and Habiba (Baselines, Segmentation, Morphology, Failure Analysis) with cross-member peer review so no lead self-merges code.

**Q04. Explain the strict separation between Baselines 0/1 and Pipelines A/B/C.**  
Baseline 0 (`raw < 127`) and Baseline 1 (`otsu_numpy` + single `3x3` rect opening) run directly on raw grayscale images with zero ROI masking, enhancement, or frequency filtering. Isolating them in `src/pipeline.py` prevents post-hoc tuning from artificially inflating baseline reference difficulty.

**Q05. How did you prevent Test-set leakage?**  
We preserved MSPS's official `train/` (`1,004` images -> `dev_manifest.csv`) and `test/` (`503` images -> `test_manifest.csv`) partition, verified `0` ID or SHA-256 hash overlap in `data/validation_report.json` and `tests/test_data.py`, performed all tuning/ablations exclusively on Dev, snapshotted frozen configs into `configs/frozen_manifest.json`, and executed Held-Out Test evaluation once.

**Q06. Why does Pixel Accuracy exceed 90% even for bad EL segmenters?**  
Because MSPS defects cover ~`0.05%` of pixels on average (~`128 px^2` out of `377,600` pixels). Predicting mostly background gives >99% pixel accuracy, making IoU, Dice, Precision, Recall, Area Error (%), and Count Error mandatory.

**Q07. What is the exact mask and image polarity contract?**  
Images load via `cv2` (`BGR`) and convert via `bgr_to_rgb()` before Matplotlib display (`grayscale=True` loads 2D `uint8` `[0, 255]`). Binary masks are strictly 2D `np.uint8` `{0, 1}` where `1` denotes foreground defect. Because `98.27%` (`1,481 / 1,507`) of MSPS samples exhibit darker defect intensity than surrounding silicon, thresholding uses `dark_defects=True` (`I < T`).

**Q08. Why is `INTER_NEAREST` mandatory whenever resizing masks?**  
Bilinear or bicubic interpolation introduces fractional intensities (`e.g., 0.3, 0.7`) and corrupts `{0, 1}` binary semantics; `INTER_NEAREST` preserves exact binary labels (`tests/test_data.py`).

---

## Section B — Dataset Validation & Exploratory Analysis (Fatma & Fatima, Q09–Q18)

**Q09. What discrepancies did your local audit uncover compared to reported MSPS metadata?**  
The MSPS paper/README rounds the count to `1,500`, whereas local archive verification of `MSPS.zip` (`360,415,905` bytes, MD5 `25d8fdaa8c9f2f7cf114d9c1f44c0bce`) proves `1,507` paired `(590, 640, 3)` images (`1,004` train + `503` test) with `R == G == B`, `labels01/` `{0, 1}` masks, `0` corrupt/empty/duplicate pairs, and `98.27%` dark-defect polarity.

**Q10. Why do `26 / 1,507` MSPS samples violate strict dark-defect polarity (`mean(bg) > mean(fg)`)?**  
Some low-contrast cracks or finger/bright artifacts inside dark/vignetted borders have foreground intensity close to or slightly brighter than local cell background, or `contrast_gap < 15`, which we track directly in Failure Analysis.

**Q11. Why do MSPS images exhibit ~6–7% near-zero dark pixels at constant intensity?**  
Each image crops two adjacent monocrystalline cells separated by a dark central vertical inter-cell gap and framed by pitch-black borders and chamfered cell corners. Global Otsu splits dark background borders/gaps from bright silicon instead of separating faint internal micro-cracks from silicon!

**Q12. What did your centered 2D FFT log-magnitude spectra reveal?**  
Strong bright spikes along the vertical frequency axis ($v = W/2$, varying $u$) caused by the periodic horizontal grid busbars (`7` horizontal busbars per cell), plus diagonal/broadband structure from chamfered edges and cracks.

**Q13. What did the spatial-resolution reduction study (`1.0x` down to `0.125x`) establish?**  
High-resolution spatial structure degrades rapidly below `0.5x` for small defects (`1–821 px^2` means `~11 px` average radius — a `1–2 px` wide crack vanishes completely under `0.25x` downsampling). Therefore, SolarEye processes native `(590, 640)` resolution without downsampling!

**Q14. Why does high visual PSNR after gray-level quantization (`256 -> 32` levels) not imply high segmentation IoU?**  
Quantization preserves global brightness structure (reasonable MSE/PSNR), yet collapsing intensities into `<= 16` levels destroys subtle `5–15`-level contrast between hairline cracks and surrounding silicon, collapsing local threshold separability. This *fidelity vs. detectability* distinction drives our preservation of full 8-bit depth prior to segmentation.

**Q15. Explain the deterministic `seed=42` split fallback for external datasets.**  
In `src/data.py:create_dev_test_split()`, when an external dataset lacks official `"train"`/`"test"` folders, we run `np.random.default_rng(42)` group-aware `70/30` splitting (preventing crops from the same wafer splitting across Dev/Test) and remove/reject cross-split duplicate `image_sha256` hashes.

**Q16. Compare the four noise models implemented in `src/data.py`.**  
1) Gaussian $\mathcal{N}(\mu, \sigma^2)$ models electronic thermal readout noise (`add_gaussian_noise`); 2) Salt-and-Pepper (`255`/`0` impulses at density $p$) models hot/dead camera pixels; 3) Multiplicative Speckle $I + I\cdot\mathcal{N}(0, \sigma^2)$ models grain/scattering proportional to signal amplitude; 4) Poisson shot noise (`rng.poisson`) models photon-counting statistics at low EL exposure.

**Q17. How do you guarantee reproducibility of noisy robustness tests?**  
Every noisy sample receives a deterministic per-image/per-seed RNG (`np.random.default_rng(seed + idx)`) so any teammate or instructor running on Windows or Google Colab reproduces exact noisy arrays and PSNR/IoU scores bit-for-bit.

**Q18. Can RGB color channels be dropped safely on MSPS?**  
Yes. Validation verified `R == G == B` identically across all `1,507` images (`max |R - G| = max |G - B| = 0`), confirming true grayscale sensor storage in 3-channel PNG wrappers.

---

## Section C — Metrics, Frequency Domain & Restoration (Mariam & Fatma, Q19–Q30)

**Q19. Why must `compute_mse` cast `uint8` inputs to `float64` before subtraction?**  
Subtracting `uint8` arrays directly in NumPy triggers unsigned modulo-256 wraparound (`100 - 104 = 252` instead of `-4`), producing completely wrong MSE values (`tests/test_metrics.py:test_mse_avoids_uint8_wraparound`).

**Q20. How do `compute_iou` and `compute_psnr` handle degenerate edge cases?**  
When `union == 0` (both GT and prediction empty), IoU and Dice return `1.0` (perfect empty-background agreement; tested in `test_metrics.py`). When `MSE == 0.0` (identical images), PSNR returns `float("inf")`.

**Q21. Explain why Median 3x3 crushed Mean 3x3 under Salt-and-Pepper noise (`d=0.05`).**  
In our `N=20` Dev study (`m3_restoration_study.csv`), `0/255` impulse extremes skew the arithmetic mean severely (`26.86 dB` PSNR), whereas the order-statistic median completely ignores up to 4 extremes inside a 9-pixel window (`45.52 dB` PSNR — an `+18.66 dB` gain!).

**Q22. When does Alpha-Trimmed Mean outperform pure Mean and approach Median?**  
Under hybrid Gaussian + impulse noise (`d=2` trims the lowest 1 & highest 1 extreme values per `3x3` patch, then averages the inner 7), rejecting dual outliers (`[0, 255]`, exact center `100`) while retaining variance reduction across non-impulsive Gaussian pixels (`34.34 dB` on S&P `0.05` and `29.42 dB` on Gaussian $\sigma=25$).

**Q23. How was `median_filter_numpy` vectorized for Colab CPU speed without sacrificing exactness?**  
By padding `uint8` inputs, creating zero-copy `sliding_window_view`, and applying $O(K)$ `np.partition(..., k//2)` instead of $O(K \log K)$ `float64` `np.median` sorting, giving `2x` speedup with bit-exact equality (`np.array_equal == True`) on odd kernels.

**Q24. Explain the Wiener frequency restoration formula implemented in `src/restoration.py`.**  
Using convolution theorem $\hat{F}(u,v) = \frac{H^*(u,v)}{|H(u,v)|^2 + K} G(u,v)$, where $H$ is the shifted PSF OTF and $K$ (`k_reg`) prevents division-by-zero noise amplification at frequencies where $|H(u,v)| \approx 0$.

**Q25. Explain the trade-off across Ideal, Butterworth, and Gaussian frequency filters at varying $D_0$.**  
Ideal LPF has a sharp frequency step (`1 -> 0` at $D_0$), causing spatial **sinc Gibbs ringing** around busbars and borders (`30.36 dB` at $D_0=30$ clean, `34.15 dB` under $\sigma=20$ noise at $D_0=60$). Butterworth ($n=2$, `35.11 dB` at $D_0=60$ noisy) and Gaussian (`34.81 dB` at $D_0=60$ noisy) transition smoothly, eliminating visible spatial ringing.

**Q26. How does `vertical_axis_notch_mask` specifically exploit EL PV physics?**  
Horizontal grid busbars produce concentrated harmonics along $v \approx W/2$ ($u$-axis away from DC). Notching narrow strips (`|v - W/2| <= half_width`) while preserving a DC disk (`D <= dc_radius=8`) attenuates periodic horizontal busbars cleanly without blurring diagonal or vertical micro-cracks!

**Q27. Why did `butterworth_hp` score low PSNR (`~2.5 dB`) against the original image?**  
High-pass filters zero out DC (`H(0,0)=0`) and low-frequency illumination, shifting background intensity toward zero. High-pass outputs are gradient/edge maps rather than intensity reconstructions, so IoU/edge localization—not pixel PSNR—evaluates their utility.

**Q28. Verify spatial vs. frequency equivalence of Gaussian filtering.**  
By the 2D Convolution Theorem, multiplying the centered FFT by Gaussian $H(u,v) = \exp(-D^2 / 2D_0^2)$ equals spatial convolution with a spatial Gaussian of reciprocal width $\sigma_s \propto 1/D_0$ (verified analytically & via `apply_frequency_mask` vs `convolve2d_numpy`).

**Q29. Explain `dft2_numpy` and `idft2_numpy` separable matrix formulation.**  
Constructing $W_M[u,x] = e^{-j2\pi ux/M}$ and $W_N[v,y] = e^{-j2\pi vy/N}$ yields $F = W_M f W_N^T$ (verified to `8.29e-14` max error vs `np.fft.fft2`, with exact DC $F(0,0) = 400$ on our `4x4` test patch and `1.01e-14` IDFT round-trip error).

**Q30. Why did we keep `dft2_numpy` scoped to small verification patches and use `np.fft.fft2` on `590x640` images?**  
Matrix DFT costs $\mathcal{O}(M^2 N + M N^2)$ (~200M ops for `590x640`), whereas FFT costs $\mathcal{O}(MN \log(MN))$, keeping full Test execution well below the 10-minute Colab CPU budget.

---

## Section D — Spatial Enhancement, Border Parity & Segmentation (Fatima & Habiba, Q31–Q44)

**Q31. Explain why `np.pad(..., mode="reflect")` equals `cv2.BORDER_REFLECT_101` and `scipy.ndimage` `mode="mirror"`.**  
`BORDER_REFLECT_101` and NumPy `"reflect"` mirror across the boundary pixel WITHOUT duplicating it (`d c b | a b c d | c b a`), whereas SciPy `"reflect"` duplicates the boundary (`d c b a | a b c d`)! Matching OpenCV required `scipy`'s `"mirror"` mode, verified to `0.0` diff on Sobel and `convolve2d_numpy`.

**Q32. Why did global `histogram_equalization_numpy` perform worst (`0.0010` IoU) in Fatima's enhancement study?**  
Because MSPS images have massive uniform dark/bright regions (`borders` + `silicon`). Global CDF equalization over-stretches quantization noise inside healthy silicon (`roi_intensity_std` jumped from `14.80` to `66.06`), flooding Otsu thresholding with false positives!

**Q33. Why do we flatten illumination (`I / GaussianBlur(I, sigma=35) * 180`) before CLAHE in Pipeline C?**  
Vignetting and uneven EL excitation create smooth intensity gradients where healthy corners are darker than bright cracks near cell centers. Quotient illumination flattening normalizes background brightness before tile-limited CLAHE boosts local crack contrast (`clip_limit=2.0`, `8x8` tiles).

**Q34. Why was `he_max_abs_diff_vs_cv2_u8 = 1` observed on the `4x4` Histogram Equalization test?**  
At normalized CDF fraction `0.5`, $255 \times 0.5 = 127.5$. NumPy `np.rint()` applies IEEE-754 round-half-to-even (`128`), whereas OpenCV `cv2.equalizeHist` integer arithmetic rounds to `127`. Documenting this exact 1-LSB behavior demonstrates numerical rigor.

**Q35. How does pure-NumPy Otsu (`otsu_threshold_numpy`) select $T$, and how are ties handled?**  
It evaluates between-class variance $\sigma_B^2(t) = \omega_0(t)\omega_1(t)(\mu_0(t)-\mu_1(t))^2$ across all bins $t \in [0, 255]$. On continuous EL histograms with a unique peak, `abs(t_numpy - t_cv2) == 0`; on synthetic flat two-value histograms with a plateau, averaging tied indices yields identical binary masks (`otsu_tex_mask_parity = true`).

**Q36. Why did Sauvola local thresholding outperform Global Otsu and fixed thresholding inside Pipeline C?**  
On Dev `N=60` ablations (`m4_ablation_studies_dev.csv`), Sauvola (`w=25, k=0.2`) incorporates local standard deviation $T(r,c) = \mu(1 + k(\sigma/R - 1))$ via integral images, suppressing smooth background gradients and raising Dev IoU to `0.0805` (with `open_close` + `min_area=15`) and **`0.1711`** (with `min_area_px=40`), versus `0.0096` (Otsu) and `0.0210` (Fixed `127`).

**Q37. How does `convolve2d_numpy` verify true convolution vs. cross-correlation?**  
It checks `(N - F + 2P)/S + 1 == N`, flips the kernel by $180^\circ$ (`kernel[::-1, ::-1]`), and matches `cv2.filter2D(..., kernel[::-1, ::-1], BORDER_REFLECT_101)` to `0.0` float error.

**Q38. Why does `extract_active_cell_roi` keep the top 2 bright connected components eroded by `border_margin=13`?**  
Each MSPS image contains 2 silicon PV cells separated by a dark central gap and dark perimeter borders. Thresholding at 40% of 80th-percentile intensity, hole-filling, retaining the top-2 largest components, and eroding by `13 px` completely eliminates dark borders, chamfers, and inter-cell gap false positives!

**Q39. Why is Hough/line-point analysis insufficient alone, and how does `suppress_horizontal_busbars` refine segmentation?**  
Both horizontal busbars and linear cracks trigger Hough lines and Sobel $G_y$ edges. However, busbars are horizontally elongated (`aspect = w/h >= 8.0`, `height <= 6 px`, `width >= 40 px`), whereas real micro-cracks branch diagonally/vertically or form compact dark clusters. Suppressing high-aspect horizontal strips dramatically cuts precision error!

**Q40. Compare Sobel, Prewitt, Roberts, and LoG edge operators in `src/segmentation.py`.**  
Roberts (`2x2`) responds strongly to thin diagonal edges but is highly sensitive to pixel noise; Prewitt weights horizontal/vertical neighbors equally; Sobel adds central `[1, 2, 1]` Gaussian weighting (`0.0` diff vs `cv2.Sobel`); LoG applies Gaussian smoothing before isotropic Laplacian zero-crossings (`convolve2d_numpy`).

**Q41. How does Pipeline C resolve foreground polarity (`dark_defects=True`) automatically vs. raw images?**  
After ROI masking and local Sauvola contrast, `I < T(r, c)` directly flags dark anomalies inside the bright cell active region as `1` without manually inverting grayscale polarity twice.

**Q42. What happens in Ablation `A1_no_enhancement` and why?**  
Without enhancement (`flatten_clahe`), normalized local standard deviation $\sigma(r,c)$ in raw dark-ish silicon is so small that fixed `k=0.2` in Sauvola yields threshold below pixel values (`IoU = 0.0`), proving why adaptive contrast normalization (`flatten_clahe`) and local thresholding are coupled!

**Q43. Explain the ablation finding on `open_close` vs. `close_open`.**  
On `N=60` Dev, `open_close` (`0.0328` at swept settings) marginally beat `close_open` (`0.0319`) because `close_open` bridges noisy speckles together BEFORE opening can remove them, enlarging false-positive blobs.

**Q44. Why did `morph_min_area_px=40` boost Pipeline C Dev IoU from `0.0478` (`min_area=15`) to `0.1494` (and `0.1711` with Sauvola)?**  
Tiny `5–35 px` dark textured cell spots remain after local thresholding even inside healthy silicon, whereas true annotated MSPS defects average `128 px^2` (median `114 px^2`). Pruning blobs `< 40 px` eliminated most remaining false positives while preserving true defect cores (`precision: 0.5051`).

---

## Section E — Morphology Speedup, Failure Analysis, Compression & Deployment (Q45–Q55)

**Q45. Explain the $\mathcal{O}(HW)$ morphological erosion/dilation speedup (`BON-05`).**  
Naive sliding-window rect erosion takes $\mathcal{O}(HW K^2)$ work (`208.227 ms` on `590x640` at `ksize=13`). Using a cumulative 2D integral image `sum[r1, c1] - sum[r0, c1] - sum[r1, c0] + sum[r0, c0]` checks in $\mathcal{O}(1)$ per pixel independent of $K$ (`43.322 ms` — a **`4.81x` speedup** with **`exact_bit_parity: True`** vs `cv2.erode`!).

**Q46. How does `classify_cell_status` implement the experimental defect triage rule?**  
Using ROI-normalized defect area ratio (`area_pct = 100 * defect_px / cell_roi_px`) aligned with MSPS severity cutoffs: `Grade A (Normal)` if `defect_count == 0` or `area_pct <= 0.01%`; `Grade B (Minor Warning)` if `0.01% < area_pct <= 0.10%` and `count < count_warning`; `Grade C (Severe/Reject)` otherwise.

**Q47. Why is an Academic Disclaimer displayed prominently in the app and report?**  
Classical EL image processing measures 2D visual surface pixel area on controlled EL images; it does NOT measure electrical I–V power degradation, thermal hotspots, or field safety compliance, and standard RGB smartphone cameras cannot excite silicon electroluminescence.

**Q48. How does lossless RLE + Huffman compression (`src/compression.py`) work on `{0, 1}` masks?**  
Because `{0, 1}` defect masks are >99% sparse (`0` runs of thousands of pixels), `encode_rle` stores `(shape, first_val, run_lengths)` and canonical Huffman prefix coding maps frequent long/short run lengths into compact bitstrings with lossless bit-exact `decode_huffman_rle` round-trip (`tests/test_compression.py`).

**Q49. What is the main weakness of classical morphology on hairline cracks?**  
Any morphological opening (`3x3`) or minimum-area threshold (`40 px`) that removes background grain simultaneously risks breaking or pruning faint 1-pixel-wide hairline micro-cracks (`min_area_px` trade-off between precision and recall).

**Q50. Why did Pipeline B (`adaptive` without ROI/morphology) still fall far behind Pipeline C?**  
Without `extract_active_cell_roi`, `adaptive` thresholding marks intensity transitions along dark borders, chamfered corners, and the central vertical gap (`IoU = 0.0047`), confirming that domain-specific ROI isolation is as critical as the threshold operator itself.

**Q51. How would you deploy or run unseen-image inference live during defense?**  
Run `python -m src.run_pipeline --config configs/pipeline_c.yaml --input <image_path> --output_dir experiments/results/demo` (no GT required), which outputs the `{0,1}` PNG mask and JSON quantification report (`area_pct`, `defect_count`, `triage_label`, `runtime_s`), OR upload directly into `app/streamlit_app.py`.

**Q52. Why should Colab runtime for the entire frozen Test pipeline remain `< 10` minutes?**  
Vectorized integral-image morphology, slice-indexed Sauvola thresholding, and FFTs allow Pipeline C to process `503` `(590, 640)` images sequentially on a free single-CPU runtime well inside 10 minutes, enabling instant grading reproducibility.

**Q53. If an instructor provides a completely different solar EL dataset with light defects (`white defects on dark background`), what changes?**  
Only the config flag `dark_defects: false` (plus ROI polarity / brightness check if background silicon is dark) — zero code changes needed thanks to explicit contract configuration (`configs/*.yaml`).

**Q54. How are unit tests enforced automatically in CI?**  
`.github/workflows/ci.yml` executes line-length enforcement (`<= 95` chars/line), forbidden ML/DL import scanning, and the full 41-test `pytest` suite (`0` skipped, `0` failed) on every commit and PR.

**Q55. Summarize the biggest lesson learned from transitioning from Baseline 0 to Pipeline C.**  
Indiscriminate global operators (`raw < 127`, global Otsu, global HE) fail (`0.001–0.002` IoU) because physical PV two-cell geometry (black borders, inter-cell gap, periodic busbars, subtle illumination gradients) overwhelms tiny `0.05%` cracks. Combining **spectral busbar suppression + quotient illumination flattening + active-cell ROI + integral Sauvola + morphological pruning** resolves each physical artifact step-by-step with complete mathematical transparency.
