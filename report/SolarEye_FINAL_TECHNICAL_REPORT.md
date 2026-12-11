
# SolarEye: Classical EL Defect Segmentation

SolarEye: Classical EL Defect Segmentation

Mariam, Fatma, Fatima and Habiba<br/>Alamein International University - CSE281<br/>Final technical white paper - 10 December 2026

Abstract

SolarEye segments dark defects in solar-cell electroluminescence images. On 276 reused MSPS development-validation images, mean foreground IoU rises from 23.7737% for C and 29.9030% for D to 38.6106% for E13. Filtering weak and seam-like regions removes many false positives but sometimes erases real defects. On 215 screened PVEL-S images, E13 trails D by 0.1392 percentage points. We recommend E13 for MSPS review only. Prior inspection and capture overlap rule out a fresh independent test claim.

1. Problem and error costs

The intended user is an EL inspection reviewer who needs a defect mask, an overlay and reproducible image measurements. The input is a native-resolution 8-bit grayscale image. The output is a same-size binary mask plus connected-region areas, boxes and processing time. A false negative can hide a weak crack; a false positive increases inspection effort and can confuse a normal grid line with damage. Pixel IoU directly penalizes missed and excess mask area under severe class imbalance. Image accuracy would be dominated by background pixels.

The work remains within classical DIP. No learned model, pretrained detector or neural segmenter participates in inference, tuning or scoring. Algorithm choices follow measured development comparisons. Original baselines and archived results remain unchanged.

Table 1. Task contract. Physical defect-count error is unavailable because labels are semantic masks.

Input | Output | Primary / supporting metrics
590 x 640, grayscale uint8 | uint8 mask {0,1}; 1 is defect | Per-image IoU; Dice/F1, precision, recall
Native alignment; no mask resizing | 8-connected regions and pixel boxes | FPR/FNR, area error; MSE/PSNR for controlled restoration

# 2. Dataset integrity and image analysis

2. Dataset integrity and image analysis

The supplied MSPS archive has 1,507 aligned pairs with 1,004 original development and 503 original test images. The provider describes rounded counts of 1,500/1,000/500 [1]. The archive checksum matches the supplied source receipt. The project reports measured counts rather than silently dropping the seven additional files. The CC BY 4.0 attribution is retained, and raw data is excluded from Git.

All audited images are 590 x 640 uint8. Annotated defects occupy an average 0.0495% of pixels; median defect area is 155 pixels. Defect mean intensity is below background mean in 98.27% of pairs. Thus dark foreground is broadly appropriate, while contrast and image context still matter.

Figure 1. Executed input, reference mask, histogram, illumination profile and centered Fourier analysis. The dominant cell/background range explains weak global thresholding; periodic structure motivates a directional notch.

![Figure 1](experiments/v2/figures/image_analysis.png)
No exact file or decoded-image duplicates were found. Conservative grouping joins capture stems and near-duplicates using pHash distance <=4 with normalized-thumbnail RMSE <=0.12. There are 73 related groups across the original development/test division. Excluding 95 related development images leaves 633 tuning and 276 grouped development-validation images (seed 20261204). Capture stems are proxies because true panel IDs are unavailable. This reduces leakage risk without proving independence. The reserved set provides development validation, never a newly untouched test set.


# 3. Baselines and complete pipeline architecture

3. Baselines and complete pipeline architecture

Table 2. Both mandatory baselines and A/B/C retain their original frozen files. D is an explicit extension.

Pipeline | Frozen design
B0 | Raw grayscale <127, with no enhancement or ROI.
B1 | Raw Otsu followed by one 3 x 3 opening.
A | Spatial enhancement followed by global/Otsu segmentation and measurements.
B | Noise removal, spatial contrast and local segmentation, then measurements.
C | Median 3; directional FFT notch; illumination flattening + CLAHE; original ROI; Sauvola; morphology.
D | Tuning-selected C-family extension: no pre-smoothing; convex cell ROI, margin 5; Sauvola k=0.22; vectorized refinement.
Figure 2. Shared architecture with intermediate types and ranges. D uses an identity restoration stage for the clean-input configuration. The Fourier image returns to uint8 before enhancement. The critical-k map uses float64 local calculations and a float32 stored response.

D retains the frequency notch (DC radius 8, half-width 2.5), illumination scale 35, CLAHE clip 2 with 8 x 8 tiles, local window 25, rectangular opening and closing of size 3, hole filling and minimum component area 40 pixels. Convex hulls are formed separately for up to two bright cell components. A 5-pixel erosion limits boundary responses. These choices are selected from tuning comparisons rather than altered after validation. The final hysteresis ratio is 1, so the implemented reconstruction reduces to a single threshold for this selected configuration. The extension must not be described as benefiting from threshold growth when it is disabled in effect.

E13 keeps D components whose response upper quartile is at least 0.27. It removes seams spanning over 35% of either axis if area divided by maximum span is below 12 pixels. It closes gaps, fills holes and clips to the image-derived ROI.


# 4. NumPy implementations and mathematical checks

4. NumPy implementations and mathematical checks

Every work package has at least two NumPy operations, independent small examples and library comparisons. The 26 executed verification records include expected output, actual output, error and tolerance. Two additional sampling/quantization checks are in the final regression suite. These checks establish implementation behavior; they do not establish segmentation accuracy on unseen captures.

Table 3. Assigned review ownership follows the documented team roles. AI assistance and student authorship remain distinct.

Review owner | Examples and independent references
Mariam | Shared MSE/PSNR/IoU and transfer masks; small known arrays, scikit-image metrics, closed-form transfer values.
Fatma | NumPy median and alpha-trimmed mean; SciPy/OpenCV under matched borders. Matrix DFT/IDFT versus NumPy FFT.
Fatima | True convolution versus flipped-kernel cv2.filter2D; NumPy histogram equalization versus equalizeHist; sampling/quantization checks.
Habiba | Otsu, Sobel and integral Sauvola versus library masks/statistics; NumPy erosion/dilation versus the same supplied structuring element.
Hand-worked examples

For a 3 x 3 patch [10,20,30; 40,50,60; 70,80,90] and a normalized 3 x 3 mean kernel, the center is 450/9 = 50. Reflect101 padding gives top-left 330/9 = 36.6667. The output width is (N-F+2P)/S+1 = (3-3+2)/1+1 = 3. Zero padding would change the border value and would be an invalid library comparison.

For reference/prediction arrays with TP=3, FP=1 and FN=1: IoU=3/5=0.6 and Dice=6/8=0.75. With two intensity errors of 4 in a 4 x 4 image, MSE=32/16=2 and PSNR=10 log10(255^2/2)=45.1205 dB. The 2 x 2 DFT of [1,2;3,4] is [10,-2;-4,0], and the inverse divides the signed sums by four.

Sauvola uses T=m[1+k(s/128-1)] [3]. Rewriting its dark-pixel inequality gives critical-k=(m-I)/[m(1-s/128)]. The implementation guards the denominator and compares the resulting response with k. NumPy integral sums and OpenCV box filters produce matching threshold masks in the regression tests.

Reflect101 applies to spatial smoothing and local statistics. OpenCV adaptive thresholding uses replication. Binary erosion/dilation use neutral outside values (one/zero respectively); ROI erosion uses zero. FFT filtering is periodic. The NumPy disk and OpenCV ellipse rasterizations differ, so comparisons supply the same kernel rather than assuming their names imply identical shapes.


# 5. Controlled experiments and method selection

5. Controlled experiments and method selection

Table 4. 5,928 preserved course-study records on 24 grouped tuning images. Counts are observations, not independent images.

Completed course study | Per-image records
Restoration | 3456
Frequency | 432
Enhancement | 264
Segmentation | 264
Morphology | 864
Resolution Quantization | 216
Kernel Size | 432
Gaussian noise uses sigma 5, 15 and 30, while salt-and-pepper density is 0.01, 0.03 and 0.08. Seeds are 7, 42 and 2026. The original image is the reference for recovering controlled perturbations; it is not guaranteed noise-free physical truth. Mean, Gaussian, median, min, max, midpoint and alpha-trimmed filters are evaluated with MSE and PSNR. Kernel sizes are 3, 5 and 7. Frequency comparisons cover ideal, Butterworth and Gaussian low-pass filters at cutoffs 15, 35 and 70.

Figure 3. Restoration comparisons on the fixed tuning subset. The noise model changes which filter is useful; suppressing image noise alone does not guarantee better defect IoU.

![Figure 3](experiments/v2/figures/restoration_comparison.png)
Enhancement studies compare negative, log, gamma, stretching, histogram equalization, CLAHE, illumination correction and sharpening under a fixed segmentation setup. Segmentation compares eleven region or boundary responses. Boundary-only gradient scores are labeled as such and are not interpreted as equivalent filled-mask segmentation. Morphology tests rectangle, ellipse and cross elements of sizes 3, 5 and 7.

Method selection first screened directional residual candidates, which were rejected when their full tuning performance was weaker. C-family OFAT comparisons then tested ROI, restoration, enhancement, local window, thresholds and morphology. Prespecified ROI/restoration interactions on 96 tuning images were reused from saved successful execution. Four candidates were confirmed on all 633 tuning images. The selected tuning IoU is 30.5253%; its exact configuration bytes were hashed before validation.


# 6. E13 improves MSPS validation overlap

6. E13 improves MSPS validation overlap

We screened 18 classical variants on 96 tuning images and compared two finalists on 633 tuning images. E13 scored 38.7288% tuning IoU. We froze the operator before reusing the 276-image development validation partition. Each image has equal weight, including empty predictions.

Table 5. Full-field per-image means on the same 276 MSPS images. E13 improves precision but slightly reduces recall relative to D.

Method | Mean IoU | Dice | Precision | Recall | Zero IoU
B0 | 0.1402% | 0.2780% | 0.1414% | 12.5498% | 150
B1 | 0.2048% | 0.4063% | 0.2056% | 24.3101% | 126
A | 0.2958% | 0.5884% | 0.2962% | 60.4014% | 23
B | 0.5303% | 1.0447% | 0.5390% | 27.0395% | 98
C | 23.7737% | 31.8531% | 32.4631% | 51.5690% | 64
D | 29.9030% | 38.6267% | 47.2830% | 54.3362% | 36
E13 | 38.6106% | 49.4050% | 60.1522% | 53.7763% | 40
Figure 4. The direction of the E13 gain reverses on screened PVEL-S. The two populations are evaluated separately.

![Figure 4](experiments/m04/evaluation/paired_performance.png)
E13 adds 8.7076 percentage points over D (group bootstrap 95% interval 6.55 to 11.03 points across 248 proxy groups). Relative gains are 29.12% over D and 62.41% over C. The mean hides 40 zero-overlap cases, four more than D.

PVEL-S [7] is a provisional transfer check. Screening removed 25 train-related images from 240. On the remaining 215, C, D and E13 reach 2.2017%, 4.5330% and 4.3938% IoU. Fixed pixel scales and cell boundaries transfer poorly. The license is unresolved, so images and masks are excluded.


# 7. Ablations, robustness and sampling sensitivity

7. Ablations, robustness and sampling sensitivity

Final controlled ablations use the same 24 tuning images, unchanged frozen parameters and six individual stage removals. The reference mean IoU is 28.24%. Removing the ROI, frequency stage or contrast stage causes a pronounced loss on this subset. Removing hole filling leaves this subset unchanged. Removing closing improves its mean slightly; this exploratory observation does not justify changing the frozen configuration after validation. Results are retained rather than selectively reported.

Figure 5. Controlled final D ablations. The complete CSV includes reference and six effective interventions, 168 observations.

![Figure 5](experiments/v2/figures/ablation_comparison.png)
Figure 6. Final D robustness: 24 images, two noise models, three levels and three seeds, 432 observations. Error bars describe SD of the three seed means.

![Figure 6](experiments/v2/figures/robustness.png)
Gaussian-noise mean IoU decreases from 27.53% at sigma 5 to 16.03% at sigma 15 and 5.61% at sigma 30. Salt-and-pepper means are 26.63%, 26.07% and 20.07% at the three densities. These values expose a substantial Gaussian sensitivity. The clean-input choice to omit smoothing preserves some weak detail but offers limited protection under heavier noise.

The final sampling study keeps masks at native alignment and reconstructs reduced images before inference. A declared 80%-of-native mean-IoU retention rule accepts 0.25 spatial scale as the lowest tested passing scale and 16 gray levels as the lowest tested passing level on this small subset. The 0.125 scale and 8/4-level settings fail that demonstration rule. Quantization effects are nonmonotonic and do not establish an industrial bit-depth requirement.

Fixed E13 stress check on 24 tuning images, mean IoU ± sample SD across three seeds. Gaussian sigma 5, 15 and 30 gives 31.05 ± 0.93%, 19.14 ± 0.83% and 7.47 ± 1.29%. Impulse densities 1%, 3% and 8% give 34.41 ± 2.16%, 32.43 ± 3.31% and 23.93 ± 2.07%. These are separate draws from D. No parameter changed.


# 8. When filtering helps and when it fails

8. When filtering helps and when it fails

Figure 7. Selected MSPS cases. The first two rows illustrate clutter rejection. The third shows why a cleaner mask can miss a defect.

![Figure 7](experiments/m04/evaluation/msps_case_panel_1.png)
On First__20210512015241_1, D includes 4,643 false-positive pixels. E13 leaves one and preserves all 93 true positives. On Second__20210510062200_6, D finds 56 annotated pixels and E13 finds none. The entire target lies inside the ROI, so ROI expansion alone would not fix this miss.

Table 6. Aggregate pixel counts for D and E13 explain the precision gain. They differ from equal-weight image means.

Error source | Evidence | Next controlled check
Weak response | False negatives rise from 26,934 to 27,220 pixels. | Stratify recall by local contrast.
Grid and seams | False positives fall from 452,396 to 86,625 pixels. | Audit long real cracks separately.
ROI truncation | 104 images lose some annotated area before detection. | Compare boundary recall by distance to edge.
Faint narrow defects can disappear while strong border responses survive. The original C and D failure atlas remains in experiments/v2. All proposed checks need fresh development data. We made no post-evaluation changes to the operator.


# 9. Bonus evidence and measured computation

9. Bonus evidence and measured computation

Table 7. Bonus completion is evidence-based. No bonus points are guaranteed.

Evidence | Measured outcome | Interpretation
Automated tests | 191 local tests passed including E13. | Historical Actions run 47445066987 passed. E13 CI pending.
ELPV transfer | 128 fixed endpoint-labeled images; C AUC 0.5856, D AUC 0.6179. | Image-level area ranking only. No pixel masks or segmentation IoU.
Lossless output | 32 predicted masks; pooled RLE 352.24x, Huffman 1212.44x. | Actual headers/tables included; five round-trip trials per codec/image.
Speed | Median operation 42.08x; full D backend 1.166x. | 16 images, nine randomized trials/method; exact output equivalence.
Public demo | Working application and real-image AppTest. Public URL unavailable. | Network/account deployment remains an external gate.
ELPV [2] contains image-level probabilities and cell types. The fixed source-verified subset uses 32 images per cell-type/endpoint-label stratum. D has an image-level AUC interval of 0.5100 to 0.7174 under stratified image bootstrap. Module IDs are unavailable for clustered uncertainty, and earlier ELPV examination exists. These results are transfer evidence, not independent pixel-level segmentation validation. The noncommercial share-alike image license is documented separately from code licensing.

Compression compares actual uint8, bit-packed, RLE and Huffman-RLE files. Sparse or blank masks compress exceptionally well, so a large compression ratio is not an accuracy result. All 640 repeated codec reconstructions match with np.array_equal. The median-filter speedup is an isolated operation result: selected D omits median restoration. The smaller full-D speedup measures equivalent local-statistics and reconstruction backends, not an algorithmic C-to-D comparison.

The complete D run on the original 503-image set takes 115.76 seconds wall time locally, including I/O. Per-image and per-stage timings accompany the CSV. This satisfies the ten-minute bound in the measured Windows CPU environment. Actual execution on a free Google Colab host remains unverified; the supplied CPU notebook and pinned environment enable that final check.

Separately, all 276 E13 validation masks round-trip exactly. Relative to one byte per pixel, pooled RLE reaches 904.38 to 1 and Huffman-RLE 1647.76 to 1 including headers. Sparsity and empty predictions affect both ratios. See e13_codec_bytes.csv.


# 10. Reproducibility, limitations and accountability

10. Reproducibility, limitations and accountability

Install the pinned core/app requirements, run the automated suite, then use python -m src.run_pipeline with the frozen configuration and an input image. The application supports all seven pipelines, optional aligned ground truth, original versus selected pipeline comparison, stage images, spectra, connected regions, measurements, actual codec downloads and processing time. Its experimental review labels use a declared area rule and carry no electrical-quality interpretation. Public deployment remains pending; the real-image application test passed.

Table 8. Ownership follows repository work packages and user-confirmed responsibilities. This table does not assert historical authorship of AI-assisted changes.

Member | Documented review scope | Evidence to understand and review
Mariam | Tech lead and integration | Pipeline/configuration, shared metrics and masks, robustness, CI, compression, UI, reproducibility.
Fatma | Data, restoration and frequency | Dataset audit/splits, shared loader, controlled noise, NumPy restoration/DFT, MSE/PSNR and cutoff studies.
Fatima | Enhancement and image analysis | Point transforms, histogram/convolution, smoothing/sharpening, kernel, resolution and quantization studies.
Habiba | Segmentation, morphology and evaluation | Thresholds/edges, morphology/components, tuning, paired evaluation and forty-case failure evidence.
Repository audit preserves the exact main and member branch trees, PR changes and file/function reconciliation. Fatma's uploaded M3 handoff was documentation only; Fatima's enhancement and Habiba's segmentation/morphology work are retained, while missing integration dependencies are restored. Four disjoint contribution packages are simulated against inspected main and checked by hashes and the test suite. Old foundation PR #2 must be reconciled as superseded, not merged after the final candidate.

Remaining scientific limits include capture grouping by proxies, prior test inspection, selection among many candidates, strong class imbalance, uncertain transfer across sensors and annotation styles, and severe noise/thin-defect failures. No untouched appropriately licensed pixel-annotated external set was established. Future work requires new independent captures and prospective evaluation before further tuning.

AI assistance supported recovery, coding, tests, experimental execution, analysis and document preparation. Each member must review, reproduce and genuinely contribute through their own account. No peer review or instructor approval is fabricated. The four-person team needs documented approval because the specification requests five to six members. Public hosting, actual free-Colab execution, team review and final v1.0 tagging remain explicit release gates. The observed improvement supports a stronger course prototype, while its remaining errors rule out safety certification.

References

[7] Xiaoyun Chen, Dataset of solar cells defect segmentation, Kaggle v1. https://www.kaggle.com/datasets/xiaoyunchen666/dataset-of-solar-cells-defect-segmentation. License unresolved.

[1] S. Zhao, Y. Hao, C. Wang and Q. Li, MSPS: Monocrystalline Silicon Photovoltaic Cell Defect Segmentation Dataset, Zenodo, 2026. doi:10.5281/zenodo.21549573. https://github.com/wch313/MSPS-Dataset. Archive counts verified locally.

[2] S. Deitsch et al., A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery, dataset repository. https://github.com/zae-bayern/elpv-dataset. Source commit 93e82ae507c36b3f2c8227eade8b792fcbefcca6.

[3] J. Sauvola and M. Pietikainen, Adaptive document image binarization, Pattern Recognition, vol. 33, no. 2, pp. 225-236, 2000. doi:10.1016/S0031-3203(99)00055-2.

[4] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed., Pearson, 2018.

[5] N. Otsu, A threshold selection method from gray-level histograms, IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62-66, 1979.

[6] Alamein International University, CSE281 Course Project Specification, supplied official 11-page document, sections 3-8. Course rules take priority over internal milestones.

[7] NumPy, SciPy, OpenCV, scikit-image and Streamlit official documentation. Version pins and tested environment are recorded in requirements*.txt and evidence/final/.

[8] SolarEye repository and executed evidence, https://github.com/mariam123ahmed/SolarEye. Inspected main 217a9d667881a0d2a3b4a1ce8add22a40b24690d. Draft candidate PR #15; no final release tag.

Numerical traceability

The v2 tables use experiments/v2/report_data.json. The E13 comparison uses experiments/m04/evaluation. Run python scripts/check_m04.py to verify paired rows and stored prediction areas. A separate 16-image comparison gives median E13 time 102.74 ms versus 88.55 ms for D. The 1.166x optimization applies only to D.

Appendix A. Executed hand verification

A01. MSE

Two squared errors of 4: (16+16)/16=2. Expected: 2. Actual: 2.0. Maximum absolute error: 0.0; tolerance: 1e-09.

A02. PSNR

10 log10(255^2/2). Expected: 45.12050365203929. Actual: 45.12050365203929. Maximum absolute error: 0.0; tolerance: 1e-09.

A03. IoU and Dice

TP=3, FP=1, FN=1, IoU=3/5, Dice=6/8. Expected: [0.6, 0.75]. Actual: [0.6, 0.75]. Maximum absolute error: 0.0; tolerance: 1e-09.

A04. Ideal transfer

D&lt;=1.5 on a centered 5x5 grid contains 9 points. Expected: 9. Actual: 9.0. Maximum absolute error: 0.0; tolerance: 1e-09.

A05. Butterworth transfer

At D=D0=1 and order 2, 1/(1+1^4)=1/2. Expected: 0.5. Actual: 0.5. Maximum absolute error: 0.0; tolerance: 1e-09.

A06. Gaussian transfer

At D=D0=1, exp(-1/2). Expected: 0.6065306597126334. Actual: 0.6065306597126334. Maximum absolute error: 0.0; tolerance: 1e-09.

A07. Convolution and border

Center sum=450/9=50. Reflect corner sum=330/9.. Expected: [50.0, 36.666666666666664]. Actual: [50.0, 36.666666666666664]. Maximum absolute error: 0.0; tolerance: 1e-09.

A08. Histogram equalization

N=5, CDFmin=2. Mapping 0,1,2,3 to 0,85,170,255. Expected: [[0, 0, 85, 170, 255]]. Actual: [[0, 0, 85, 170, 255]]. Maximum absolute error: 0.0; tolerance: 1e-09.

A09. Negative

255-128=127. Expected: 127. Actual: 127. Maximum absolute error: 0.0; tolerance: 1e-09.

A10. Log

255 log(16)/log(256)=127.5, rounded to 128. Expected: 128. Actual: 128. Maximum absolute error: 0.0; tolerance: 1e-09.

A11. Gamma

255*(64/255)^2=16.0627, rounded to 16. Expected: 16. Actual: 16. Maximum absolute error: 0.0; tolerance: 1e-09.

A12. Contrast stretching

255*(x-0)/(200-0), rounded. Expected: [[0, 128, 255]]. Actual: [[0, 128, 255]]. Maximum absolute error: 0.0; tolerance: 1e-09.

A13. Median

Sorted 3x3 window has eight 100 values, median=100. Expected: 100. Actual: 100. Maximum absolute error: 0.0; tolerance: 1e-09.

A14. Alpha-trimmed mean

Drop lowest 0 and highest 255; seven retained 100s. Expected: 100. Actual: 100. Maximum absolute error: 0.0; tolerance: 1e-09.

A15. Max/min/midpoint

max=255, min=0, midpoint=round(127.5)=128. Expected: [255, 0, 128]. Actual: [255, 0, 128]. Maximum absolute error: 0.0; tolerance: 1e-09.

A16. DFT

Signed 2x2 sums give [[10,-2],[-4,0]]. Expected: [[10, -2], [-4, 0]]. Actual: [[10.0, -2.0], [-4.0, -5.99903913064743e-32]]. Maximum absolute error: 5.99903913064743e-32; tolerance: 1e-09.

A17. IDFT

Inverse signed sums divided by M*N=4. Expected: [[1.0, 2.0], [3.0, 4.0]]. Actual: [[1.0, 2.0], [3.0, 4.0]]. Maximum absolute error: 0.0; tolerance: 1e-09.

A18. Otsu

Any t in [50,199] maximizes between-class variance, same binary mask. Expected: [[1, 1, 0, 0]]. Actual: [[1, 1, 0, 0]]. Maximum absolute error: 0.0; tolerance: 1e-09.

A19. Sobel

Gx=(20+40+20)-(10+20+10)=40; Gy=0. Expected: [40, 0]. Actual: [40.0, 0.0]. Maximum absolute error: 0.0; tolerance: 1e-09.

A20. Sauvola

mu=860/9, sigma=sqrt(83600/9-mu^2), T=78.32133281426059. Expected: 1. Actual: 1. Maximum absolute error: 0.0; tolerance: 1e-09.

A21. Erosion

3x3 solid block eroded by a 3x3 square leaves one center pixel. Expected: 1. Actual: 1. Maximum absolute error: 0.0; tolerance: 1e-09.

A22. Dilation

3x3 solid block dilated by a 3x3 square fills 5x5 field. Expected: 25. Actual: 25. Maximum absolute error: 0.0; tolerance: 1e-09.

A23. Hole filling

One enclosed background pixel fills: 24+1=25. Expected: 25. Actual: 25. Maximum absolute error: 0.0; tolerance: 1e-09.

A24. Geodesic reconstruction

Eight-connectivity grows marker counts 1 to 2 to 3; isolated (0,6) stays zero. Expected: 3. Actual: 3. Maximum absolute error: 0.0; tolerance: 1e-09.

A25. RLE

Row-major runs are 3 zeros,2 ones,3 zeros. Expected: [3, 2, 3]. Actual: [3, 2, 3]. Maximum absolute error: 0.0; tolerance: 1e-09.

A26. RLE inverse

Repeat alternating values with run lengths. Expected: [[0, 0, 0, 1], [1, 0, 0, 0]]. Actual: [[0, 0, 0, 1], [1, 0, 0, 0]]. Maximum absolute error: 0.0; tolerance: 1e-09.

A27-A28. New image-analysis regression examples

Four-level quantization maps [0,42,43,128,255] to [0,0,85,170,255] by rounding the level index then reconstructing its uint8 intensity. Area downsampling of [0,255;255,0] to one pixel yields rounded mean 128; bilinear reconstruction is the constant 2 x 2 value 128. Tests print/assert these expected values.
