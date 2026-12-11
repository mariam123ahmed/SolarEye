# Mariam: technical explanation and individual defense


Assigned role: **Tech Lead & Integration Engineer**.


Trace config dispatch into A/B/C/D. Explain pixel-metric edge cases, common loading, deterministic seeds, complete file headers, and why local tests do not prove CI.


## Canonical review files


- src/pipeline.py

- src/config.py

- src/metrics.py

- src/classical_v2.py

- src/compression.py

- src/packed_masks.py

- src/run_pipeline.py

- src/evaluate.py

- src/demo_io.py

- app/dashboard.py

- .github/workflows/ci.yml


## Hand-worked calculations and executed checks


### MSE

Two squared errors of 4: (16+16)/16=2

Expected: 2

Actual executed result: 2.0

Maximum error: 0

Independent library/reference: hand formula



### PSNR

10 log10(255^2/2)

Expected: 45.12050365203929

Actual executed result: 45.12050365203929

Maximum error: 0

Independent library/reference: hand formula



### IoU and Dice

TP=3, FP=1, FN=1, IoU=3/5, Dice=6/8

Expected: [0.6, 0.75]

Actual executed result: [0.6, 0.75]

Maximum error: 0

Independent library/reference: hand formula



### Ideal transfer

D<=1.5 on a centered 5x5 grid contains 9 points

Expected: 9

Actual executed result: 9.0

Maximum error: 0

Independent library/reference: hand formula



### Butterworth transfer

At D=D0=1 and order 2, 1/(1+1^4)=1/2

Expected: 0.5

Actual executed result: 0.5

Maximum error: 0

Independent library/reference: hand formula



### Gaussian transfer

At D=D0=1, exp(-1/2)

Expected: 0.6065306597126334

Actual executed result: 0.6065306597126334

Maximum error: 0

Independent library/reference: hand formula



### RLE

Row-major runs are 3 zeros,2 ones,3 zeros

Expected: [3, 2, 3]

Actual executed result: [3, 2, 3]

Maximum error: 0

Independent library/reference: hand formula



### RLE inverse

Repeat alternating values with run lengths

Expected: [[0, 0, 0, 1], [1, 0, 0, 0]]

Actual executed result: [[0, 0, 0, 1], [1, 0, 0, 0]]

Maximum error: 0

Independent library/reference: hand formula



## Border policy and algorithm decisions

- Spatial convolution, NumPy median and Sauvola: NumPy reflect equals OpenCV BORDER_REFLECT_101. The optimized median explicitly pads before OpenCV medianBlur.

- OpenCV adaptive threshold uses its own replicate-border policy. It is reported as a library comparison, not falsely claimed to use reflect padding.

- Binary erosion uses neutral outside 1 and dilation outside 0. ROI erosion uses outside 0 intentionally to exclude external borders. FFT multiplication is circular.

- IoU is primary because background pixels dominate. Dice equals pixel F1. Connected-component counts and boxes are predicted measurements; MSPS has no validated physical instance counts, so count error is not claimed.

- Global HE and true convolution have independent tests. OpenCV equalization can differ by one output gray level at floating-point rounding ties.


## Concise defense questions

1. Why are defects foreground 1? They are the dark structures being segmented. Polarity is fixed and raw masks are decoded to {0,1}.

2. Why preserve the baselines? Fixed 127 and Otsu+one 3x3 opening are mandated benchmarks; no ROI or enhancement is added to improve or weaken them.

3. Why use grouped tuning? Crops from related captures may share appearance. Exact hashes alone do not establish independence.

4. Why do some IoUs remain zero? Thin/low-contrast defects can miss the threshold, fall outside ROI or disappear during opening and area filtering.

5. Why can a sharper image score worse? Sharpening amplifies grid texture and noise; higher contrast is not proof of segmentation accuracy.

6. What does PSNR measure here? Recovery of the pre-added-noise EL image, not recovery of an unavailable perfectly clean physical scene.

7. What is a controlled ablation? Change one stage or parameter from a fixed reference and compare on the same images and masks.

8. What may you claim about the new validation split? It is a reserved development validation split, not a newly independent test. It is not evaluated in this snapshot.

9. Does passing local tests prove GitHub CI succeeded? No. The workflow is supplied and compatible locally; a real remote run remains a separate verifiable event.

10. Did these packages prove your authorship? No. Explain and adapt the code, run your own experiments and make genuine commits with independent team review.


## Integration interface

All packages contain source-identical src/, configs/, tests/ and shared experiment scripts. Shared files must not be replaced with divergent copies. Mariam integrates the canonical pipeline; the assigned member reviews their functions. Historical metrics/RLE ownership overlaps are retained; current responsibilities follow the team leader's explicit M03 allocation.


## Suggested branch and commit, not historical actions

Branch: feature/m03-mariam-integration

Commit: feat(integration): review working stages, robustness, CI and lossless mask outputs

These are suggestions only. No student commit, review or merge has been manufactured.