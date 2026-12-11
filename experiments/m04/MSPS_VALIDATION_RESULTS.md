# SolarEye M4 - completed MSPS validation comparison

E13 was selected only on the existing 633-image tuning partition, then frozen before this evaluation. It reaches **38.6106% mean per-image foreground IoU**, compared with accepted frozen D's **29.9030%** on the identical 276-image development-validation set: **+8.7076 percentage points**. The 40%-50% aspiration was not reached.

| Pipeline | Mean foreground IoU | Mean Dice | Mean precision | Mean recall |
|---|---:|---:|---:|---:|
| Frozen C, saved canonical scores reused | 23.7737% | 31.8531% | 32.4631% | 51.5690% |
| Frozen D, saved canonical scores reused | 29.9030% | 38.6267% | 47.2830% | 54.3362% |
| E13, new frozen candidate | 38.6106% | 49.4050% | 60.1522% | 53.7763% |

E13 improves IoU on 105 images, degrades six, and ties 165. Median paired IoU change is zero: the gain is concentrated in images with removed false positives. A paired cluster bootstrap over the 248 existing proxy groups (2,000 draws, seed 20261210) gives a 95% interval of **+6.5486 to +11.0287 percentage points** for the mean difference. It is conditional development evidence, not an unbiased estimate on an untouched test population.

Mean false-positive pixels per image fall from 1,639.12 to 313.86. Mean true positives fall from 103.92 to 102.89. E13's extra confidence and seam-shape rejection trades a small amount of recall for substantially fewer false positives. Thin or faint true defects can still be rejected. The inherited ROI and opening remain, so their known missed defects are not solved.

Runtime comparison uses a new small, fixed 16-image same-host calibration; historical latency is not compared across machines. Mean CPU inference time was C 138.775 ms, D 92.391 ms and E13 103.320 ms. E13 therefore costs about 11.8% more than D on those 16 samples. Its mean over all 276 new evaluations was 97.296 ms. Array inference includes feature preparation and quantification, excludes file loading, and uses one OpenCV thread. This is a single-call calibration, not a distribution across repeated runtime trials.

Validation masks, fields of view and metric definitions were not changed. C/D's completed full validation experiments were not rerun; their saved per-image scores were joined by exact image ID. Fresh inference on only the 16 calibration images reproduced the saved C/D TP/FP/FN/TN counts exactly. Eleven focused tests pass for candidate budget, mask contract, confidence removal, seam removal, ROI confinement, determinism, uniform inputs and frozen source hashes.

The full external transfer study is a separate result. Do not infer cross-dataset improvement or final release integration from this memorandum. The accepted technical report, four member packages, GitHub, MSPS partitions and all completed bonus evidence remain unchanged.
