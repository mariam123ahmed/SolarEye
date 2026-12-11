# SolarEye M4 bounded study: results and recommendation

10 December 2026. New study from the recovered verified 973-file release. The accepted technical report and release are preserved.

## Recommendation

**Select frozen E13 for the MSPS-focused Milestone 4 segmentation implementation, while retaining C and D as unchanged comparison baselines.** E13 improves mean validation foreground IoU from 29.9030% to **38.6106%** on identical samples. This is a measured improvement, but the requested 40%-50% target was not reached. Do not claim universal solar-defect segmentation: external PVEL-S transfer is poor and E13 slightly underperforms D there.

Keep **MSPS as the primary licensed dataset**. PVEL-S is the strongest additional scientific candidate among the audited Kaggle alternatives because it has genuine pixel masks, different polycrystalline texture and a broader defect-size range. Keep its results as a separate provisional external stress test. Its Kaggle license is Unknown; confirm image and mask permissions and parent-module grouping before public dataset adoption or redistribution. BenchmarkELimages remains a useful future multiclass comparator, with its license and binary class mapping unresolved. Do not replace MSPS or pool these datasets to increase the headline score.

## Paired results

Primary metric is the arithmetic mean of each image's **foreground** IoU over the full native image. It is not foreground/background mean-class IoU, pixel accuracy, Dice, or an ROI-cropped score. The same images and ground-truth masks are used for every method within a row group.

| Evaluation set | Images | Frozen C IoU | Frozen D IoU | E13 IoU | E13 minus D |
|---|---:|---:|---:|---:|---:|
| MSPS development validation | 276 | 23.7737% | 29.9030% | **38.6106%** | **+8.7076 pp** |
| PVEL-S screened external subset | 215 | 2.2017% | 4.5330% | **4.3938%** | **-0.1392 pp** |
| PVEL-S entire official test, secondary diagnostic | 240 | 2.4584% | 4.6209% | **4.4961%** | **-0.1247 pp** |

Twenty-five PVEL-S test images were excluded from the primary external subset by the image-overlap screen before scoring because they were related to training images. All 240 were nevertheless evaluated exactly once, and both views are reported. The screened subset has 210 proxy groups; the MSPS evaluation has 248 existing proxy groups. A lack of original module IDs limits independent-population claims.

| Set / method | Mean Dice | Mean precision | Mean recall | Pooled foreground IoU |
|---|---:|---:|---:|---:|
| MSPS C | 31.8531% | 32.4631% | 51.5690% | 9.2763% |
| MSPS D | 38.6267% | 47.2830% | 54.3362% | 5.6461% |
| MSPS E13 | 49.4050% | 60.1522% | 53.7763% | 19.9639% |
| PVEL-S screened C | 4.0961% | 5.7574% | 17.2504% | 0.6200% |
| PVEL-S screened D | 8.1571% | 18.8205% | 20.8634% | 5.3329% |
| PVEL-S screened E13 | 7.9282% | 18.6674% | 20.0628% | 5.2969% |

Pooled IoU weights images by their pixel counts and union areas; mean-image IoU weights images equally. The two are deliberately reported separately. E13's Dice of 49.4050% must not be presented as 49.4050% IoU.

MSPS E13 improves 105 images, degrades six and ties 165; median paired change is zero. A paired group bootstrap (2,000 draws, seed 20261210) gives a 95% mean-difference interval of **+6.5486 to +11.0287 pp**. On screened PVEL-S, 12 improve, six degrade and 197 tie; the interval is **-0.3029 to -0.0219 pp**. These conditional intervals do not remove development-set reuse or unknown panel-level dependence.

## What changed and what failed

E13 inherits D's restoration choice (none), directional FFT notch, illumination flattening/CLAHE, critical-k response, convex ROI, threshold 0.22, opening/closing and original area filtering. After D-style refinement it rejects a connected component if the 75th percentile of its response is below **0.27**. It also rejects a thin field-scale seam when bounding-box height exceeds 35% of image height or width exceeds 35% of image width, and component area divided by maximum span is below **12 pixels**. It then closes/fills and intersects with the image-only ROI. There are no learned models or weights. The original D configuration and implementation are unchanged.

The study investigated 18 new candidates: six opening-by-reconstruction/thin-component combinations with thresholds 0.20/0.24/0.28 and image-derived seam guarding; six long-dark-line ROI suppression settings; and six confidence/geometry settings including expanded ROI. Screening used one randomly selected image per tuning group, 96 images in total, seed 20261210. Two finalists were confirmed on all 633 tuning images. E13 achieved 38.7288% there, compared with D's saved 30.5253%; E14 achieved 37.9055%. Candidate selection and the exact source hash were frozen and saved before evaluation.

Thin reconstruction produced many texture/grid false positives: screening IoU was only 6.1856%-9.9550%. The strongest confidence/geometry candidate reached 37.5048% on the screen; expanded-ROI variants reached 32.5841% and 27.0863%, below their corresponding unexpanded versions. No morphology, ROI or threshold changes were selected after viewing external results. New operator source SHA256: f8f7b6045cb160f2635a5bd1a1f092323cc4d38259d79dfceda33edbb2d2e857.

## Runtime and verification

| Same-host MSPS timing calibration | Mean per image | Median per image |
|---|---:|---:|
| C, same 16 fixed images | 138.775 ms | 131.167 ms |
| D, same 16 fixed images | 92.391 ms | 88.546 ms |
| E13, same 16 fixed images | 103.320 ms | 102.741 ms |

E13 costs approximately 11.8% more than D in that small matched calibration. E13's mean over all 276 new MSPS evaluations was 97.296 ms. On the same 215 PVEL-S images, mean C/D/E13 latency was **481.285 / 360.937 / 350.647 ms**, respectively. Native resolutions differ across datasets, so those two dataset latencies are not a speedup comparison. PVEL-S timing is one call per image/method, in fixed C/D/E13 order; modest differences may reflect noise/cache/order effects and do not establish an E13 speed advantage.

Host: AMD EPYC 9V45, Linux, Python 3.12.16, NumPy 2.3.5, OpenCV 4.13.0, OpenCV threads=1. Timing includes array inference and quantification, excludes image loading and output storage. Completed MSPS candidate evaluation plus the timing calibration took 34.736 s wall time; external evaluation took 295.572 s; combined execution was 330.367 s. Feature-cached candidate screening/confirmation timings are not end-to-end inference latencies.

Eleven focused tests pass, and the executable inference CLI was smoke-tested. All metric rows reconcile with TP/FP/FN/TN, all method/image IDs are unique, and paired image sets match. Saved C/D full MSPS evaluation scores were reused; fresh inference on the 16 calibration samples reproduced their saved confusion counts exactly. The original 972 manifest-listed payload hashes verify with zero unexpected files; the manifest itself is unchanged, preserving the full 973-file release. Existing 176-test and GitHub Actions run 47445066987 / PR #15 evidence was retained as historical evidence, not relabeled as a new CI run.

The new budget was 1,728 screened parameter/image pairs, 1,266 confirmation pairs, 276 new MSPS validation inferences and 720 external inferences, plus 48 small timing calls and one CLI smoke check. No completed optimization sweep or bonus experiment was restarted.

## Failure cases and practical limits

MSPS false-positive pixels per image fell from 1,639.12 to 313.86; true positives fell from 103.92 to 102.89. Precision improved substantially, but faint defects can disappear. E13 has 40 zero-IoU validation images versus D's 36, and 23 empty predictions versus D's 16. The average improves while four additional images lose all overlap. This tradeoff matters if missed-defect recall is the priority.

- MSPS First__20210512015241_1: IoU 1.96% to 93.94%; TP remains 93 while FP falls from 4,643 to one. This illustrates seam/background suppression, not recovery of new defect pixels.
- MSPS Fourth__20210509160357_1: 1.48% to 85.39%; TP stays 76, FP falls from 5,062 to 11.
- MSPS Second__20210510062200_6: 30.11% to zero; a faint rounded true defect was removed. Third__20210509133653_2 falls from 53.14% to 36.53% as true response components are lost.
- MSPS Third__20210509134440_2 and Third__20210509135849_3 remain zero-IoU failures. Border responses remain while faint narrow annotations are missed. Across validation, inherited ROI excludes at least some GT in 104 images; this study did not solve that boundary problem.
- PVEL-S 0001 and 0007: all methods have zero IoU and zero GT coverage by their computed ROI. The visual review shows defects near dark/border portions while textured bright areas produce false responses.
- PVEL-S 0187: D 15.89%, E13 5.07%; a long true crack loses support under confidence/shape suppression. PVEL-S 0008 falls from 17.88% to 10.10%.
- PVEL-S 0070: D ROI covers only 15.89% of the inactive-region GT and IoU is 6.75%; 0149 reaches about 24.90% IoU despite 80.00% ROI coverage, because local thresholding largely captures edges/texture rather than the filled inactive region.

PVEL-S E13/D ROI retains only 30.04% of GT on average and none on 46 of the 215 screened images. For the 91 images with >10% GT area, E13 mean recall is only 5.295% and IoU 4.894%. The dark-area/bright-ROI assumption and local-window segmentation are major transfer limitations. Fixed inherited kernel/area settings, 512/1024 resolution changes, coarse annotation bands and heterogeneous crystal texture also limit compatibility. These observations are post-freeze diagnostics, not additional tuning.

The existing 276-image validation set had already been examined in earlier work. Selection stayed in the tuning partition, but the development data and failure themes were not prospectively unseen. PVEL-S was not tuned on in this study; the current evaluation makes it observed data for any future work. A future redesign requires a new grouped, untouched evaluation set rather than repeated optimization against these results.

## Milestone 4 adoption boundaries

Adopt E13 as an additive, separately named classical candidate for the current MSPS task, with the six degraded cases and recall tradeoff documented. Retain D as a reproducible reference. Do not call the candidate a validated general solar-cell segmenter, and do not freeze external-generalization claims at these scores.

Keep all existing MSPS evidence, robustness, ablation, ELPV classification transfer, exact compression and speed achievements. Their source files, configurations and report remain untouched. No GitHub action, member-package regeneration, canonical ZIP rebuild or accepted-report rewrite was performed. This package is ready for team review before any later integration.

For the final dataset set: MSPS primary; PVEL-S provisional external stress benchmark if its permissions are resolved; BenchmarkELimages future conditional comparator after class/license/source-overlap work. Reject SolarCells as independent ELPV transfer evidence and SolarCells-S's augmented split as a clean new test. Thermal module-outline datasets and PVEL-AD boxes do not replace pixel-level EL defect ground truth. Detailed provenance, mask decoding, overlap rows and license findings are in the separate dataset audit.

Source attribution for the MSPS case figure: MSPS, Zenodo record 21549573, https://zenodo.org/records/21549573, CC BY 4.0, https://github.com/wch313/MSPS-Dataset. Crops and overlays were produced for this study. No unlicensed external source image or ground-truth mask is redistributed. PVEL-S origin: Chen et al., DOI 10.32604/cmc.2024.058063 and the original-author Kaggle v1 dataset; see dataset audit for links and permission limitations.
