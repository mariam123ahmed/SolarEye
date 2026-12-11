# SolarEye M4 dataset audit

10 December 2026. This is a new study memorandum, not a replacement for the accepted technical report. The 973-file canonical release is unchanged (archive SHA256 c7f1854866b9c831eba3c1a2ec6dafe352798f06d71e1bdab8d6054c8e62baf0).

## Decision

**PVEL-S from the original authors' Kaggle v1 is the strongest additional scientific evaluation candidate among the audited Kaggle options.** It provides genuine defect-region masks, a different acquisition/texture domain, and both cracks and large inactive regions. Use it as a separately reported, provisional external transfer study. Its declared license is **Unknown**: no unconditional public redistribution or final dataset adoption is justified yet. Retain MSPS as the licensed primary benchmark; resolve the PVEL-S image and annotation permissions before distributing it in the final project.

## Candidate comparison

| Dataset | Pixel target and verified scope | License finding | Decision |
|---|---|---|---|
| PVEL-S, authors' Kaggle v1 | 1,200 aligned grayscale-image / binary-region-mask pairs, 960 train + 240 test; all pairs decoded | Kaggle API: Unknown; archive contains no license file | Select for provisional external evaluation; permission and parent-module grouping remain blockers |
| PVEL-S, Yao Zhang mirror | Metadata describes older 840/360 partition of the same 1,200-image derivative; archive not downloaded | Unknown | Do not combine as independent data or mix split definitions |
| SolarCells, same authors' archive | 190 actual pairs, 152/38; web-sourced monocrystalline EL images | Unknown; web-image provenance incomplete | Reject as independent extension: 22 near matches to the existing 128-image ELPV bonus subset |
| SolarCells-S, same archive | 180 actual augmented pairs, 144/36; source describes 36 originals | Unknown | Reject: 28 cross-split near-match pairs; tiny original population |
| BenchmarkELimages, latest 20221008 | Genuine indexed multiclass masks; all 72 official test pairs decoded; repository also has older versions and augmented training data | No LICENSE/COPYING file anywhere in pinned current tree; paper license is not automatically the dataset license | Strong annotation comparator, conditional future external benchmark; explicit semantic mapping and source-license confirmation needed |
| Kaggle photovoltaic-system-thermography | Metadata and JSON file list confirm module/array polygon annotations and thermal imagery | Uploader declares CC0; upstream images come from multiple sources | Wrong target: module outlines/conditions, not within-cell EL defect pixels |
| Kaggle photovoltaic-system-o-and-m-inspection | Thermal/RGB drone material for module extraction and mapping; metadata/file listing inspected | Uploader declares MIT; PV-Hawk's code is MIT, which alone does not settle every source image right | Wrong target and modality for the frozen EL segmentation task |
| PVEL-AD | Original source specifies 40,358 bounding boxes and object-detection evaluation | Repository code has Apache-2.0, plus dataset access procedure | Detection boxes are not defect masks; PVEL-S is a separately annotated derivative |
| ELPV | Image-level defect probabilities only | Existing noncommercial/share-alike data terms retained | Preserve the completed classification transfer bonus; do not score segmentation IoU |

## Measured size and contrast

Measurements use native resolution; no mask resizing or evaluation ROI from annotations. Local contrast = mean grayscale in an 11x11 dilation ring outside the mask minus mean inside the defect. Positive means a darker defect. This statistic is descriptive and mixes local edge and region effects.

| Collection | Samples measured | Mean defect area | Median defect area | Mean local contrast (0-255 levels) | Mean fraction of GT retained by 3x3 opening |
|---|---:|---:|---:|---:|---:|
| MSPS, accepted existing audit | 1,507 | 0.04947% | 155 pixels | Existing global darkness result: 98.27% darker than background; local-ring statistic not recomputed | Not recomputed |
| PVEL-S official test | 240 | 16.72155% | 0.85831% | 57.849 | 99.032% |
| PVEL-S screened external subset | 215 | 18.58367% | 1.06831% | 61.193 | See per-image manifest |
| SolarCells official test | 38 | 7.35380% | 4.58536% | 18.610 | 99.775% |
| SolarCells-S augmented test | 36 | 5.05150% | 3.57226% | 18.636 | 99.637% |
| BenchmarkELimages latest test, union of CSV defect classes | 72 | 2.49237% | 0.84057% | 16.917 | 73.058% |

PVEL-S dimensions are 512x512 or 1024x1024 (train: 99/861, test: 33/207). Its official test spans 0.03805%-80.36995% defect area and has no empty masks. Large inactive areas dominate its mean area; the median is much smaller. It is not an easier substitute for MSPS microdefects, and a higher score there would not establish improvement on MSPS. Benchmark test has four empty defect masks and substantially thinner or more fragmented targets; its morphology sensitivity differs.

## Annotation quality and decoding contract

PVEL-S/SolarCells/SolarCells-S labels are grayscale-in-three-channels JPEGs. Channels match exactly. JPEG compression introduces values near 0 and 255, so **foreground is fixed as grayscale >=128**, established before pipeline evaluation. All audited masks have zero pixels strictly between 32 and 224; decoding thresholds within that gap therefore agree. Using mask >0 would incorrectly count compression noise. Pair dimensions and stems were checked for every pair; source image and mask SHA256 values are retained.

Six predetermined PVEL-S training examples were visually inspected. Labels follow crack traces and filled inactive areas rather than bounding rectangles. Some boundaries cover a band around the visible crack. This supports real region annotation, but does not establish pixel-perfect physical truth. No independent double annotation, annotator agreement score, or original labeling protocol was available to verify. The audit's morphology-retention statistic measures mask geometry, not annotation correctness.

BenchmarkELimages supplies manually drawn RGB annotations and indexed masks, with a per-version class CSV. Intrinsic wafer features, ribbons, busbars and background must remain negative for a defect detector. The 20221008 CSV has indices 0-28: 13 features and 16 entries called defects, including measurement artifacts and brightening. This audit's descriptive union is {10,11,12,13,14,15,16,17,18,19,20,23,25,26,27,28}; it is not a validated equivalence to MSPS's binary defect ontology. Crack-only or physical-dark-defect evaluation requires a preregistered mapping and separate results. Never binarize all nonzero labels.

## Overlap and independence

Decoded: PVEL-S 1,200; SolarCells 190; SolarCells-S 180; MSPS 1,507; latest Benchmark test 72; existing ELPV subset 128. Screen = SHA256 file and decoded bytes, plus all eight rotation/flip variants at 32x32 using pHash Hamming <=4 **and** normalized intensity RMSE <=0.12. These are conservative candidate relationships, not proof of original panel identity.

- No exact file or decoded duplicate groups were found in that combined decoded pool.
- PVEL-S has 25 train/test near-match pairs involving 25 test images. Those groups are excluded before scoring the primary external subset: 215 images in 210 proxy groups remain. Five test/test near-match pairs remain grouped for uncertainty estimation. All 240 official test images will also be scored once and reported as a secondary diagnostic, so exclusion effects are visible.
- SolarCells shares 22 near matches with the existing ELPV 128 subset: 17 train and five test. Its claim of being an independent external benchmark would be false.
- SolarCells-S has 28 train/test and 30 test/test near-match pairs, consistent with its augmentation/provenance concern.
- No PVEL-S cross-dataset exact/near match was found against MSPS, the audited Benchmark test, SolarCells, SolarCells-S or the existing ELPV subset. This does not rule out shared acquisition sources or undetected crops.
- Benchmark's authors explicitly disclose ELPV and CWRU source images. Current and older Benchmark versions share 2,157 image blobs across the 20220723/20221008 trees, so versions must not be pooled as independent datasets. Full decoded Benchmark-training overlap was outside this bounded audit.
- The additional rotation/flip screen found no related pair crossing the existing MSPS tuning/validation partitions. Existing partitions and all completed experiments are preserved.

The recovered historical ELPV path is not valid in today's repository layout. For overlap screening only, the same 128 filenames were recovered from pinned current commit bee233a57db7a5794afa5abdf4fc4f07051e562b under src/elpv_dataset/data/images. No ELPV pipeline experiment was rerun or historical evidence altered. This screening does not assert byte identity to every historical source image. Fingerprints cannot prove module independence where parent IDs are missing.

## Compatibility and adoption conditions

Classical SolarEye inference accepts native uint8 grayscale arrays, and predictions must retain their input dimensions. PVEL masks decode to {0,1}; the additional data need a separate loader because the JPEG labels use a different intensity contract. Frozen C/D kernel sizes and D's maximum component area are inherited unchanged, even at 1024x1024. This is a deliberate transfer test and can penalize large-region segmentation. No scale adaptation is selected using the external test.

Keep MSPS, all bonus achievements and their original claims. Add PVEL-S only with source/version attribution, license confirmation, the paired manifest, grouped overlap exclusions, native-resolution foreground IoU and a clear statement that panel-level independence remains unverified. Request lossless original masks and parent capture/module IDs if adopting it as a final public benchmark. No raw external image or ground-truth mask is redistributed in this audit package.

## Sources and provenance

Accessed 10 December 2026. API metadata snapshots were inspected directly; compact factual extracts and response hashes are included in the package.

1. Original author dataset and current description: https://www.kaggle.com/datasets/xiaoyunchen666/dataset-of-solar-cells-defect-segmentation ; API https://www.kaggle.com/api/v1/datasets/view/xiaoyunchen666/dataset-of-solar-cells-defect-segmentation
2. Older mirror: https://www.kaggle.com/datasets/yaozhang01182010/dataset-of-solar-cells-defect-segmentation
3. Chen et al., 2025, dataset-origin paper, DOI 10.32604/cmc.2024.058063: https://www.techscience.com/cmc/v82n1/59241/html
4. Benchmark author repository, pinned commit 768b5e78596b429829b6b7aceb0ce4ac7b07788d: https://github.com/TheMakiran/BenchmarkELimages ; class mapping in dataset_20221008/ListOfClassesAndColorCodes_20221008.csv
5. PVEL-AD author source: https://github.com/binyisu/PVEL-AD
6. Existing ELPV source: https://github.com/zae-bayern/elpv-dataset
7. Thermal comparison metadata: https://www.kaggle.com/datasets/marcosgabriel/photovoltaic-system-thermography and https://www.kaggle.com/datasets/marcosgabriel/photovoltaic-system-o-and-m-inspection ; upstream tool https://github.com/LukasBommes/PV-Hawk

The source paper's neural-network scores are not reproduced or used as SolarEye results. This audit is a scientific suitability assessment, not a grant of data rights.
