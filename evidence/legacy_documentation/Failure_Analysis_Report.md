# SolarEye — Held-Out Test Failure Analysis Report (`Top-20 Worst Cases`)

**Primary Owner:** Habiba (Member 4 — Segmentation, Morphology & Measurement)  
**Supporting Lead:** Mariam (Member 1 — Evaluation & Pipeline Instrumentation)  
**Source Data:** [`failure_analysis_top20.csv`](../experiments/results/failure_analysis/failure_analysis_top20.csv)  
**Montage Visualizations:** `experiments/results/failure_analysis/failure_rank_01..06_*.png` & `experiments/figures/m4_failure_taxonomy.png`

---

## 1. Taxonomy Breakdown Across Worst 20 Held-Out Test Cases

Out of `503` held-out test images, the 20 lowest-IoU predictions of frozen **Pipeline C** (`IoU = 0.0000`) were assigned four provisional categories by numerical heuristics; human review of all 20 is pending. Across all 503 images, 115 have zero IoU.

| Failure Category | Count | Share (%) | Mean Contrast Gap | Primary Root-Cause Stage | Representative Image ID |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`busbar_border_or_noise_false_positives`** | **8** | **40%** | `21.9 – 73.8` | Enhancement / Segmentation (`flatten_clahe` + Sauvola + busbar filter) | `MSPS/test/First__20210511165246_3` (`pred_area=7167`) |
| **`partial_overlap_or_fragmented_crack`** | **6** | **30%** | `29.4 – 75.2` | Morphology (`3x3` opening / `min_area_px=40` breaks thin cracks) | `MSPS/test/First_101_20210707042909_2` |
| **`missed_subtle_defect_false_negative`** | **4** | **20%** | `31.8 – 61.8` | Segmentation (`Sauvola k=0.2` threshold too strict for diffuse defect) | `MSPS/test/Third__20210509140433_4` (`pred_area=0`) |
| **`low_contrast_or_bright_defect`** | **2** | **10%** | `-8.4 – +6.5` | Polarity Contract (`dark_defects=True`) & Contrast | `MSPS/test/First__20210511165619_4` (`contrast_gap=-8.4`) |

---

## 2. Most Frequent Failing Stage & Detailed Root-Cause Diagnosis

1. **Primary Failing Stage — Segmentation + Horizontal Busbar/Noise Leakage (8/20 = 40%):**
   - Inspecting `failure_rank_04` (`Second_103_20210707094753_2`), `failure_rank_05` (`First__20210511165246_3`, `7,167` predicted px vs `75` GT px), reveals textured silicon background darkening and fractured horizontal busbar fragments whose bounding-box aspect ratio drops below `8.0` (so `suppress_horizontal_busbars` passes them through as compact segments) or whose dark edge bands sit just inside `border_margin=13`.
2. **Secondary Failing Stage — Thin Hairline Fragmentation & Area Pruning (6/20 + 4/20 = 50%):**
   - Diffuse or thin linear defects (`contrast_gap` `30–60`) produce either zero pixels (`pred_area_px=0` on 4 images) under fixed Sauvola (`k=0.2`) or small disconnected fragments pruned by `min_area_px=40`.
3. **Polarity Exception (`contrast_gap <= 6.5`, 2/20 = 10%):**
   - `First__20210511165619_4` exhibits negative contrast gap (`-8.4`), meaning its annotated defect pixels are slightly *brighter* than surrounding silicon — a structural limit of single-polarity dark thresholding (`98.27%` MSPS compliance).

---

## 3. Complete Top-20 Worst Test Cases Table

| Rank | Image ID | IoU | GT Area (px) | Pred Area (px) | Contrast Gap | Illum Range | Assigned Category |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `MSPS/test/Third__20210509140433_4` | 0.0000 | 96 | 0 | 31.82 | 198.0 | `missed_subtle_defect_false_negative` |
| 2 | `MSPS/test/First_101_20210706215956_5` | 0.0000 | 63 | 1533 | 6.53 | 208.0 | `low_contrast_or_bright_defect` |
| 3 | `MSPS/test/First_101_20210707042909_2` | 0.0000 | 276 | 154 | 75.17 | 202.0 | `partial_overlap_or_fragmented_crack` |
| 4 | `MSPS/test/Second_103_20210707094753_2` | 0.0000 | 28 | 675 | 27.59 | 170.0 | `busbar_border_or_noise_false_positives` |
| 5 | `MSPS/test/First__20210511165246_3` | 0.0000 | 75 | 7167 | 21.91 | 211.0 | `busbar_border_or_noise_false_positives` |
| 6 | `MSPS/test/First__20210511165619_4` | 0.0000 | 126 | 0 | -8.40 | 186.0 | `low_contrast_or_bright_defect` |
| 7 | `MSPS/test/First__20210511163713_1` | 0.0000 | 144 | 362 | 43.23 | 197.0 | `partial_overlap_or_fragmented_crack` |
| 8 | `MSPS/test/First__20210511163934_1` | 0.0000 | 102 | 2775 | 73.83 | 194.0 | `busbar_border_or_noise_false_positives` |
| 9 | `MSPS/test/First_102_20210705190218_1` | 0.0000 | 112 | 1598 | 17.46 | 218.0 | `busbar_border_or_noise_false_positives` |
| 10 | `MSPS/test/First__20210511165631_2` | 0.0000 | 297 | 284 | 56.99 | 177.0 | `partial_overlap_or_fragmented_crack` |
| 11 | `MSPS/test/First__20210511171720_4` | 0.0000 | 186 | 40 | 55.85 | 194.0 | `partial_overlap_or_fragmented_crack` |
| 12 | `MSPS/test/Second__20210510083201_3` | 0.0000 | 189 | 981 | 41.59 | 170.0 | `busbar_border_or_noise_false_positives` |
| 13 | `MSPS/test/Second__20210510080335_2` | 0.0000 | 126 | 0 | 40.64 | 166.0 | `missed_subtle_defect_false_negative` |
| 14 | `MSPS/test/Second__20210510082617_1` | 0.0000 | 182 | 0 | 61.82 | 192.0 | `missed_subtle_defect_false_negative` |
| 15 | `MSPS/test/Second_104_20210706001625_1` | 0.0000 | 224 | 314 | 29.43 | 197.0 | `partial_overlap_or_fragmented_crack` |
| 16 | `MSPS/test/Second_104_20210705130214_5` | 0.0000 | 273 | 2490 | 19.54 | 205.0 | `busbar_border_or_noise_false_positives` |
| 17 | `MSPS/test/First__20210511170447_2` | 0.0000 | 192 | 3308 | 31.20 | 182.0 | `busbar_border_or_noise_false_positives` |
| 18 | `MSPS/test/Second__20210510083310_1` | 0.0000 | 277 | 0 | 52.24 | 175.0 | `missed_subtle_defect_false_negative` |
| 19 | `MSPS/test/Second__20210510083357_3` | 0.0000 | 182 | 729 | 49.25 | 177.0 | `busbar_border_or_noise_false_positives` |
| 20 | `MSPS/test/Second__20210510094334_2` | 0.0000 | 510 | 83 | 48.97 | 167.0 | `partial_overlap_or_fragmented_crack` |

---

## 4. Proposed Classical Improvement *(Separate Diagnostic Experiment Only)*

**Concrete Proposed Fix:** Replace rigid Sauvola threshold & `min_area_px=40` with localized **adaptive thresholding** (`block_size=31, c_offset=14.0`, `min_area_px=20`) while retaining the existing horizontal busbar suppressor (no Hough in this diagnostic) so subtle diffuse cracks (`Ranks 1, 13, 14, 18`) are recovered without keeping `7,000+ px` background blocks.

- **Verification on the 20 Worst Cases (`diagnostic_fix_top20.csv` — strictly separated from frozen test reporting):**
  - Frozen Pipeline C on Top-20 Worst Cases: `mean IoU = 0.000000`
  - Diagnostic Proposed Fix on Top-20 Worst Cases: `mean IoU = 0.008630`
  - **Honesty Note:** Global frozen Test metrics remain strictly unmodified (`0.238354` mean IoU across all `503` held-out images); this diagnostic is reported purely as a post-hoc scientific insight for future classical DIP iterations.
