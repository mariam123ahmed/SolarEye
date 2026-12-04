# Engineering review and finalization guide

## Main changes in this revision
- Added multiscale detail blending and directional response suppression as optional C candidates; neither is assumed superior until validated. Directional suppression can remove real straight cracks and must be inspected.
- Corrected salt-and-pepper sampling (no duplicate coordinates), consistent file/upload normalization, mask shape checks, binary measurement, inverse-DFT rounding and LoG reference parity. Empty/empty masks receive IoU, precision, recall and F1 of 1; document the convention.
- Development-only baseline comparison, parameter search, unified append-only experiment log, frozen split manifest, frozen-only reproduction, RLE compression checks, extra tests and CI workflow.
- Shared inference entry for demo/CLI, dashboard measurements, optional IoU comparison and timing. The dashboard callback and app construction were tested, not public network deployment.

## Hand-worked review examples (team should independently reproduce)
| Operation | Patch / calculation | Expected |
|---|---|---|
| Mean | 1 through 9, sum 45 / 9 | 5 |
| Median | sorted 1 through 9, middle | 5 |
| Midpoint | (1+9)/2 | 5 |
| Alpha-trimmed | remove 1 and 9; sum 2..8 / 7 | 5 |
| DFT DC | sum of patch 0 through 8 | 36 |
| Butterworth | D=D0, order 2: 1/(1+1^4) | 0.5 |
| Gaussian LP | D=D0: exp(-1/2) | 0.60653 |
| RLE | 0,0,1,1,1,0 | first=0; runs=2,3,1 |
| IoU | A={1,2}, B={2,3} | 1/3 |

Existing tests contain additional hand calculations and OpenCV parity checks. Remaining operations need independently written hand-worked examples in the final report; don't represent this table as covering every operator.

## Parameter rationale and borders
Small kernels preserve minute features better than broad smoothing; compare 3/5/7. CLAHE can reveal local contrast but may amplify texture. Top-hat estimates structures smaller than the structuring element; directional subtraction may reject busbar leakage but also erase defects. Adaptive/local-statistics thresholding addresses uneven lighting; global thresholds provide a reproducible benchmark. Closing connects breaks but may merge distinct objects. Compare ellipse vs rectangle and size 3/5/7. All are hypotheses to test, not conclusions. Spatial filters and gradients use replicate padding; binary morphology uses neutral constant border (1 for erosion, 0 for dilation); frequency FFT uses periodic boundary conditions. Hole filling uses a padded exterior and 4-connected background; components are 8-connected.

## Remaining submission responsibilities
| Requirement | Status |
|---|---|
| Raw dataset, provenance and licence | publisher metadata checked; archive absent, verify counts and masks |
| Three pipelines + baselines | implemented; real results pending |
| Image analysis, resolution, gray levels | runnable script; interpret lowest usable setting after real run |
| Parameter studies, ablations, robustness | runnable; real evidence pending |
| Every NumPy operation hand-worked and library comparison | tests expanded; team must complete and verify all examples |
| Per-image evaluation, worst 20 cases | runnable; human review and causal explanation pending |
| Final runtime <10 min on free Colab CPU | unmeasured on real data |
| Report and slides | earlier draft retained; update figures, methods, results, authors and disclosure |
| Live demo | local app built and callback tested; validate on actual unseen public EL images |
| Bonus | RLE and CI implemented; actual compression ratios and GitHub CI pending |
| Team ownership | record actual names, contributions, PRs and reviewed commits |

## Team contribution worksheet
Use actual member names and actual work. Six roles per specification: lead/integration; data & baseline; enhancement; restoration & frequency; segmentation; morphology & evaluation/demo. For five people combine first two. Each member independently verifies at least two NumPy operations, reports at least one experiment and understands their role. The existing project and this assisted review are not a substitute for the team's own work.

## Report / slides
The PDF and PPTX in report/ are the original provisional report/presentation, NOT updated evidence of this revision. The earlier documentation contains the 1004/503 archive counts; replace with verified counts after data inspection. Update methods with new candidates, results with real logs, failure examples with stage panels and limitations with test exposure and unverified deployment. Disclose that ChatGPT assisted with code review, corrections, candidate methods, tests, experiment instrumentation, demo and documentation. Check actual course rules and take responsibility for every submitted line.
