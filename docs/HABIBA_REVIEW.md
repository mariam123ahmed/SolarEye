# Segmentation and morphology review (AI-assisted)

This patch corrects specific code issues and adds experimental candidates. It does not establish improved real-data IoU. The team must review, explain, and run the code themselves. Disclose AI assistance in the report per section 8 of the specification.

## M1 — segmentation
- Otsu uses exact cumulative class counts and excludes empty classes. Threshold tie convention: first maximum. A constant image has no separable classes; the baseline deliberately preserves the standard OpenCV behavior.
- NumPy adaptive threshold uses an integral image (summed-area table) with replicate padding. Same OpenCV rounding and C convention, much less work for large windows.
- Inverted EL images have bright defect responses. With positive C, a flat region passes `pixel > mean - C`; negative C requires a positive local contrast. The generic method still supports both signs. Pipeline B now starts at C=-5; the magnitude is a candidate, not a proven best value.
- Baseline configs now describe the actual dark foreground and inversion. Baselines remain unchanged in intent.

## M2 — morphology and integration
- NumPy and OpenCV morphology consistently accept 0/1 or 0/255 masks and output 0/1. Neutral constant borders: erosion=1, dilation=0. Rectangular odd kernels supported.
- Hole filling already worked: retained exterior flood fill. Small object removal already worked; retained it.
- Pipeline C adds a multiscale maximum response candidate (not a final choice); adaptive threshold uses configured local window, contrast margin and response floor. One-pixel closing and small component settings can be evaluated on development data. A/B reject uniform images. Unknown threshold methods now raise an error.
- `src/pipeline.py` is a shared integration file (original owner Mariam); coordinate a reviewed merge. The CLI/demo remains linked to the same pipeline. Grade thresholds for C come from its executable config.

## M3 — experiments and evaluation
- Verify binary prediction values and exact shape before IoU, normalize 255 foreground to 1. Keep IoU definition: intersection / union; both-empty = 1.
- Log TP, FP, FN and IoU for each binary stage. A loss of TP identifies a stage to inspect, not proof of the root cause. Distinguish correct empty predictions from failures.
- `--development-only` runs train/validation studies without opening the official test directory or promoting a deployment configuration. Separate logs for each revision; never overwrite previous results.
- New search options cover finer response thresholds, local window, adaptive margin, multiscale maximum, and minimal morphology. These are hypotheses, not selected using test metrics. Selection remains on internal validation. The official test set was already inspected in earlier work, so any revised score on it must be described as a reused benchmark, not a pristine holdout. For an unbiased final estimate use a genuinely untouched labeled set if available.

## M4 — results
- Results notebook can display development evidence without final test results, respects the experiment directory, and shows stage metrics. Figures include validation stage IoU.
- Original report/slides and archived logs remain provisional historical material. Update them using newly measured data. Do not copy the historical frozen config into the revised project or claim new IoU from old CSVs.

## Hand-worked checks (review before defense)
1. Otsu: patch `[[10,10,200],[10,200,200],[10,10,200]]`; 5 values of 10 and 4 of 200, any threshold 10..199 separates classes. First maximum is 10. Output `[[0,0,1],[0,1,1],[0,0,1]]`.
2. Adaptive threshold: flat 3×3 patch of 180, local mean=180. With C=+5 threshold=175 => foreground everywhere. With C=-5 threshold=185 => no foreground. On a 3×3 patch with a center response 90 and eight zeros, the center mean=10; C=-5 gives threshold=15, so center passes.
3. Dilation: a single center 1 in a 5×5 zero mask with a 3×3 cross becomes a five-pixel cross. Erosion of the original singleton yields an empty mask. A 0/255 input must yield the same output as 0/1.
4. IoU: GT has two pixels and prediction has two pixels, one overlapping. TP=1, FP=1, FN=1; IoU=1/3. If morphology removes the shared pixel, TP decreases by one.

## Commands (run from repository root)
First install requirements and obtain the legitimate MSPS dataset using `python data/download.py` (or use the existing extracted copy). The original data are not bundled. Verify the image/mask pairing and the 1000/500 vs 1004/503 count discrepancy; only use the archive-count override after provenance verification.

PowerShell:
```powershell
python -m pytest -q -W error::RuntimeWarning
$env:MSPS_AUTHOR = 'YOUR_ACTUAL_NAME'
$env:MSPS_EXPERIMENTS_DIR = 'experiments/revision_m3'
python scripts/run_experiments.py --development-only
python scripts/make_figures.py
```
Colab/Linux:
```bash
python -m pytest -q -W error::RuntimeWarning
export MSPS_AUTHOR='YOUR_ACTUAL_NAME'
export MSPS_EXPERIMENTS_DIR=experiments/revision_m3
python scripts/run_experiments.py --development-only
python scripts/make_figures.py
```
If a run is interrupted, choose a new experiment directory rather than mix logs. Before any final run, review validation evidence and freeze the agreed approach; use a new log directory for the full run. See README and specification for report and submission requirements.

Validation in review environment: 39 unit tests passed, including 34 existing and 5 additional tests. No raw dataset was supplied; full experiments, real-data accuracy, Colab performance, GitHub CI and deployment were not verified here. Synthetic checks are unit tests, not dataset evidence.
