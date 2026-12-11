# SolarEye — supplementary technical closure

This is a locally tested corrective release, not evidence that the new real-data studies have run.
The 5 frozen YAML configurations and every core `src/*.py` file are byte-identical to the reviewed
release. Existing frozen scores and the user's executed Colab evidence remain unchanged.

## What is now implemented and tested
- `experiments/complete_spec_evidence.py`: fixed Dev sample (40, seed 42) with eight single-leaf
  changes to frozen C; edge/threshold comparison; morphology size/shape and before/after
  comparisons; task-based resolution/gray-level comparison. The 90% native-IoU criterion is an
  explicitly chosen descriptive threshold, not an industrial or course-mandated threshold.
- Separate frozen Test reproduction: verifies every IoU against saved results; exports count,
  pixels, denominator, area %, grade, component bounding boxes and per-stage times; saves all 20
  failure montages and an unfilled human-review sheet. Test outputs are diagnostic only.
- `experiments/verify_patch_examples.py`: 17 executed hand calculations and reference checks,
  including 3x3/5x5 examples. Otsu tie convention differs from OpenCV (midpoint vs first threshold)
  but the example masks are identical. Erosion padding=1, dilation padding=0; reflect for filters.
  Frequency masks use SciPy's distance grid as an independent reference, IoU uses set arithmetic.
- `experiments/consolidate_experiment_log.py`: preserves 28 original run entries and imports 291
  saved result rows; unknown dates, timing, authors and seed details are explicitly not recorded.
  Imported summaries are not newly executed trials or evidence of personal authorship.
- Frozen manifest guard rejects changed configs rather than overwriting existing hashes.
- Failure diagnosis text corrected: the post-hoc proposed fix used adaptive threshold and reduced
  component size, not Hough; categories remain hypotheses until visually confirmed.

## Verification
44 tests passed locally (including a temporary synthetic end-to-end smoke test). The synthetic
fixture is not MSPS and none of its measurements are saved in the project as real results.
The raw 360 MB MSPS archive is absent; a request to Zenodo failed DNS resolution in this environment.
The original live Colab run (503 images, C 133.94 s, IoU 0.238354) is historical verified evidence.

## Complete the real-data evidence in Colab
Open `SolarEye_Complete_Spec_Colab.ipynb` and upload `SolarEye_Spec_Fixes_Repository.zip`.
Run all cells. A previous validated MSPS directory can be reused; otherwise the official archive
is downloaded, checksum verified and validated. The notebook downloads `SolarEye_Supplementary_Evidence.zip`
containing the new CSVs, plots and log, without the raw dataset. The extra research experiments are
not part of the <10 minute final-pipeline timing gate.

Local equivalent after dataset setup:
```
python -m experiments.verify_patch_examples
python -m experiments.complete_spec_evidence --mode dev --n 40
python -m experiments.complete_spec_evidence --mode test
python -m experiments.consolidate_experiment_log
python -m pytest -q
```

## Remaining gates (do not claim completed)
- Actual MSPS supplementary runs, inspect the plots and interpret their numbers; the edge
  comparison measures sparse boundary proxies against filled masks and should be interpreted as such.
- Human inspection of 20 montages; fill observed causes and stages. Reconcile report and slides with
  genuine new evidence; older report/workbook are historical reviewed release artifacts.
- Full coverage of every possible NumPy operator beyond these 17 checks, including explicit
  OpenCV/scikit-image references where a comparable operator exists; each student hand-checks their
  own implementations. No new authorship claims.
- Some legacy auxiliary report/notebook generators still exceed 95 chars; core and new scripts
  should be audited separately. Historical run metadata cannot be retroactively invented.
- Confirm smoothing comparisons and equivalent spatial/frequency comparisons meet the exact rubric.
- Instructor approval of team size, genuine individual contributions/peer reviews and live defense.
- No GitHub changes. AI helped implement, test and document these corrective scripts.
