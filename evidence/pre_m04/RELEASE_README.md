# SolarEye verified final code and evidence release

Rebuilt from the preserved main snapshot and the four unchanged final member ZIPs.
Order: Fatma -> Fatima -> Habiba -> Mariam. All 901 recorded snapshot files matched.
The 51 already completed later workspace changes are documented in
`evidence/release_integration/RECONSTRUCTION_RECEIPT.json`; algorithms and frozen
pipeline configurations were not retuned. No completed experiment was rerun.

## Verified results

176 automated tests passed, zero failures/errors/skips. The complete log and JUnit
record are in `evidence/release_integration/`. The independent saved-evidence gate
passed, including all 1,656 paired confusion-count records and lossless round trips.

On the SAME 276 grouped development-validation images:

| Pipeline | Mean IoU | Mean Dice | Mean precision | Mean recall | Mean seconds/image |
|---|---:|---:|---:|---:|---:|
| C | 0.23773699 | 0.31853100 | 0.32463115 | 0.51568964 | 0.396350 |
| D | 0.29903002 | 0.38626660 | 0.47282955 | 0.54336161 | 0.227677 |

D gains 6.129303 percentage points of mean IoU. This is development
validation, not an untouched test result. The original C 503-image legacy test
result and D's tuning score describe other datasets and are not substituted here.

## Run

```bash
python -m pip install -r requirements-app.txt
python -m pytest -q
python -m streamlit run app/dashboard.py
```

Read `BONUS_ACHIEVEMENTS.md`, `RELEASE_VERIFICATION.json` and the final technical
report. Raw external datasets are excluded and retain their separate source and
license instructions. Supplementary presentation, Colab, defense and submission
artifacts are delivered in following batches. Before final submission place the
delivered slides under `report/`, follow the final merge guide and tag reviewed v1.0.
No public deployment or actual free-Colab run is claimed by this archive.
