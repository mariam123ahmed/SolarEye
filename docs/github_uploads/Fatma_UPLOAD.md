**Historical instructions only. Use docs/M04_UPLOAD.md instead.**

# Fatma: exact GitHub contribution

Batch: batch1. Review ownership: data loading/validation/splitting, noise, restoration and FFT filtering.

Current branch: `fatemahayman4-M3`. Preserve it. Create `feature/m04-fatma-final` from inspected
main `217a9d667881a0d2a3b4a1ce8add22a40b24690d`, after earlier final PRs have merged.
Do not merge stale M3 code wholesale. The shared draft candidate PR #15 is an
integration reference and CI demonstration, not a substitute for student review.

Upload URL after creating your branch:
https://github.com/mariam123ahmed/SolarEye/upload/feature/m04-fatma-final

Repository paths are preserved inside your ZIP. Copy/extract at the repository root.
Only your disjoint changed files are included. Do not upload the ZIP itself to GitHub.
Use `Fatma_files.csv` for exact ADD, UPDATE, KEEP and REMOVE lists with hashes.
Every REMOVE archives obsolete guidance in evidence; it never deletes Git history.

## Commands and dependencies

```bash
git fetch origin
git switch -c feature/m04-fatma-final origin/main
# Apply this member's ZIP at repository root, inspect git diff, then:
python -m pip install -r requirements-app.txt
python -m pytest -q
git add --all
git diff --cached --stat
git commit -m "Complete Fatma's reviewed final data loading/validation/splitting contribution"
git push -u origin feature/m04-fatma-final
```

Full-suite success applies after all four packages are integrated. The current
checked suite and exact count are in evidence/v2/final_integration_tests.xml.
Before Mariam's integration PR, main lacks shared modules; earlier PRs are reviewed
as staged dependencies and receive full-suite verification on the combined integration.
Merge order: Fatma, Fatima, Habiba, Mariam. Do not force-push or merge PR #2 afterward.
Shared loaders: Fatma; shared metrics/configuration/classical_v2.py: Mariam.
No member carries a second incompatible copy of another member's source file.

Review the actual CSVs assigned in the file manifest. New final D evidence and
M03 evidence have different frozen configurations. The course-study 5928 rows
are completed, not proposed experiments. Reproduce selected methods and hand
examples; rerun entire sweeps only when necessary. Counts are pixels/components,
not validated physical defect instances.

Required peer reviewer: Mariam. This is a requested review, not a claim it happened.
PR title: Complete reviewed final Fatma work package.
PR description: Explain the files changed, linked real CSV/test evidence and
compatibility with the shared contract. Disclose AI assistance and your own review
and reproduced checks. Do not claim the generated material was historically authored
by you or invent reviews, commits or measurements.

Canvas: use the final submission guide. The specification describes a team final
repository, report, presentation and live demo; separate internal M4 ZIPs are review
artifacts. Additional Canvas upload instructions are unavailable and are not invented.

## Exact files to ADD

- `docs/github_uploads/Fatma_UPLOAD.md`
- `docs/github_uploads/Fatma_files.csv`
- `evidence/m03_snapshot/src/restoration.py`
- `evidence/original_reference/live_repository/docs/team_milestones/fatma_M01.md`
- `evidence/original_reference/live_repository/docs/team_milestones/fatma_M02.md`
- `evidence/team_github_m03/Fatma/src/morphology.py`
- `evidence/team_github_m03/Fatma/src/segmentation.py`
- `evidence/team_github_m03/Fatma/tests/test_morphology.py`
- `evidence/team_github_m03/Fatma/tests/test_segmentation.py`
- `evidence/team_github_m03/main/docs/team_milestones/fatma_M03.md`
- `evidence/team_github_m03/main/src/restoration.py`
- `evidence/team_github_m03/main/tests/test_restoration.py`
- `experiments/figures/m3_restoration_comparison.png`
- `experiments/figures/supplementary/ablation_no_restoration.png`
- `experiments/results/m3_restoration_study.csv`
- `experiments/v2/dataset_audit.csv`
- `experiments/v2/dataset_protocol.json`
- `experiments/v2/development_tuning_manifest.csv`
- `experiments/v2/development_validation_manifest.csv`
- `experiments/v2/figures/frequency_cutoffs.png`
- `experiments/v2/figures/restoration_comparison.png`
- `experiments/v2/near_duplicate_candidates.csv`
- `experiments/v2/restoration_per_image.csv`
- `experiments/v2/restoration_summary.csv`
- `experiments/v2_prepare.py`

## Exact files to UPDATE

- `data/README.md`
- `data/validation_report.json`
- `src/frequency.py`
- `src/restoration.py`
- `tests/test_frequency.py`
- `tests/test_restoration.py`

## Exact files to KEEP unchanged

- `data/download_dataset.py`
- `data/splits/.gitkeep`
- `data/splits/dev_manifest.csv`
- `data/splits/test_manifest.csv`
- `data/validate_dataset.py`
- `src/data.py`
- `tests/test_data.py`

## Exact files to REMOVE

- `docs/team_milestones/fatma_M03.md`: superseded active document; historical copy is retained.
