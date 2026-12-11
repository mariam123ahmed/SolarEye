**Historical instructions only. Use docs/M04_UPLOAD.md instead.**

# Fatima: exact GitHub contribution

Batch: batch1. Review ownership: enhancement, image analysis, sampling, quantization and spatial comparisons.

Current branch: `FatimaM03`. Preserve it. Create `feature/m04-fatima-final` from inspected
main `217a9d667881a0d2a3b4a1ce8add22a40b24690d`, after earlier final PRs have merged.
Do not merge stale M3 code wholesale. The shared draft candidate PR #15 is an
integration reference and CI demonstration, not a substitute for student review.

Upload URL after creating your branch:
https://github.com/mariam123ahmed/SolarEye/upload/feature/m04-fatima-final

Repository paths are preserved inside your ZIP. Copy/extract at the repository root.
Only your disjoint changed files are included. Do not upload the ZIP itself to GitHub.
Use `Fatima_files.csv` for exact ADD, UPDATE, KEEP and REMOVE lists with hashes.
Every REMOVE archives obsolete guidance in evidence; it never deletes Git history.

## Commands and dependencies

```bash
git fetch origin
git switch -c feature/m04-fatima-final origin/main
# Apply this member's ZIP at repository root, inspect git diff, then:
python -m pip install -r requirements-app.txt
python -m pytest -q
git add --all
git diff --cached --stat
git commit -m "Complete Fatima's reviewed final enhancement contribution"
git push -u origin feature/m04-fatima-final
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

Required peer reviewer: Fatma and Mariam. This is a requested review, not a claim it happened.
PR title: Complete reviewed final Fatima work package.
PR description: Explain the files changed, linked real CSV/test evidence and
compatibility with the shared contract. Disclose AI assistance and your own review
and reproduced checks. Do not claim the generated material was historically authored
by you or invent reviews, commits or measurements.

Canvas: use the final submission guide. The specification describes a team final
repository, report, presentation and live demo; separate internal M4 ZIPs are review
artifacts. Additional Canvas upload instructions are unavailable and are not invented.

## Exact files to ADD

- `docs/github_uploads/Fatima_UPLOAD.md`
- `docs/github_uploads/Fatima_files.csv`
- `evidence/final/v2_final_resolution_experiments.v2_final_resolution.json`
- `evidence/m03_snapshot/src/enhancement.py`
- `experiments/figures/eda_fourier_spectra.png`
- `experiments/figures/eda_resolution_and_quantization.png`
- `experiments/figures/eda_resolution_quantization_samples.png`
- `experiments/figures/eda_typical_vs_difficult_histograms.png`
- `experiments/figures/supplementary/ablation_no_enhancement.png`
- `experiments/results/dev_image_analysis_stats.csv`
- `experiments/results/eda_quantization_study.csv`
- `experiments/results/eda_resolution_study.csv`
- `experiments/results/supplementary/resolution_quantization_per_image.csv`
- `experiments/results/supplementary/resolution_quantization_summary.csv`
- `experiments/v2/enhancement_per_image.csv`
- `experiments/v2/enhancement_summary.csv`
- `experiments/v2/figures/enhancement_comparison.png`
- `experiments/v2/figures/image_analysis.png`
- `experiments/v2/final_resolution_quantization_per_image.csv`
- `experiments/v2/final_resolution_quantization_summary.csv`
- `experiments/v2/kernel_size_per_image.csv`
- `experiments/v2/kernel_size_summary.csv`
- `experiments/v2/resolution_quantization_per_image.csv`
- `experiments/v2/resolution_quantization_summary.csv`
- `experiments/v2/resolution_retention_criterion.json`
- `experiments/v2_final_resolution.py`
- `notebooks/01_image_analysis.ipynb`
- `tests/test_image_analysis.py`

## Exact files to UPDATE

- `src/enhancement.py`

## Exact files to KEEP unchanged

- `experiments/figures/m3_enhancement_histograms.png`
- `experiments/results/m3_enhancement_study.csv`
- `tests/test_enhancement.py`

## Exact files to REMOVE

None in this contribution.
