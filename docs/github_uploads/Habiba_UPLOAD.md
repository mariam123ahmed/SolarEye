**Historical instructions only. Use docs/M04_UPLOAD.md instead.**

# Habiba: exact GitHub contribution

Batch: batch1. Review ownership: segmentation, morphology, tuning, paired evaluation and failures.

Current branch: `feature/m03-habiba-seg-morph`. Preserve it. Create `feature/m04-habiba-final` from inspected
main `217a9d667881a0d2a3b4a1ce8add22a40b24690d`, after earlier final PRs have merged.
Do not merge stale M3 code wholesale. The shared draft candidate PR #15 is an
integration reference and CI demonstration, not a substitute for student review.

Upload URL after creating your branch:
https://github.com/mariam123ahmed/SolarEye/upload/feature/m04-habiba-final

Repository paths are preserved inside your ZIP. Copy/extract at the repository root.
Only your disjoint changed files are included. Do not upload the ZIP itself to GitHub.
Use `Habiba_files.csv` for exact ADD, UPDATE, KEEP and REMOVE lists with hashes.
Every REMOVE archives obsolete guidance in evidence; it never deletes Git history.

## Commands and dependencies

```bash
git fetch origin
git switch -c feature/m04-habiba-final origin/main
# Apply this member's ZIP at repository root, inspect git diff, then:
python -m pip install -r requirements-app.txt
python -m pytest -q
git add --all
git diff --cached --stat
git commit -m "Complete Habiba's reviewed final segmentation contribution"
git push -u origin feature/m04-habiba-final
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

Required peer reviewer: Fatima and Mariam. This is a requested review, not a claim it happened.
PR title: Complete reviewed final Habiba work package.
PR description: Explain the files changed, linked real CSV/test evidence and
compatibility with the shared contract. Disclose AI assistance and your own review
and reproduced checks. Do not claim the generated material was historically authored
by you or invent reviews, commits or measurements.

Canvas: use the final submission guide. The specification describes a team final
repository, report, presentation and live demo; separate internal M4 ZIPs are review
artifacts. Additional Canvas upload instructions are unavailable and are not invented.

## Exact files to ADD

- `docs/github_uploads/Habiba_UPLOAD.md`
- `docs/github_uploads/Habiba_files.csv`
- `evidence/final/v2_evaluate_experiments_v2_development_validation.json`
- `evidence/final/v2_evaluate_experiments_v2_final_d_legacy_diagnostic.json`
- `evidence/final/v2_figures_failures.json`
- `evidence/final/v2_figures_final.json`
- `evidence/legacy_documentation/Failure_Analysis_Report.md`
- `evidence/m03_snapshot/src/morphology.py`
- `evidence/m03_snapshot/src/segmentation.py`
- `evidence/team_github_m03/main/src/segmentation.py`
- `evidence/v2/final_tuning_console.log`
- `experiments/figures/m4_failure_taxonomy.png`
- `experiments/figures/supplementary/ablation_no_morphology.png`
- `experiments/figures/supplementary/failure_rank_01.png`
- `experiments/figures/supplementary/failure_rank_02.png`
- `experiments/figures/supplementary/failure_rank_03.png`
- `experiments/figures/supplementary/failure_rank_04.png`
- `experiments/figures/supplementary/failure_rank_05.png`
- `experiments/figures/supplementary/failure_rank_06.png`
- `experiments/figures/supplementary/failure_rank_07.png`
- `experiments/figures/supplementary/failure_rank_08.png`
- `experiments/figures/supplementary/failure_rank_09.png`
- `experiments/figures/supplementary/failure_rank_10.png`
- `experiments/figures/supplementary/failure_rank_11.png`
- `experiments/figures/supplementary/failure_rank_12.png`
- `experiments/figures/supplementary/failure_rank_13.png`
- `experiments/figures/supplementary/failure_rank_14.png`
- `experiments/figures/supplementary/failure_rank_15.png`
- `experiments/figures/supplementary/failure_rank_16.png`
- `experiments/figures/supplementary/failure_rank_17.png`
- `experiments/figures/supplementary/failure_rank_18.png`
- `experiments/figures/supplementary/failure_rank_19.png`
- `experiments/figures/supplementary/failure_rank_20.png`
- `experiments/results/bonus_morphology_speedup.csv`
- `experiments/results/failure_analysis/diagnostic_fix_top20.csv`
- `experiments/results/failure_analysis/failure_analysis_top20.csv`
- `experiments/results/failure_analysis/failure_rank_01_MSPS_test_Third__20210509140433_4.png`
- `experiments/results/failure_analysis/failure_rank_02_MSPS_test_First_101_20210706215956_5.png`
- `experiments/results/failure_analysis/failure_rank_03_MSPS_test_First_101_20210707042909_2.png`
- `experiments/results/failure_analysis/failure_rank_04_MSPS_test_Second_103_20210707094753_2.png`
- `experiments/results/failure_analysis/failure_rank_05_MSPS_test_First__20210511165246_3.png`
- `experiments/results/failure_analysis/failure_rank_06_MSPS_test_First__20210511165619_4.png`
- `experiments/results/supplementary/failure_diagnostics_reviewed.csv`
- `experiments/results/supplementary/failure_visual_review.csv`
- `experiments/results/supplementary/morphology_per_image.csv`
- `experiments/results/supplementary/morphology_summary.csv`
- `experiments/v2/candidate_screen_per_image.csv`
- `experiments/v2/candidate_screen_summary.csv`
- `experiments/v2/candidate_screening_manifest.csv`
- `experiments/v2/development_validation/all_per_image.csv`
- `experiments/v2/development_validation/baseline_0_per_image.csv`
- `experiments/v2/development_validation/baseline_1_per_image.csv`
- `experiments/v2/development_validation/execution.json`
- `experiments/v2/development_validation/pipeline_a_per_image.csv`
- `experiments/v2/development_validation/pipeline_b_per_image.csv`
- `experiments/v2/development_validation/pipeline_c_per_image.csv`
- `experiments/v2/development_validation/pipeline_d_per_image.csv`
- `experiments/v2/development_validation/stage_timings.csv`
- `experiments/v2/development_validation/summary.csv`
- `experiments/v2/failure_atlas/development_validation/case_01.png`
- `experiments/v2/failure_atlas/development_validation/case_01_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_02.png`
- `experiments/v2/failure_atlas/development_validation/case_02_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_03.png`
- `experiments/v2/failure_atlas/development_validation/case_03_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_04.png`
- `experiments/v2/failure_atlas/development_validation/case_04_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_05.png`
- `experiments/v2/failure_atlas/development_validation/case_05_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_06.png`
- `experiments/v2/failure_atlas/development_validation/case_06_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_07.png`
- `experiments/v2/failure_atlas/development_validation/case_07_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_08.png`
- `experiments/v2/failure_atlas/development_validation/case_08_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_09.png`
- `experiments/v2/failure_atlas/development_validation/case_09_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_10.png`
- `experiments/v2/failure_atlas/development_validation/case_10_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_11.png`
- `experiments/v2/failure_atlas/development_validation/case_11_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_12.png`
- `experiments/v2/failure_atlas/development_validation/case_12_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_13.png`
- `experiments/v2/failure_atlas/development_validation/case_13_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_14.png`
- `experiments/v2/failure_atlas/development_validation/case_14_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_15.png`
- `experiments/v2/failure_atlas/development_validation/case_15_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_16.png`
- `experiments/v2/failure_atlas/development_validation/case_16_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_17.png`
- `experiments/v2/failure_atlas/development_validation/case_17_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_18.png`
- `experiments/v2/failure_atlas/development_validation/case_18_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_19.png`
- `experiments/v2/failure_atlas/development_validation/case_19_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/case_20.png`
- `experiments/v2/failure_atlas/development_validation/case_20_arrays.npz`
- `experiments/v2/failure_atlas/development_validation/contact_01_10.jpg`
- `experiments/v2/failure_atlas/development_validation/contact_11_20.jpg`
- `experiments/v2/failure_atlas/development_validation/failure_diagnostics.csv`
- `experiments/v2/failure_atlas/legacy_test/case_01.png`
- `experiments/v2/failure_atlas/legacy_test/case_01_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_02.png`
- `experiments/v2/failure_atlas/legacy_test/case_02_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_03.png`
- `experiments/v2/failure_atlas/legacy_test/case_03_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_04.png`
- `experiments/v2/failure_atlas/legacy_test/case_04_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_05.png`
- `experiments/v2/failure_atlas/legacy_test/case_05_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_06.png`
- `experiments/v2/failure_atlas/legacy_test/case_06_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_07.png`
- `experiments/v2/failure_atlas/legacy_test/case_07_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_08.png`
- `experiments/v2/failure_atlas/legacy_test/case_08_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_09.png`
- `experiments/v2/failure_atlas/legacy_test/case_09_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_10.png`
- `experiments/v2/failure_atlas/legacy_test/case_10_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_11.png`
- `experiments/v2/failure_atlas/legacy_test/case_11_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_12.png`
- `experiments/v2/failure_atlas/legacy_test/case_12_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_13.png`
- `experiments/v2/failure_atlas/legacy_test/case_13_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_14.png`
- `experiments/v2/failure_atlas/legacy_test/case_14_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_15.png`
- `experiments/v2/failure_atlas/legacy_test/case_15_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_16.png`
- `experiments/v2/failure_atlas/legacy_test/case_16_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_17.png`
- `experiments/v2/failure_atlas/legacy_test/case_17_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_18.png`
- `experiments/v2/failure_atlas/legacy_test/case_18_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_19.png`
- `experiments/v2/failure_atlas/legacy_test/case_19_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/case_20.png`
- `experiments/v2/failure_atlas/legacy_test/case_20_arrays.npz`
- `experiments/v2/failure_atlas/legacy_test/contact_01_10.jpg`
- `experiments/v2/failure_atlas/legacy_test/contact_11_20.jpg`
- `experiments/v2/failure_atlas/legacy_test/failure_diagnostics.csv`
- `experiments/v2/figures/morphology_shapes.png`
- `experiments/v2/figures/segmentation_m03.png`
- `experiments/v2/final_d_legacy_diagnostic/all_per_image.csv`
- `experiments/v2/final_d_legacy_diagnostic/execution.json`
- `experiments/v2/final_d_legacy_diagnostic/pipeline_d_per_image.csv`
- `experiments/v2/final_d_legacy_diagnostic/stage_timings.csv`
- `experiments/v2/final_d_legacy_diagnostic/summary.csv`
- `experiments/v2/final_full_tuning_per_image.csv`
- `experiments/v2/final_full_tuning_summary.csv`
- `experiments/v2/full_tuning_per_image.csv`
- `experiments/v2/full_tuning_summary.csv`
- `experiments/v2/morphology_per_image.csv`
- `experiments/v2/morphology_summary.csv`
- `experiments/v2/ofat_refinement_per_image.csv`
- `experiments/v2/ofat_refinement_summary.csv`
- `experiments/v2/original_test_reproduction/all_per_image.csv`
- `experiments/v2/original_test_reproduction/baseline_0_per_image.csv`
- `experiments/v2/original_test_reproduction/baseline_1_per_image.csv`
- `experiments/v2/original_test_reproduction/execution.json`
- `experiments/v2/original_test_reproduction/pipeline_a_per_image.csv`
- `experiments/v2/original_test_reproduction/pipeline_b_per_image.csv`
- `experiments/v2/original_test_reproduction/pipeline_c_per_image.csv`
- `experiments/v2/original_test_reproduction/stage_timings.csv`
- `experiments/v2/original_test_reproduction/summary.csv`
- `experiments/v2/refined_c_full_tuning_per_image.csv`
- `experiments/v2/refined_c_full_tuning_summary.csv`
- `experiments/v2/refined_c_ofat_per_image.csv`
- `experiments/v2/refined_c_ofat_summary.csv`
- `experiments/v2/segmentation_per_image.csv`
- `experiments/v2/segmentation_summary.csv`
- `experiments/v2_evaluate.py`
- `experiments/v2_figures.py`
- `experiments/v2_tune.py`
- `experiments/v2_tune_refined.py`
- `experiments/v2_tune_roi_restoration.py`

## Exact files to UPDATE

- `src/segmentation.py`

## Exact files to KEEP unchanged

- `experiments/run_dev_edge_comparison.py`
- `src/morphology.py`
- `tests/test_baselines.py`
- `tests/test_morphology.py`
- `tests/test_segmentation.py`

## Exact files to REMOVE

None in this contribution.
