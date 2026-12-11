# SolarEye — Release candidate handoff (4 December 2026)

This file supersedes older completion labels. A reference package assembled from supplied team files; not an assertion of student authorship, submission, or guaranteed grade. AI assistance must be disclosed. No GitHub writes or remote deployment were performed.

## Live GitHub audit
Repository: https://github.com/mariam123ahmed/SolarEye. Main head observed `c8708d4` (27 Nov). Mariam `mariam123ahmed`: PR #2 open (metrics/pipeline/evaluate/notebook); Fatma `fatemahayman4`: PR #3–6 merged; Habiba `habiba-abdelwahab`: PR #7–8 merged; Fatima `fatimayasser712-coder`: PR #9 merged but changed-files response empty. No reviews in checked PRs #6, #7, #9, no Actions runs returned. Tags endpoint unavailable; final v1.0 not verified. Main src has config,data,frequency,morphology,restoration,segmentation; metrics,pipeline,enhancement,evaluate,run_pipeline absent. Main root lacks notebooks/report/app. Preserve history; do not replace main wholesale or create artificial commits. PR #2 is https://github.com/mariam123ahmed/SolarEye/pull/2; #9 is https://github.com/mariam123ahmed/SolarEye/pull/9.

## Official rubric closure (spec pages 3–11)
| Criterion | Weight | Evidence / remaining gate |
|---|---:|---|
| Problem and analysis | 10 | EDA notebook, plots and CSV; student interpretation of task-specific resolution/levels pending supplementary run. |
| Data and baselines | 10 | 1,507 pairs, 1,004 Dev / 503 Test; B0/B1 CSV, tests. Raw MSPS not bundled. Confirm label/license source and split integrity. |
| Technical depth | 20 | A/B/C and NumPy code; 17 patch checks; execute real Dev comparison for all required methods, review every NumPy implementation and parity. |
| Experiments | 15 | Existing sweeps/ablations/robustness; supplementary Dev output not supplied. Preserve original metadata gaps; actual date/author/time only if known. |
| Evaluation | 10 | 503-image test CSVs; C IoU 0.238354, SD 0.259043, Dice 0.321622; 20 failures table, only 6 stored montages; run supplementary and inspect all 20. No tuning on Test. |
| Code/reproducibility | 10 | 56 local tests passed; frozen hashes match; remote review and CI pending, legacy auxiliary line length requires check. |
| Report | 10 | Existing 8-page body plus references and updated bonus/status appendix; revise body with students' new evidence and contributions. |
| Presentation/demo | 5 | Existing presentation and app; unseen image and failure-case live demo, Canvas procedure and rehearsal pending. |
| Individual defense | 10 | Each member must actually write/adapt at least two NumPy operations, run at least one experiment, explain whole pipeline, commit under own account, obtain independent peer review. |
| Bonus | up to 5 | Three extra experiments have supplied real-data evidence; CI and public hosting still pending. See BONUS_RESULTS_UPDATE.md. |

## Required actions in order
1. Obtain written approval for 4-member consolidation (spec says 5–6). M1 and M2 are internal checkpoints, not separately graded per official PDF. If Canvas has a separate instruction, follow it.
2. Compare each member's reference ZIP to their branch/main. Personally implement/adapt/review, execute tests, write own explanations. Reconcile PR #2 before any overlapping changes; use meaningful feature PRs and independent reviews. The ZIPs contain current reference versions, not historical M1/M2 snapshots.
3. Download validated MSPS; run supplied Complete Spec notebook against this integrated candidate (not old SHA-locked verification notebook). Save the supplementary evidence ZIP; visually inspect failure cases and interpret Dev results without tuning on Test. Update report, slide claims and RTM. Historical results remain clearly identified.
4. Run local tests; verify GitHub Actions; deploy and test real public demo; save logs and link. Report bonus results as actual bytes and modest AUC, not industrial accuracy.
5. Each member rehearses defense and demonstrates their own work. Verify report PDF and PPTX inside report/, one reproducible run command, no raw data committed, then tag final reviewed commit `v1.0`. Do not tag this incomplete candidate as final before gates close.

## Key commands
```sh
python -m pip install -r requirements.txt
python data/download_dataset.py --dataset msps --out_dir data/raw/msps
python data/validate_dataset.py --data_dir data/raw/msps --out_report data/validation_report.json
python -m pytest -q
python -m experiments.verify_patch_examples
python -m experiments.complete_spec_evidence --mode dev --n 40
python -m experiments.complete_spec_evidence --mode test
python -m experiments.consolidate_experiment_log
python -m src.run_pipeline --config configs/pipeline_c.yaml --manifest data/splits/test_manifest.csv --evaluate --output_dir experiments/results
python -m pip install -r requirements-app.txt
streamlit run app/streamlit_app.py
```
The supplied executed Colab notebook reported final C 133.94 s (503 images); this review ran tests only, not real data. No artificial author/date records or GitHub history.
