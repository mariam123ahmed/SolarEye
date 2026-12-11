# SolarEye — independent release review (local only)

**Status: reviewed technical release candidate, not unconditional final submission.** No GitHub connection, push, branch, PR, merge or tag was used during this review.

## Verified in this review
- Original submitted standalone repository ZIP was readable. The previous examiner archive itself passed CRC checks but its nested repository was not a valid ZIP; it has been replaced with a valid reviewed archive.
- Supplied executed notebook has 13 executed code cells and zero error outputs; saved Colab evidence reports 41 passing tests in 2.76 s, 1,507 matched MSPS pairs, no cross-split SHA overlap, and all five YAML hashes matching.
- Reproduced B0/B1/C on the supplied Colab run: mean IoU 0.001099 / 0.001699 / 0.238354; final C wall time 133.94 s (503 test images); combined wall time 184.77 s. A/B and robustness are saved earlier local evidence, not new cloud runs.
- Independent local pytest: 41 passed in 1.57 s. All five frozen hashes remain unchanged. No changes made to core src operators or test assertions.
- Updated PDF: 9 total pages, 8 before References; PPTX: 12 slides; workbook rubric now follows official pp. 10–11 weights. Updated report and slides distinguish actual cloud wall time from saved local compute times.
- New portable notebook uploads the standalone reviewed ZIP rather than cloning a remote repository; syntax checked, not rerun on Colab after these packaging/documentation changes.

## Remaining academic and technical gates (must not be marked complete)
| Requirement | Current evidence | Remaining action |
|---|---|---|
| Spec pp. 1,7: 5–6 students | Four named members | Written instructor approval for exception |
| Spec p. 5: segmentation methods compared on own data | Roberts, Prewitt, Sobel, Laplacian and LoG code exists; not all have real-image IoU comparison evidence | Habiba runs `python -m experiments.run_dev_edge_comparison --n 40` after dataset setup. The new script passed only a synthetic smoke test here. No raw MSPS dataset is packaged. |
| Spec pp. 5–7,11: each member writes >=2 NumPy operations and reports >=1 experiment | Assigned code and parity outputs exist | Each member must personally implement/adapt, hand-check, test, document and explain their own work. AI-assisted drafts do not establish authorship. |
| Spec p. 6: failure analysis | 20-row failure table; six saved failure montages | Review whether stage images and explanations adequately represent every category; additional examples if needed. |
| Spec p. 9: max line length 95 | src/data/tests/app pass; some auxiliary experiment/report generators exceed 95 | Format remaining auxiliary scripts and verify if instructor applies the limit to all scripts. |
| Spec p. 9: reproducibility | Core pins tested in local environment; previous Colab notebook executed successfully | Rerun revised portable notebook if desired; optional Streamlit UI not independently launched here. |
| Spec pp. 9–11: meaningful commits/peer reviews, final tag, defense | Out of scope at user request | Team actions later, no fabricated contribution or approvals. |
| Spec p. 10: unseen-image demo | Saved CLI ran a Dev image | Rehearse on a genuinely unseen EL image; actual live demo and individual defense pending. |

The official specification has no numerical minimum IoU. The observed mean 0.238354 is modest and does not establish industrial readiness. No further tuning on held-out test data is permitted. Similar Dev and Test means do not prove absence of overfitting. The frozen manifest demonstrates current config integrity, not independently dated proof that no tuning ever used Test data. The original experiment author fields are inherited metadata, not proof of human execution. AI assisted code, algorithms, tests, experiments and documentation; actual student work must be established under course rules. Bonus public deployment/CI execution are not independently verified.
