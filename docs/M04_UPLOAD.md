# SolarEye M04 • own-account contributions

All four branches were created from integration/m04-team-reviewed at 217a9d667881a0d2a3b4a1ce8add22a40b24690d. The branch creation added no commits. Each member reviews, changes, tests, commits and pushes only her own work. No proxy uploads or author overrides. All earlier instructions about centralized uploads, removals and package versions are superseded.

## Workflow

1. Use the personal handoff and the matching ZIP. Each ZIP contains changes only. Check the selected branch, your own authenticated GitHub account, Git name and verified email. Never share credentials. Add a meaningful code change, test it and write your report section. Clearly disclose inherited and AI-assisted material.
2. The four branches start from the same incomplete baseline. Test your edits in a separate copy of the complete release before committing. Never copy that entire test directory to a member branch. Include test evidence and remaining risks on the PR. A partial branch may lack shared files. A red check must be investigated and cannot certify the release.
3. Request an independent review from the assigned person. Review the diff, rerun the relevant tests and record real findings. Request changes if behavior or provenance is unclear. Only the reviewer records the actual review.
4. Mariam coordinates staging after reviews. Fatma, Fatima, Habiba, then Mariam is the tested application order for the supplied disjoint ZIPs. Pull requests target staging only. Review history and use the original member commits. Do not squash away individual work or overwrite it with the original candidate. Refresh the matrix and manifest after actual changes.
5. On the integrated staging revision run pip check, pytest, scripts/check_m04.py, VERIFY_BONUS.py and the Streamlit demo. Verify remote CI for the exact SHA. Verify free Colab, public hosting, four-person permission and personal contributions. No main merge or tag is authorized.

## Open pull requests

PR #2 overlaps the foundation and draft #15 overlaps the old integration. Leave both for explicit disposition. PRs #11–14 and all existing team commits stay in history. No force-push, deletion or rewritten authorship.

## Assignments

### Fatma

[Branch](https://github.com/mariam123ahmed/SolarEye/tree/feature/m04-fatma-final) · [Open comparison](https://github.com/mariam123ahmed/SolarEye/compare/integration/m04-team-reviewed...feature/m04-fatma-final?expand=1) · Reviewer **Fatima**

Reconcile the 25 excluded PVEL-S IDs. Check JPEG mask threshold 128 and verify notch symmetry. Contribute a loader or split regression case and explain false duplicate risks.

Run \`python -m pytest -q tests/test_data.py tests/test_restoration.py tests/test_frequency.py\` in the full test copy. Use **M04 | Fatma | Audit MSPS and PVEL-S splits and restore frequency and noise checks** as a draft PR title and adapt it to the work actually performed. Include what changed, personal code, inherited files, test command and outcome, limitations and AI assistance. Request review only after pushing.

### Fatima

[Branch](https://github.com/mariam123ahmed/SolarEye/tree/feature/m04-fatima-final) · [Open comparison](https://github.com/mariam123ahmed/SolarEye/compare/integration/m04-team-reviewed...feature/m04-fatima-final?expand=1) · Reviewer **Habiba**

Recompute a reflected-border convolution by hand. Check contrast and resolution plots against CSV rows. Commit a kernel boundary test and explain why small defects disappear.

Run \`python -m pytest -q tests/test_image_analysis.py tests/test_enhancement.py\` in the full test copy. Use **M04 | Fatima | Reconcile enhancement and spatial analysis evidence** as a draft PR title and adapt it to the work actually performed. Include what changed, personal code, inherited files, test command and outcome, limitations and AI assistance. Request review only after pushing.

### Habiba

[Branch](https://github.com/mariam123ahmed/SolarEye/tree/feature/m04-habiba-final) · [Open comparison](https://github.com/mariam123ahmed/SolarEye/compare/integration/m04-team-reviewed...feature/m04-habiba-final?expand=1) · Reviewer **Mariam**

Trace the quartile threshold and seam rule. Inspect Second__20210510062200_6 and add a geometry boundary test without changing the freeze. Explain the 40 zero overlaps.

Run \`python -m pytest -q tests/test_e13.py tests/test_morphology.py tests/test_segmentation.py\` in the full test copy. Use **M04 | Habiba | Verify frozen E13 segmentation and paired evaluation** as a draft PR title and adapt it to the work actually performed. Include what changed, personal code, inherited files, test command and outcome, limitations and AI assistance. Request review only after pushing.

### Mariam

[Branch](https://github.com/mariam123ahmed/SolarEye/tree/feature/m04-mariam-final) · [Open comparison](https://github.com/mariam123ahmed/SolarEye/compare/integration/m04-team-reviewed...feature/m04-mariam-final?expand=1) · Reviewer **Fatma**

Reconstruct all four packages, review CLI and dashboard errors, add an invalid-upload regression, verify codec metadata, inspect Actions and record real deployment evidence.

Run \`python -m pytest -q tests\` in the full test copy. Use **M04 | Mariam | Integrate E13, CLI, Streamlit, evidence and CI** as a draft PR title and adapt it to the work actually performed. Include what changed, personal code, inherited files, test command and outcome, limitations and AI assistance. Request review only after pushing.
