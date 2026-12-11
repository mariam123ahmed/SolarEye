**Historical instructions only. Use docs/M04_UPLOAD.md instead.**

# Mariam: corrected exact final upload

# SolarEye: corrected final upload and merge guide

Revision: 6 December 2026. This guide supersedes older upload routing. The three other member ZIPs are unchanged. Mariam's corrected ZIP contains repository-relative files, including the final integration additions and this guide. Upload extracted files at repository root, never the ZIP or an enclosing folder.

## Exact source and order

Base commit: `217a9d667881a0d2a3b4a1ce8add22a40b24690d`. The saved base contains 56 files, all checked against the Git blob SHA-1 values returned for that exact commit. Final payloads are compared with SHA-256.

| Order | Member | Package | Repository files |
|---|---|---|---:|
| 1 | Fatma | Fatma_Final_GitHub_Upload.zip | 31 |
| 2 | Fatima | Fatima_Final_GitHub_Upload.zip | 29 |
| 3 | Habiba | Habiba_Final_GitHub_Upload.zip | 181 |
| 4 | Mariam | Mariam_Final_GitHub_Upload.zip, corrected revision | 698 |

Mariam's delta has 691 ADD and 7 UPDATE records. Exact ownership and base-file hashes are in `FINAL_OWNERSHIP.csv`; Mariam's list is in `Mariam_files.csv`. Canonical content hashes are in `FILE_MANIFEST_SHA256.csv`. The accepted implementation, configurations, measurements and report PDF are unchanged. This revision corrects integration metadata, helpers and Mariam's payload.

## Prepare a staging branch

```bash
git clone https://github.com/mariam123ahmed/SolarEye.git
cd SolarEye
git fetch origin
git switch -c integration/m04-team-reviewed 217a9d667881a0d2a3b4a1ce8add22a40b24690d
git push -u origin integration/m04-team-reviewed
```

Keep the canonical release extracted separately as `FINAL_RELEASE`. Its `scripts/apply_final_member.py` reads the authoritative ownership and removal lists. In each member's own clone, create the branch below from the latest staging branch AFTER the previous member's PR has merged into staging.

| Member | New branch | Required review |
|---|---|---|
| Fatma | feature/m04-fatma-final | Mariam |
| Fatima | feature/m04-fatima-final | Fatma and Mariam |
| Habiba | feature/m04-habiba-final | Fatima and Mariam |
| Mariam | feature/m04-mariam-final | Fatma and Habiba |

Reviewers are requested; no review is claimed to have occurred.

## Apply each contribution exactly

```bash
git fetch origin
git switch -c feature/m04-MEMBER-final origin/integration/m04-team-reviewed
python FINAL_RELEASE/scripts/apply_final_member.py --repo . --package DOWNLOADS/MEMBER_Final_GitHub_Upload.zip --member MEMBER
git status --short
git diff --stat
git add --all
git diff --cached --stat
git commit -m "Review and integrate MEMBER final contribution"
git push -u origin feature/m04-MEMBER-final
```

Replace MEMBER with the exact member name in the package argument and lower-case name in the branch. Replace `FINAL_RELEASE` and `DOWNLOADS` with actual paths. If Windows resolves python to the Store alias, use the full installed Python executable path. The helper rejects unreviewed existing-file changes before writing. Do not bypass that check. Open the PR against `integration/m04-team-reviewed`, obtain review and merge in the specified order. The full test suite needs all four staged contributions; do not claim an early isolated branch is complete.

## Exact removals

The helper applies only each member's documented removals and checks the old file hash before removal. It never rewrites Git history. If working manually, remove exactly these repository paths under the stated member's PR:

- Mariam: `M01_WORKSHEET.md`
- Mariam: `REFERENCE_WORK_PACKAGE.md`
- Mariam: `START_HERE.md`
- Mariam: `docs/BASELINE_DESIGN.md`
- Mariam: `docs/DATASET_VALIDATION.md`
- Mariam: `docs/GITHUB_WORKFLOW.md`
- Fatma: `docs/team_milestones/fatma_M03.md`
- Mariam: `evidence/team_github_m03/main/.gitignore`

The extra archived `.gitignore` is replaced by the canonical `.gitignore.reference`. Do not delete either the root `.gitignore` or the preserved reference. Historical versions remain in evidence and Git history.

## Verify and merge the completed staging branch

```bash
python scripts/verify_canonical_manifest.py --repo .
python -m pip install -r requirements-app.txt
python -m pytest -q
git status --short
```

The reconstruction check verifies the exact file set and SHA-256 contents. The prior canonical code and standalone bonus each passed 176 tests; this metadata correction does not rerun optimization experiments or claim a new remote CI result. Once the team has reviewed the complete staging branch, open one staging-to-main PR, inspect any newer main changes, and merge through GitHub. Never force-push main. Do not merge stale PR #2 or use PR #15 as a substitute for individual reviewed contributions.

## Preserve successful GitHub Actions evidence

The unchanged receipt and decoded log in `evidence/final/` retain run 47445066987, job 145432314949, commit `43b3750f6c576c7d19353fd6e3d8370ba98b085a`, and PR #15. The recorded run succeeded with 176 tests. It proves the named historical commit, not a later untested commit. Keep the receipt, log and PR link. Do not rerun optimization experiments to recreate this evidence.

Run: https://github.com/mariam123ahmed/SolarEye/actions/runs/47445066987

PR: https://github.com/mariam123ahmed/SolarEye/pull/15

After final review, add delivered slides under `report/`, follow the final Canvas guide and tag the actual reviewed final commit `v1.0`. Real reviews, meaningful commits, final tagging and submission must not be fabricated. AI assistance is disclosed; ownership here is review responsibility, not proof of historical authorship.
