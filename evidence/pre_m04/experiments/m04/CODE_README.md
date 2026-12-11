# SolarEye M4 E13 candidate - additive code delivery

This package does not replace the canonical repository. It contains the new classical study operator, frozen settings, CLI and focused tests. Use the latest verified 973-file canonical release. Its frozen D config must have SHA256 cd1d2e07739e9fa60e92a535f03cc663effe8b2d04b2275bc6cc031c331716aa; the CLI refuses mismatching settings. The candidate source hash is recorded in candidate_freeze.json.

The research recommendation is E13 for MSPS, with its recall tradeoff documented. It is not recommended as a general PVEL-S solution. No GitHub, report or member-package changes are included.

## Single-image inference

Install the canonical requirements.txt in your Python environment. The new operator adds no dependency beyond that environment. Keep the delivered study/ folder together.

```bash
python study/run_inference.py \
  --canonical /absolute/path/to/SolarEye_FINAL \
  --image /absolute/path/to/input.png \
  --output /absolute/path/to/output_mask.png
```

Input is decoded to uint8 grayscale at native resolution. Output PNG is binary 0/255 and matches input dimensions. The internal pipeline contract is {0,1}. Reference masks are never passed to inference. Run on real solar-cell EL images; an arbitrary RGB photograph is not a validated domain.

## Reproduce the bounded study

The accompanying complete experiment evidence package includes all raw metric rows and predictions, so rerunning is unnecessary for review. If intentionally reproducing in a fresh workspace, use this relative layout:

```text
canonical/SolarEye_FINAL/          extracted unchanged canonical archive
study/                            delivered scripts and evidence
study/data/msps/MSPS/              MSPS archive extracted here
study/data/pvel/PVEL_S/PVEL_S/      authors' Kaggle v1 archive extracted here
study/data/pvel/SolarCells/         optional audit data in same archive
study/data/benchmark/              optional benchmark/ELPV overlap copies
```

Download MSPS from https://zenodo.org/records/21549573/files/MSPS.zip?download=1 (MD5 25d8fdaa8c9f2f7cf114d9c1f44c0bce). The original-author PVEL archive is https://www.kaggle.com/api/v1/datasets/download/xiaoyunchen666/dataset-of-solar-cells-defect-segmentation?datasetVersionNumber=1 . Source byte hashes and per-pair hashes are in the audit evidence. Its declared license is Unknown; no redistribution permission is granted by this code package. The mirror with 840/360 split is not interchangeable with the authors' 960/240 split.

The screening manifest, all candidate settings and the final freeze are already supplied. Selection used only MSPS tuning data. Do not modify them after reviewing evaluation scores. Original scripts resolve the canonical project from the relative layout above; the inference CLI accepts any canonical path. The audit script needs the optional comparison sources to reproduce every overlap row; use the supplied final audit manifests if only reproducing pipeline results.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest study/test_candidate.py -q -p no:cacheprovider
# Only for an intentional fresh reproduction, never automatic on import:
python study/select_candidate.py
python study/evaluate_frozen.py
python study/analyze_results.py
```

The evaluator requires the supplied pvel_s_manifest.csv under study/audit/ and source hashes must match. It scores all 240 official test images once and reports the preregistered 215-image screened subset separately. JPEG ground-truth masks are decoded using grayscale >=128, never >0. It preserves native image resolution and uses full-field foreground IoU; no test tuning, oracle ROI, tolerance dilation or favorable sample selection is implemented.

The compact code package contains the focused test and CLI. Full selection/evaluation scripts, numeric data, predictions and audit manifests are in the complete evidence and audit packages. Reproduction commands for the compact code package's test assume the relative canonical location above; single-image CLI accepts --canonical explicitly.

## Code and evidence ownership

AI-assisted implementation/study for SolarEye team review. The existing member ownership packages were not regenerated or reassigned. The team should review this new extension and assign its integration ownership before any later repository merge. Preserve author attribution and the original repository's applicable license when integrating. Dataset rights are separate from code rights.
