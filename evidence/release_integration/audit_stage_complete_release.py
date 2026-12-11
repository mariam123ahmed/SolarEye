"""Audit preserved measurements and stage the canonical/bonus deliverables."""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release_complete_20261205"
REPO = OUT / "repository"
BONUS = OUT / "bonus_repository"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report_data = json.loads((REPO / "experiments/v2/report_data.json").read_text())
    for rel, expected in report_data["evidence_sha256"].items():
        assert sha(REPO / rel) == expected, f"Saved evidence hash differs: {rel}"
    valid = pd.read_csv(REPO / "experiments/v2/development_validation_manifest.csv")
    all_rows = pd.read_csv(REPO / "experiments/v2/development_validation/all_per_image.csv")
    summaries = pd.read_csv(REPO / "experiments/v2/development_validation/summary.csv")
    results = {}
    for pipeline in ["pipeline_c", "pipeline_d"]:
        rows = all_rows[all_rows.pipeline == pipeline].set_index("image_id")
        assert len(rows) == 276 and rows.index.is_unique
        assert set(rows.index) == set(valid.image_id)
        assert rows.protocol.eq("grouped_development_validation").all()
        metrics = {}
        for metric in ["iou", "dice", "precision", "recall", "runtime_s"]:
            value = float(rows[metric].mean())
            stored = summaries[(summaries.pipeline == pipeline) & (summaries.metric == metric)]
            assert len(stored) == 1 and abs(value - float(stored.iloc[0]["mean"])) < 1e-12
            assert abs(value - report_data["validation"][pipeline][metric]["mean"]) < 1e-12
            metrics["mean_" + metric] = value
        results[pipeline] = {"n": len(rows), **metrics}
    c = all_rows[all_rows.pipeline == "pipeline_c"].set_index("image_id")
    d = all_rows[all_rows.pipeline == "pipeline_d"].set_index("image_id")
    paired_delta = float((d.iou - c.iou).mean())
    assert abs(paired_delta - report_data["paired_change"]["mean_iou_delta"]) < 1e-12
    speed = pd.read_csv(REPO / "experiments/v2/speed_per_image.csv")
    speed_summary = json.loads((REPO / "experiments/v2/speed_summary.json").read_text())
    for metric in ["operation_speedup", "full_pipeline_speedup"]:
        assert abs(float(speed[metric].median()) - speed_summary[metric]) < 1e-12
    trials = pd.read_csv(REPO / "experiments/v2/speed_trials.csv")
    assert len(speed) == 16 and trials.pixel_equivalent.all()
    assert trials.groupby(["image_id", "method"]).size().eq(9).all()
    pipeline_trials = trials[trials.method.isin(["pipeline_numpy", "pipeline_opencv"])]
    assert pipeline_trials.groupby("image_id").output_sha256.nunique().eq(1).all()
    compress = pd.read_csv(REPO / "experiments/v2/compression_summary.csv")
    compression = {}
    for record in compress.to_dict("records"):
        assert abs(record["raw_bytes"] / record["file_bytes"] - record["pooled_ratio"]) < 1e-9
        compression[record["codec"]] = {
            "images": int(record["images"]), "ratio_including_headers": record["pooled_ratio"],
            "raw_bytes": int(record["raw_bytes"]), "encoded_file_bytes": int(record["file_bytes"])}
    external = pd.read_csv(REPO / "experiments/v2/elpv_transfer_summary.csv")
    external_all = external[external.type == "all"].set_index("pipeline")
    testsuite = ET.parse(REPO / "evidence/release_integration/complete_suite.xml").getroot().find("testsuite")
    tests = {key: int(testsuite.attrib.get(key, 0)) for key in ["tests", "failures", "errors", "skipped"]}
    assert tests == {"tests": 176, "failures": 0, "errors": 0, "skipped": 0}
    pdf = pymupdf.open(REPO / "report/SolarEye_FINAL_TECHNICAL_REPORT.pdf")
    pdf_text = "\n".join(page.get_text() for page in pdf)
    md_path = REPO / "report/SolarEye_FINAL_TECHNICAL_REPORT.md"
    md = md_path.read_text(encoding="utf-8")
    for value in ["23.77", "29.90", "6.13", "176", "5,928"]:
        assert value in pdf_text and value in md, f"Report claim missing: {value}"
    # GitHub resolves Markdown image URLs relative to report/, unlike the PDF builder.
    md = re.sub(r"(!\[[^\]]*\]\()(experiments/[^)]+)(\))", r"\1../\2\3", md)
    md_path.write_text(md, encoding="utf-8")
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):
        assert (md_path.parent / target).exists(), f"Report image is missing: {target}"
    freeze = json.loads((REPO / "experiments/v2/pipeline_d_freeze.json").read_text())
    verification = {
        "release": "SolarEye final complete integration, 2026-12-05",
        "status": "verified_code_report_and_bonus_evidence",
        "base_commit": "217a9d667881a0d2a3b4a1ce8add22a40b24690d",
        "merge_order": ["Fatma", "Fatima", "Habiba", "Mariam"],
        "automated_tests": tests, "saved_evidence_files_hash_verified": len(report_data["evidence_sha256"]),
        "frozen_pipeline_d_config_sha256": freeze["config_sha256"],
        "validation_protocol": "Same 276 grouped development-validation images; per-image macro means; not untouched testing.",
        "validation": results, "paired_iou_delta": paired_delta,
        "saved_group_bootstrap_ci95": [report_data["paired_change"]["ci95_low"], report_data["paired_change"]["ci95_high"]],
        "compression": compression,
        "speed": {"images": 16, "trials_per_method_per_image": 9,
                  "standalone_median_operation_speedup": speed_summary["operation_speedup"],
                  "full_pipeline_median_speedup": speed_summary["full_pipeline_speedup"],
                  "pixel_equivalence_verified": True,
                  "caveat": "Final D omits median filtering; standalone median speedup is not the full-pipeline gain."},
        "external_elpv": {"images": 128, "original_c_image_level_roc_auc": float(external_all.loc["original_c", "roc_auc"]),
                          "final_d_image_level_roc_auc": float(external_all.loc["improved_d", "roc_auc"]),
                          "pixel_iou_available": False},
        "report": {"path": "report/SolarEye_FINAL_TECHNICAL_REPORT.pdf", "pages": len(pdf),
                   "numerical_claims_reconciled": True},
        "member_archives_regenerated": False, "completed_experiments_rerun": False,
        "remaining_blockers": [
            "Public hosted demo has no currently verified deployment URL.",
            "Google Colab execution itself has not yet been externally verified.",
            "Student review, meaningful individual commits, the v1.0 release tag and Canvas submission remain human/team actions.",
            "Validation is grouped development evidence; physical instance-count labels and a new untouched test set are unavailable."],
        "following_delivery_batches": ["Final slides", "Final Colab notebook", "Demo bundle and deployment status",
                                       "Four defense packages", "GitHub merge guide", "Canvas guide", "Rubric audit"]}
    (REPO / "RELEASE_VERIFICATION.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    readme = f"""# SolarEye verified final code and evidence release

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
| C | {results['pipeline_c']['mean_iou']:.8f} | {results['pipeline_c']['mean_dice']:.8f} | {results['pipeline_c']['mean_precision']:.8f} | {results['pipeline_c']['mean_recall']:.8f} | {results['pipeline_c']['mean_runtime_s']:.6f} |
| D | {results['pipeline_d']['mean_iou']:.8f} | {results['pipeline_d']['mean_dice']:.8f} | {results['pipeline_d']['mean_precision']:.8f} | {results['pipeline_d']['mean_recall']:.8f} | {results['pipeline_d']['mean_runtime_s']:.6f} |

D gains {paired_delta*100:.6f} percentage points of mean IoU. This is development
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
"""
    (REPO / "RELEASE_README.md").write_text(readme, encoding="utf-8")
    bonus_readme = f"""# Completed bonus evidence

These are measured achievements, not a promised grade. The specification caps
the bonus at up to 5% in total; the instructor decides eligibility.

| Achievement | Executed evidence | Scope |
|---|---|---|
| Automated tests and CI | 176 newly passing integrated tests; archived successful 176-test GitHub CI run | Archived CI receipt names its exact earlier commit; it is not a new remote release check. |
| Lossless final-mask compression | 32 images, 128 serialized files, decoded arrays verified | RLE {compression['rle']['ratio_including_headers']:.6f}:1; Huffman {compression['huffman']['ratio_including_headers']:.6f}:1; ratios include headers. |
| Speed optimization | 16 identical images, nine trials/method/image, exact output equality | Median full-D gain {speed_summary['full_pipeline_speedup']:.6f}x. Standalone median operation {speed_summary['operation_speedup']:.6f}x; final D omits that median stage. |
| Second dataset | Same fixed 128 ELPV images, 64 positive and 64 negative | Image-level ROC-AUC: C {verification['external_elpv']['original_c_image_level_roc_auc']:.8f}, D {verification['external_elpv']['final_d_image_level_roc_auc']:.8f}. Pixel IoU is unavailable. |
| Public deployed demo | Local application and tests are present | Public deployment remains unverified and is not counted as completed. |

The bonus ZIP contains matching source, configs, tests, example assets, measured
CSV/JSON evidence, all serialized compressed masks, the report and verification
records. It is independent of the older bonus archive. Install requirements and
run `python VERIFY_BONUS.py` to inspect saved files without rerunning experiments.
Full study reproduction requires separately downloaded licensed input datasets.
"""
    (REPO / "BONUS_ACHIEVEMENTS.md").write_text(bonus_readme, encoding="utf-8")
    verifier = '''from pathlib import Path
import hashlib,json,struct
import numpy as np,pandas as pd
from src.packed_masks import unpack_mask
r=Path(__file__).resolve().parent
table=pd.read_csv(r/'experiments/v2/compression_actual_bytes.csv')
head=struct.Struct('>4sII')
for image_id, group in table.groupby('image_id'):
    stem=Path(image_id).name; folder=r/'bonus/v2/compressed_masks'
    blob=(folder/f'{stem}.uint8').read_bytes(); _,h,w=head.unpack_from(blob)
    ref=np.frombuffer(blob[head.size:],np.uint8).reshape(h,w)
    for row in group.to_dict('records'):
        encoded=(folder/f'{stem}.{row["codec"]}').read_bytes()
        assert len(encoded)==row['encoded_file_bytes']
        assert hashlib.sha256(ref.tobytes()).hexdigest()==row['source_mask_sha256']
        if row['codec'] in ['rle','huffman']: assert np.array_equal(ref,unpack_mask(encoded))
        if row['codec']=='bitpacked': assert np.array_equal(ref,np.unpackbits(np.frombuffer(encoded[head.size:],np.uint8))[:h*w].reshape(h,w))
v=json.loads((r/'RELEASE_VERIFICATION.json').read_text())
print(json.dumps({'status':'passed','compressed_images':table.image_id.nunique(),'serialized_files':len(table),'validation':v['validation'],'experiments_rerun':False},indent=2))
'''
    (REPO / "VERIFY_BONUS.py").write_text(verifier, encoding="utf-8")
    if BONUS.exists():
        raise RuntimeError("Bonus staging folder already exists; preserving it.")
    def selected(rel):
        if rel == "experiments/experiment_log.csv":
            return True
        if rel.startswith(("src/", "configs/", "tests/", "app/", "data/", "bonus/")):
            return True
        if rel.startswith("experiments/") and rel.endswith(".py"):
            return True
        if rel.startswith("experiments/v2/development_validation/"):
            return True
        if rel.startswith("experiments/v2/") and Path(rel).name.startswith((
                "compression", "speed", "elpv", "environment", "pipeline_d_freeze",
                "development_validation_manifest", "study_final_manifest", "study_course_manifest",
                "dataset_protocol", "hand_calculations_verified", "report_data")):
            return True
        if rel.startswith("evidence/release_integration/"):
            return True
        if rel in {"evidence/final/github_ci_success.json", "evidence/final/github_ci_176_job.log",
                   "evidence/final/quality_gate.json", "report/SolarEye_FINAL_TECHNICAL_REPORT.pdf"}:
            return True
        return "/" not in rel and (rel.endswith((".md", ".json", ".py", ".ini", ".txt")) or rel == "LICENSE")
    count = 0
    for path in REPO.rglob("*"):
        if not path.is_file() or {"__pycache__", ".pytest_cache"}.intersection(path.parts) or path.suffix == ".pyc":
            continue
        rel = path.relative_to(REPO).as_posix()
        if selected(rel):
            target = BONUS / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            count += 1
    shutil.copyfile(ROOT / "tools/audit_stage_complete_release.py",
                    REPO / "evidence/release_integration/audit_stage_complete_release.py")
    print(json.dumps({"status": "passed", "tests": tests, "validation": results,
                      "paired_delta": paired_delta, "evidence_hashes_verified": 95,
                      "bonus_staged_files": count}, indent=2))


if __name__ == "__main__":
    main()
