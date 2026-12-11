# SolarEye • E13 and F integrated engineering release

This batch supersedes earlier upload packages. Use each member's FINAL_M04 ZIP and the external GitHub matrix. All ten configurations are available through src.run_pipeline and app/dashboard.py. E13 remains the MSPS review default. E ranks components, F adds a test-informed seam rule, and F Fast uses the exact real FFT path. On 276 reused validation images F scores 44.5730% versus E13 at 38.6106% mean IoU. F has lower recall and 44 zero overlaps versus 40. The 503-image result is diagnostic only. See experiments/m04_improve and evidence/closure. Run python scripts/check_closure.py to verify saved results. The updated report and slides are in report/. Hosted CPU evidence is in [evidence/hosted_cpu](evidence/hosted_cpu/README.md). Quick mode passed, and one E13 example produced a 52-pixel region in 0.4557 s. Full-test hosted timing remains unverified.

# SolarEye M04 • classical EL defect segmentation

Use E13 for MSPS review. On 276 reused development-validation images, mean foreground IoU is 38.6106% for E13, 29.9030% for D and 23.7737% for C. These are per-image means. The original 503-image test was previously inspected and contains group overlap. No fresh holdout claim is made.

| Mean foreground IoU | C | D | E13 |
|---|---:|---:|---:|
| MSPS validation, 276 | 23.7737% | 29.9030% | 38.6106% |
| PVEL-S screened, 215 | 2.2017% | 4.5330% | 4.3938% |

## Run from the repository root

Use CPython 3.12 or 3.13 in an isolated environment. The commands below assume its interpreter is active.

    python -m pip install -r requirements-app.txt
    python -m pip check
    python -m pytest -q
    python scripts/check_m04.py
    python VERIFY_BONUS.py
    python -m src.run_pipeline --config configs/pipeline_e13.yaml --input app/examples/example_1_image.png --output_dir outputs
    python -m streamlit run app/dashboard.py

For an optional label replay, pass the directory containing MSPS/train to python scripts/verify_msps.py. See data/README.md. All ten configurations use grayscale uint8 and a 0/1 internal mask. The CLI exports 0/255. The detector never sees the reference mask. Baselines 0 and 1 and A through D remain available. See experiments/m04/candidate_freeze.json and configs/pipeline_d.yaml. Run [02_results.ipynb](notebooks/02_results.ipynb) on CPU. Quick mode is self-contained. Optional inference requires the extracted project and dependencies.

## Interpretation

E13 rejects components with upper-quartile response below 0.27 and thin field-scale seams. False positives fall from 452,396 to 86,625 pixels relative to D. Faint defects can disappear and the ROI excludes some labels on 104 images. On provisional screened PVEL-S (215), D retains 4.5330% vs E13 4.3938%. License unresolved. Never publish its images, labels or predictions. ELPV is image-level only.

See experiments/m04/STUDY_RESULTS_AND_RECOMMENDATION.md and DATASET_AUDIT.md for the original research memos. These describe the pre-integration workspace. The previous release records, M1–M3 instructions, docs/github_uploads/, old notebook outputs, v2 generators, RELEASE_VERIFICATION.json and historical CI receipts are provenance only. Use report/SolarEye_FINAL_TECHNICAL_REPORT.pdf and report/SolarEye_FINAL_PRESENTATION.pptx for M04. The M04 upload guide supersedes all earlier package and removal lists.

## Review and deployment

This is an AI-assisted review candidate. Four-person permission, personal contributions, reviewer decisions, remote CI, public URL and release approval remain open. No certification or electrical diagnosis follows from a mask. Build with docker build -t solareye . and run docker run --rm -p 8501:8501 solareye. After approval, connect the reviewed revision to a Docker web service with port 8501 and health path /_stcore/health. Check an anonymous session with an attributed example and a new upload. Do not publish research archives to the demo.
