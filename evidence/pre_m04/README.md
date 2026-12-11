# SolarEye

Classical digital image processing for electroluminescence solar-cell defect masks.
CSE281, Alamein International University. AI-assisted final candidate for team review.

## Run

Python 3.13 CPU environment:

```bash
python -m pip install -r requirements-app.txt
python -m pytest -q
python -m src.run_pipeline --config configs/pipeline_d.yaml --input app/examples/example_1_image.png --output_dir outputs/example
python -m streamlit run app/dashboard.py
```

The checked local suite has 176 passing tests. GitHub CI status is recorded separately
in `evidence/final/`; never infer remote CI success from local tests.

## Evidence and scientific protocol

The original B0, B1, A, B and C configurations and 503-image results remain archived.
The reproduced original C mean test IoU is 0.2383537829374418. That test set was
previously inspected and has related capture groups across its original split.
New selection uses 633 grouped tuning images. The 276-image grouped validation
partition is development evidence, not a newly independent test set.

Final D was selected on tuning data only (mean IoU 0.30525274206606245), then frozen.
Do not compare that tuning number directly with the original test number.
Paired final validation results are under `experiments/v2/development_validation/`.
M03 evidence under `experiments/v2/m03_frozen_evidence/` refers to the earlier D snapshot.
The 5,928 controlled course-study rows are retained without rerunning them.

## Data

MSPS: CC BY 4.0, Zenodo record 21549573. The supplied archive contains 1,507 aligned
590 x 640 grayscale image/mask pairs, rather than the rounded provider count of 1,500.
Raw data is not committed. Download with `python -m data.download_dataset` or use the
supplied archive after checksum validation. Pass the extraction parent containing
`MSPS/` as `--data-root` in the `experiments.v2_*` commands.

```bash
python -m experiments.v2_evaluate --data-root ../dataset --manifest experiments/v2/development_validation_manifest.csv --protocol grouped_development_validation --pipelines baseline_0 baseline_1 pipeline_a pipeline_b pipeline_c pipeline_d --out outputs/reproduced_validation
```

The mask contract is uint8 {0,1}; one means annotated dark-defect foreground.
Images and masks stay aligned at native resolution. Metrics use the full image,
not a GT-derived ROI. Connected regions are predictions, not validated defect counts.

## Team review

Mariam: integration, metrics, shared frequency masks, configuration, CI, robustness,
compression and application. Fatma: data, noise, restoration and Fourier filtering.
Fatima: image analysis and enhancement. Habiba: segmentation, morphology and evaluation.
See `docs/github_uploads/` for disjoint contribution manifests and merge instructions.
AI-assisted work is not evidence of personal student authorship or completed peer review.

The official specification requests five to six members; this four-person team needs
documented course approval. Public deployment and actual free-Colab execution are
separate verification gates. No v1.0 tag is created before genuine team approval.
