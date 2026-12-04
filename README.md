# SolarEye — Photovoltaic Cell Defect Detection

**CSE281 · Digital Image Processing | Alamein International University**

SolarEye detects dark defects in electroluminescence (EL) images of photovoltaic cells using classical digital image processing. It generates binary defect masks, component counts, defect areas, bounding boxes, and experimental quality grades. No machine learning or deep learning models are used.

## Dataset

- Dataset: [MSPS — Monocrystalline Silicon Photovoltaic Cell Defect Segmentation](https://github.com/wch313/MSPS-Dataset)
- Image dimensions: 640 × 590 pixels
- License: CC BY 4.0 (as documented by the dataset source)
- [Dataset DOI](https://doi.org/10.5281/zenodo.21549573)

The publisher lists 1,000 training and 500 test images. The archive used in the recorded M3 run contains 1,004 training images; the previously reported test count is 503. The discrepancy requires provenance and duplicate checks. Raw images are not stored in Git.

## Methodology

| Pipeline | Approach |
|---|---|
| Trivial baseline | Fixed global threshold (127) |
| Simple baseline | Inverse Otsu threshold and 3 × 3 opening |
| A | Inversion, CLAHE and Otsu thresholding |
| B | Enhancement, smoothing and adaptive thresholding |
| C | Enhancement, restoration, defect-response extraction, thresholding, morphological refinement and measurement |

The project also compares spatial and frequency-domain filters, evaluates noise robustness, and includes NumPy implementations and library comparisons. IoU is the primary segmentation metric because both missed defect pixels and false detections matter.

## Milestone Progress

| Milestone | Scope | Status |
|---|---|---|
| M1 | Dataset preparation, metrics, image analysis foundations and baseline methods | Updated integration package |
| M2 | Enhancement, restoration, frequency filtering, segmentation, morphology and pipelines | Updated integration package |
| M3 | Parameter studies, ablations, validation and experiment tracking | Recorded results; pending repository integration if not yet merged |
| M4 | Final test evaluation, failure analysis, report, presentation and demo | Pending final verification |

## M3 Validation Results

The recorded development-only run split 1,004 training images into 703 development and 301 validation images. The default tuning studies used 120 development images, while noise/restoration studies used 20. Each pipeline was evaluated on all 301 validation images.

| Pipeline | Mean IoU | Mean IoU (%) |
|---|---:|---:|
| Trivial baseline | 0.001291 | 0.1291% |
| Simple baseline | 0.001881 | 0.1881% |
| A | 0.002556 | 0.2556% |
| B | 0.002438 | 0.2438% |
| C | 0.027478 | 2.7478% |

Pipeline C was the best validation candidate. Its absolute IoU remains low, so defect localization requires further investigation. These are validation results, not final test results. The M3 run recorded 250 experiment entries and did not evaluate the official test images. Earlier versions inspected the official test set; any subsequent test evaluation must disclose this limitation.

## Installation and Execution

Use Python 3.11 or 3.12. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python data/download.py
python scripts/run_image_analysis.py
```

After M3 files have been merged:

```bash
python scripts/run_experiments.py --development-only
python scripts/make_figures.py
```

If the archive contains the documented 1,004 training images, add `--accept-archive-counts` only after verifying its source, file pairing and duplicates. Set `MSPS_AUTHOR` to the actual experiment operator. Use `MSPS_EXPERIMENTS_DIR` to keep separate result folders for different runs.

Google Colab users can use `notebooks/00_colab_launcher.ipynb` once the notebook has been merged. Final evaluation and reproduction commands should be run only after the configuration is finalized and the M4 files are available.

## Web Demo

After the application files have been merged, launch either interface:

```bash
python -m app.studio
```

or

```bash
python app/demo.py
```

Open `http://localhost:7860`. The dashboard provides image upload, intermediate processing stages, reference metrics, timing, lossless RLE compression comparisons and downloadable results. Experimental quality grades are for demonstration only, not industrial acceptance decisions. Public deployment is not yet verified.

## Repository Structure

```text
SolarEye/
├── configs/       # Pipeline settings
├── data/          # Dataset setup
├── src/           # Image-processing implementations
├── scripts/       # Analysis and experiments
├── tests/         # Unit and regression tests
├── experiments/   # Logs and figures
├── notebooks/     # Colab and result notebooks
├── app/           # Web interfaces
├── report/        # Report and slides
└── docs/          # Technical documentation
```

## Team Roles & Responsibilities

| Team Member | Role | Main Responsibilities |
|---|---|---|
| Mariam | Tech Lead & Integration Engineer | Repository setup, pipeline integration, configuration management, unit testing, CI, RLE compression, web dashboard and demo. |
| Fatma | Data, Restoration & Frequency Engineer | Dataset preparation, ground-truth verification, metrics, noise modelling, restoration filters, Fourier-domain filtering and MSE/PSNR experiments. |
| Fatima | Enhancement & Image Analysis Engineer | Histogram analysis, intensity transformations, contrast enhancement, spatial smoothing, sharpening and filter comparisons. |
| Habiba | Segmentation, Morphology & Evaluation Engineer | Thresholding, edge detection, morphological refinement, connected-component measurement, parameter tuning, IoU evaluation and failure analysis. |

### Responsibilities by Milestone

| Member | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Mariam | Repository, environment and configuration | Pipeline integration and RLE compression | CI, robustness studies and shared experiment log | Web demo, deployment preparation, report and presentation integration |
| Fatma | Dataset, loading, ground truth and metrics | Restoration and frequency-domain filters | Development baselines, cutoff-frequency study and MSE/PSNR comparisons | Verify final evaluation protocol and document restoration results |
| Fatima | Spatial enhancement operations | Image analysis, histograms, spectra, resolution and gray-level studies | Enhancement and smoothing comparisons and tests | Image-analysis notebook and enhancement report section |
| Habiba | Segmentation and baseline configurations | Morphology, object measurement and pipeline configurations | Detector and threshold comparisons, morphology tuning, ablations and validation | Final evaluation, failure analysis and results notebook |

The roles describe assigned work packages. Each member reviews and tests their own work, documents actual contributions, and participates in the report and individual defense. The recorded M3 experiment run was operated by Habiba; shared results retain their original attribution.

## Reproducibility and Limitations

- The full revised package passed 39 local unit tests. GitHub CI and the merged repository require separate verification.
- Final test metrics, runtime verification, report and slides must be updated from actual measured evidence.
- The recorded M3 results are stored separately until they are merged into the repository.
- Document actual team contributions, external sources and development assistance in the technical report in accordance with course requirements.
