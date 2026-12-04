# MSPS | PV Inspection Studio

CSE281 Digital Image Processing · upgraded engineering review package

Detect dark defects in electroluminescence images with classical image processing: binary mask, component count, areas, bounding boxes and experimental A/B/C grade. No ML or DL. IoU is the primary metric because both missed defect pixels and excess pixels matter. The grade is a research demonstration, not an industrial acceptance decision.

## Status — read before submission

Segmentation/morphology review: **39 tests passed** in the local review environment. See [Habiba review](docs/HABIBA_REVIEW.md) for M1–M4 changes and a development-only M3 command. Prior results and archived report are not updated evidence.
This package is an AI-assisted revision of the supplied team project, not a finished submission. All 31 original upgrade unit tests passed in the review environment. An isolated synthetic smoke test exercised the experiment runner, image analysis, plotting and app callback; synthetic images are not included and are not evidence of real-world accuracy. The original raw MSPS dataset was not included. No new real-image metric, Colab runtime or GitHub CI execution is claimed. The original report/slides are retained as provisional drafts; update them with measured results and your own analysis. Cite AI assistance as required by the course; the team must review, understand and own its code and experiments.

The official [dataset README](https://github.com/wch313/MSPS-Dataset) states 1,000 train / 500 test, 640 × 590, CC BY 4.0; the original archive description stated 1,004 / 503. Verify the archive and use the explicit override only after documenting the discrepancy. [Dataset DOI](https://doi.org/10.5281/zenodo.21549573). See `data/README.md`.

## New: Helio custom web dashboard

Run `python -m pip install -r requirements.txt` then `python -m app.studio` and open http://localhost:7860. On Windows use `START_STUDIO.bat`. The new site includes drag-and-drop, stage visualization, reference metrics, timing, RLE byte comparisons and downloadable inspection ZIPs. It uses the original pipeline, not mock predictions. The synthetic sample is only for demonstrating the interface. See `docs/STUDIO_GUIDE.md` for launch, bonus evidence and Docker deployment instructions. The Gradio app remains available. **34 tests passed** in the updated environment; public hosting and real dataset evaluation remain pending.

## Quick start (Windows, Linux or Colab)
Run commands from this folder with Python 3.11 or 3.12. Colab users can open `notebooks/00_colab_launcher.ipynb`.

```bash
python -m pip install -r requirements.txt
python -m pytest -q -W error::RuntimeWarning
python data/download.py
python scripts/run_image_analysis.py
python scripts/run_experiments.py
python scripts/make_figures.py
python scripts/reproduce.py
python app/demo.py
```
Open `http://localhost:7860` locally. For Colab use `python app/demo.py --share` (public temporary link; use public images only). The demo does not need the dataset to open, but needs an EL image for inference. For a downloaded dataset ZIP, use `python data/download.py --archive PATH`. Set `MSPS_DATA_DIR` for a different extracted dataset root. Set `MSPS_AUTHOR` to the actual experiment operator before running. Do not use the test set to change parameters. `--quick` is an isolated smoke option only, not a submission run. If data counts are 1004/503 and provenance was confirmed, use `--accept-archive-counts` and document why.

Single-image CLI:
```bash
python -m src.run_pipeline data/raw/MSPS/test/images/IMAGE.png --save mask.png
```
Replace IMAGE.png with a real filename. On a frozen run the CLI/demo defaults to the validation-selected pipeline. Until then C is an unvalidated candidate.

## Architecture
- Trivial: raw grayscale <127; Simple: inverse Otsu + 3×3 opening.
- A: invert → CLAHE → Otsu.
- B: invert → CLAHE → smoothing → adaptive threshold.
- C: invert → enhancement → denoise → top-hat / multiscale blend / directional suppression → threshold → morphology → hole fill → remove small components → measurement.
- All image stages are uint8 0–255; masks are uint8 0/1. Frequency transforms use complex spectra, then clipped and rounded uint8 reconstruction. See `docs/REVIEW_GUIDE.md`.

## Outputs after real-data run
`experiments/logs/`: split manifest, development baselines, coordinate tuning, parameter comparisons, ablations, restoration PSNR/MSE, robustness, validation, frozen selection, test metrics per image, failure categories, timing and unified experiment log. `experiments/figures/`: image analysis, stage galleries, failure panels and plots. `configs/final_config.json`: selected configuration. `scripts/reproduce.py` evaluates frozen parameters only. RLE is lossless and compares bytes with raw uint8 and packed bits. CI workflow is included but must run on the team's actual GitHub repository.

## Historical baseline evidence (not revised results)
| Pipeline | Original mean IoU (200 images each) |
|---|---:|
| Trivial | 0.000835 |
| Simple | 0.001471 |
| A | 0.002222 |
| B | 0.000747 |
| C | 0.001340 |

Do not present these as updated results. The official test set was inspected in the earlier version, so future evaluation on it is a revised benchmark, not a pristine independent holdout. Document this limitation.

## Submission checklist
See `docs/REVIEW_GUIDE.md`. Inspect the worst 20 images per pipeline, confirm failure categories and proposed fixes, fill in report and slides from actual logs, record real team contributions, and tag the team's actual reviewed repository `v1.0`. Do not invent contributors, results or commits.
