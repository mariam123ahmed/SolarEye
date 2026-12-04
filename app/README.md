# SolarEye Interactive Classical DIP Inspection App (`app/`)

**Owner:** Member 1 (Integration) — Planned for Milestone 4 Deployment  
**Status:** Milestone 1/2 UI Skeleton

## 6-Module Layout
1. **Image & Pipeline Selector:** Upload unseen PV EL cell image (or sample) + select `baseline_0`, `baseline_1`, `pipeline_a`, `pipeline_b`, or `pipeline_c`.
2. **Noise & Restoration Workbench:** Optional synthetic noise stress-test (`seed=42`) and spatial/frequency denoising controls.
3. **Enhancement & Histogram View:** Before/after spatial enhancement and intensity histograms.
4. **2D Fourier Spectrum Inspector:** Centered log-magnitude spectrum and cutoff frequency visualization.
5. **Segmentation & Morphology Stage Inspector:** Binary defect mask `{0, 1}` + morphological refinement overlay.
6. **Defect Quantification & Triage Summary:** Defect count, pixel area %, bounding boxes, stage timings, and explicit academic disclaimer.

## Run Command (once M3/M4 modules & Streamlit are installed)
```bash
streamlit run app/streamlit_app.py
```
