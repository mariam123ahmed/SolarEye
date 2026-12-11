# SolarEye — Live Defense, Presentation & Interactive Demo Guide

**Course:** CSE281 Digital Image Processing (Alamein International University)  
**Deliverable Scope:** Week 14 Final 10-Minute Pitch + Live Interactive Demo + 10-Minute Unseen-Image Defense  
**Team:** Mariam (M1 Lead), Fatma (M2 Data/Restoration/Freq), Fatima (M3 EDA/Enhancement), Habiba (M4 Segmentation/Morphology/Failure)

---

## 1. Interactive Streamlit Application (`app/streamlit_app.py`)

### Launch Command (Portable Relative Root)
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Six Interactive Modules (Verified Tabs)
1. **Image Inspection:** Displays uploaded or Dev-manifest EL PV image (grayscale converted cleanly from BGR -> RGB), binary defect mask `{0, 1}`, bounding-box defect overlay, defective area `%`, connected-component count, per-image CPU runtime (ms), and optional IoU/Dice/Precision/Recall/Area/Count metrics when an optional ground-truth mask is uploaded.
2. **Pipeline Explorer:** Side-by-side visualization of intermediate processing stages (`01_raw_gray` -> `02_restored` -> `03_frequency` -> `04_enhanced` -> `05_cell_roi` -> `06_raw_seg` -> `07_final_refined`) alongside real-time sidebar sliders (`Min Defect Area (px)`, `Opening Kernel`, `Closing Kernel`) and Pipeline Selector (`baseline_0`, `baseline_1`, `pipeline_a`, `pipeline_b`, `pipeline_c`).
3. **Robustness Laboratory:** Interactive Gaussian ($\sigma$) and Salt-and-Pepper ($d$) degradation synthesis (`seed=42`) measuring real-time PSNR and segmentation degradation under noise.
4. **Algorithm Comparison:** Runs Baselines 0 & 1 and Pipelines A, B, and C side-by-side on the active EL image with per-pipeline visual masks and runtime comparison.
5. **Experiment Dashboard:** Reads `experiments/experiment_log.csv` directly and displays logged Milestone 2–4 experimental metrics.
6. **Inspection Report:** Summarizes experimental grading (`Grade A / Grade B / Grade C`), defect bounding boxes, and provides downloadable JSON/CSV inspection summaries plus the mandatory CSE281 Academic Disclaimer.

---

## 2. Live Defense CLI Walkthrough (Unseen-Image Inference)

Instructors commonly provide an unseen EL PV image (`.png` / `.jpg` / `.bmp` / `.tif`) without ground truth during the 10-minute defense. Execute:

```bash
python -m src.run_pipeline \
  --config configs/pipeline_c.yaml \
  --input path/to/unseen_cell.png \
  --output_dir experiments/results/live_defense
```

### Expected Output Files & Console JSON
- `experiments/results/live_defense/<stem>_pipeline_c_mask.png` (`{0, 255}` display export of `{0, 1}` defect segmentation)
- `experiments/results/live_defense/<stem>_pipeline_c_summary.json` containing:
  - `runtime_s` & `stage_timings_s` (breakdown across restoration, frequency, enhancement, ROI+segmentation, morphology, quantification)
  - `stats` (`defect_area_px`, `area_pct`, `defect_count`, component bounding boxes, centroids, and extent)
  - `triage_label` (`Grade A`, `Grade B`, or `Grade C`)
  - If the instructor specifies white/bright defects on a dark background, toggle `dark_defects: false` in a temporary YAML copy and re-run cleanly without touching code.

### Running Batch Split Evaluation via CLI
```bash
python -m src.run_pipeline \
  --config configs/pipeline_c.yaml \
  --manifest data/splits/test_manifest.csv \
  --evaluate \
  --output_dir experiments/results/cli_check
```

---

## 3. Timed 10-Minute Pitch & Live Demo Script

| Time Slot | Duration | Speaker | Focus & Visuals |
| :---: | :---: | :--- | :--- |
| `0:00 – 1:45` | 1:45 | **Mariam** | Problem motivation, 100% Classical DIP rule, MSPS physics (two-cell borders, busbars, dark polarity `98.27%`), architecture slide & `<10` min Colab constraint |
| `1:45 – 3:30` | 1:45 | **Fatma** | Dataset validation (`1,507` pairs, `0` leakage, `seed=42`), noise synthesis, order-statistic restoration (`45.52 dB` Median on S&P) & vertical-axis busbar notch vs. $D_0$ ringing |
| `3:30 – 5:15` | 1:45 | **Fatima** | Exploratory analysis (2D FFT spectra, resolution & bit-depth *fidelity vs. detectability* insight), why Global HE fails (`0.0010` IoU) vs. Quotient Illumination Flattening + CLAHE |
| `5:15 – 7:30` | 2:15 | **Habiba** | Baseline 0 (`raw<127`) & Baseline 1 failure analysis, Active Cell ROI + Sauvola integral thresholding + horizontal busbar suppression + Morphology + $\ge 20$-case Failure Taxonomy |
| `7:30 – 9:15` | 1:45 | **Mariam + All** | **Live Demo:** Switch smoothly to Streamlit App (or unseen CLI test) showing live stage explorer, noise slider, and JSON report download |
| `9:15 – 10:00` | 0:45 | **Mariam** | Final quantitative leap (Baseline 0 -> Pipeline C), O(HW) morphology + Huffman compression bonus highlights, Academic Disclaimer |

---

## 4. Academic Scope & Live Demo Checklist

- [ ] Confirm Streamlit server is launched from repository root before entering defense room (`streamlit run app/streamlit_app.py`).
- [ ] Pre-stage 2 clean EL samples and 1 unseen noisy/difficult EL sample ready for instant upload.
- [ ] Verify Google Colab notebook [`notebooks/00_SolarEye_Final_Colab.ipynb`](../notebooks/00_SolarEye_Final_Colab.ipynb) tab is open with verified pinned `requirements.txt`.
- [ ] State Academic Disclaimer clearly: visual image-level EL defect detection only; does NOT measure electrical I–V power output or replace certified PV safety testing.
