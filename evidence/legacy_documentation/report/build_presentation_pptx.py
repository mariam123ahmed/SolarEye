"""Generate `SolarEye_Final_Presentation.pptx` (16:9 widescreen executive deck)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "experiments" / "figures"
OUT_SCRATCH = ROOT.parent / "SolarEye_Final_Presentation.pptx"
OUT_REPORT = ROOT / "report" / "SolarEye_Final_Presentation.pptx"

NAVY = RGBColor(0x1B, 0x4F, 0x72)
TEAL = RGBColor(0x11, 0x7A, 0x65)
DARK = RGBColor(0x1C, 0x28, 0x33)
GRAY = RGBColor(0x56, 0x65, 0x73)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _add_header(slide, title: str, subtitle: str = "") -> None:
    """Add crisp top title band to slide."""
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.75))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.color.rgb = GRAY


def _add_bullets(slide, bullets: list[str], left: float = 0.6, top: float = 1.25, width: float = 6.0, height: float = 5.4, size: int = 14) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(size)
        p.font.color.rgb = DARK
        p.space_after = Pt(8)


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_pptx(out_path: Path) -> None:
    frozen = pd.read_csv(RES_DIR / "frozen_test_summary.csv")
    pc = frozen[frozen["pipeline"] == "pipeline_c"].iloc[0]
    b0 = frozen[frozen["pipeline"] == "baseline_0"].iloc[0]
    b1 = frozen[frozen["pipeline"] == "baseline_1"].iloc[0]
    spd = pd.read_csv(RES_DIR / "bonus_morphology_speedup.csv").iloc[0]
    cmp_df = pd.read_csv(RES_DIR / "bonus_compression_benchmark.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.7), Inches(11.5), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "SolarEye"
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.text = "Explainable Photovoltaic Defect Detection and Quantification Using Classical Digital Image Processing"
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(0xD6, 0xEA, 0xF8)
    p3 = tf.add_paragraph()
    p3.text = "\nCSE281 Digital Image Processing — Alamein International University\nMariam · Fatma · Fatima · Habiba | https://github.com/mariam123ahmed/SolarEye"
    p3.font.size = Pt(15)
    p3.font.color.rgb = WHITE
    _add_notes(s1, "[0:00-0:30] Mariam introduces SolarEye: 100% classical DIP, zero ML, 4-member team.")

    # Slide 2: Motivation & Classical DIP Policy
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "1. Problem & Strict Classical DIP Formulation", "Why Electroluminescence (EL) Needs Domain-Aware Classical Operators")
    _add_bullets(s2, [
        "PV micro-cracks (~0.05% pixel area) are invisible under RGB photography but darken EL emission.",
        "Zero-ML Rule: strictly NumPy, SciPy, OpenCV, skimage; 0 neural networks or learned weights.",
        "Real MSPS physics: pitch-black perimeter borders, central inter-cell gap, and 7 horizontal busbars.",
        "98.27% dark-defect polarity verified (dark_defects=True, uint8 {0, 1} mask, INTER_NEAREST).",
        "CPU Constraint: full held-out Test reproduction in < 10 minutes on free Google Colab CPU.",
    ], width=11.8, size=16)
    _add_notes(s2, "[0:30-1:45] Mariam explains MSPS physical artifacts and non-negotiable DIP rules.")

    # Slide 3: Dataset Validation & Split Hygiene
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "2. Dataset Validation & Split Hygiene (Fatma)", "Zenodo DOI 10.5281/zenodo.21549573 (CC BY 4.0)")
    _add_bullets(s3, [
        "Downloaded & MD5-verified MSPS.zip (360.42 MB, MD5 25d8fdaa8c9f2f7cf114d9c1f44c0bce).",
        "Local audit verified 1,507 matched pairs (vs. 1,500 rounded in paper): 1,004 Train / 503 Test.",
        "100% homogeneous (590, 640, 3) uint8 RGB with R == G == B; labels01/ strictly {0, 1}.",
        "0 corrupt files, 0 empty masks, 0 dimension mismatches, 0 cross-split SHA-256 duplicates.",
        "Zero Test leakage: all tuning strictly on Dev; configs frozen before 1x Test run.",
    ], width=6.2, size=14)
    s3.shapes.add_picture(str(FIG_DIR / "eda_typical_vs_difficult_histograms.png"), Inches(6.8), Inches(1.4), width=Inches(6.0))
    _add_notes(s3, "[1:45-2:45] Fatma presents dataset audit & leakage-free official split preservation.")

    # Slide 4: Exploratory Image Analysis
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "3. Exploratory Analysis & Frequency Insights (Fatima)", "2D Log-FFT, Resolution Scaling & Bit-Depth Quantization")
    _add_bullets(s4, [
        "Centered 2D FFT spectra expose strong vertical-axis harmonics from periodic horizontal busbars.",
        "Spatial downsampling (1x -> 0.125x, PSNR 44.9 -> 30.1 dB) erases thin 1–2 px cracks.",
        "Gray-level quantization (256 -> 4 levels, PSNR 22.7 dB) preserves coarse brightness while wiping out subtle crack contrast (fidelity vs. detectability).",
        "Design decisions: retain full 590x640 8-bit input, attenuate vertical FFT busbars, isolate active silicon ROI.",
    ], width=5.8, size=14)
    s4.shapes.add_picture(str(FIG_DIR / "eda_fourier_spectra.png"), Inches(6.6), Inches(1.4), width=Inches(6.2))
    _add_notes(s4, "[2:45-3:45] Fatima connects 2D FFT harmonics & resolution/quantization limits to pipeline design.")

    # Slide 5: Restoration & Frequency Filtering
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "4. Noise Restoration & Spectral Filtering (Fatma & Mariam)", "Order-Statistics vs. Linear Filters & Gibbs Ringing Analysis")
    _add_bullets(s5, [
        "Salt & Pepper (d=0.05): vectorized Median NumPy 3x3 hits 45.52 dB PSNR vs 26.86 dB Mean & 9.33 dB Min.",
        "Alpha-Trimmed Mean (d=2): rejects outlier pairs (34.34 dB S&P, 29.42 dB Gaussian sigma=25).",
        "Frequency LPF (D0=60, gauss=20): Butterworth (35.11 dB) beats Ideal (34.15 dB, Gibbs ringing).",
        "Vertical-axis busbar notch mask removes horizontal grid bars cleanly while protecting isotropic cracks.",
    ], width=5.7, size=13)
    s5.shapes.add_picture(str(FIG_DIR / "m3_restoration_comparison.png"), Inches(6.5), Inches(1.35), width=Inches(6.3))
    _add_notes(s5, "[3:45-4:45] Fatma compares Median vs Mean under impulse noise and Butterworth vs Ideal LPF.")

    # Slide 6: Spatial Enhancement & Pure NumPy Parity
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "5. Spatial Enhancement & Pure NumPy Parity (Fatima & All)", "Quotient Illumination Flattening, CLAHE & Verified Equations")
    _add_bullets(s6, [
        "Global Histogram Equalization over-stretches healthy silicon noise (std 14.8 -> 66.1, IoU drops to 0.0010).",
        "Quotient illumination flattening (I / GaussianBlur(35) * 180) + CLAHE (clip=2.0) normalizes cell vignetting.",
        "Every member owns >=2 pure NumPy ops: 0.0 diff vs skimage (MSE/PSNR), cv2 (Sobel/Convolve2D), SciPy mirror (Median), and 8.29e-14 vs np.fft.fft2 (DFT).",
    ], width=5.7, size=13)
    s6.shapes.add_picture(str(FIG_DIR / "m3_enhancement_histograms.png"), Inches(6.5), Inches(1.45), width=Inches(6.3))
    _add_notes(s6, "[4:45-5:30] Fatima highlights why Global HE fails and how flatten_clahe + reflect parity solve it.")

    # Slide 7: Architecture & Morphological Quantification
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "6. Pipeline C Architecture & Morphology (Habiba)", "Active-Cell ROI -> Sauvola -> Busbar Filter -> O(HW) Morphology -> Triage")
    _add_bullets(s7, [
        "1. Median 3x3 -> 2. Busbar FFT Notch -> 3. Flatten + CLAHE -> 4. Eroded Top-2 Bright Active-Cell ROI.",
        "5. Vectorized Integral Sauvola (w=25, k=0.2) -> 6. Geometric Busbar Filter (aspect >= 8.0, h <= 6).",
        "7. 3x3 Open-Close + Hole Fill + Min Area 40 px -> 8. CC Area% Grading (Grade A <=0.01%, B <=0.10%, C).",
        f"Bonus O(HW) integral erosion/dilation runs {spd['speedup_x']}x faster at k=13 ({spd['naive_sliding_window_ms']} -> {spd['integral_image_ohw_ms']} ms).",
    ], width=5.6, size=13)
    s7.shapes.add_picture(str(FIG_DIR / "report_fig5_pipeline_c_stages.png"), Inches(6.35), Inches(1.45), width=Inches(6.45))
    _add_notes(s7, "[5:30-6:30] Habiba walks step-by-step through Pipeline C on the top held-out Test cell.")

    # Slide 8: Frozen Held-Out Test Comparison
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "7. Held-Out Test Evaluation (N = 503 Unseen Images)", "Frozen Evaluation: Pipeline C Achieves 140x IoU Gain over Baseline 1")
    _add_bullets(s8, [
        f"Baseline 0 (raw < 127): IoU = {b0['mean_iou']:.4f} | Dice = {b0['mean_dice']:.4f} | Time = {b0['total_runtime_s']:.2f}s",
        f"Baseline 1 (Otsu+Open): IoU = {b1['mean_iou']:.4f} | Dice = {b1['mean_dice']:.4f} | Time = {b1['total_runtime_s']:.2f}s",
        f"Pipeline A (Flat+Otsu): IoU = 0.0027 | Dice = 0.0054 | Recall = 0.6186 | Time = 67.34s",
        f"Pipeline B (Notch+Adapt): IoU = 0.0052 | Dice = 0.0102 | Time = 82.72s",
        f"Pipeline C (Frozen Full): IoU = {pc['mean_iou']:.4f} (max {pc['max_iou']:.4f}) | Dice = {pc['mean_dice']:.4f} | Acc = {pc['mean_pixel_accuracy']:.4f} | Time = {pc['total_runtime_s']:.2f}s",
        f"Local 5-method compute-time sum = {frozen['total_runtime_s'].sum():.2f}s ; Colab C wall time = 133.94s.",
    ], width=5.8, size=13)
    s8.shapes.add_picture(str(FIG_DIR / "report_fig4_test_comparison.png"), Inches(6.5), Inches(1.5), width=Inches(6.3))
    _add_notes(s8, "[6:30-7:30] Mariam presents the frozen Test results & <10 min CPU verification.")

    # Slide 9: Robustness Curves
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "8. Noise Robustness (3 Levels x 3 Seeds, N = 30 Test)", "Relative Robustness to Impulse Noise; Gaussian Noise Remains Difficult")
    _add_bullets(s9, [
        "Seeds [42, 101, 202] across clean, Gaussian (sigma=10, 20, 30), and S&P (d=0.01, 0.03, 0.05).",
        "Under S&P noise (d=0.05), Pipeline C IoU holds steady at 0.2416 +/- 0.0002 (PSNR 45.33 dB).",
        "Under severe Gaussian noise (sigma=30), IoU drops to 0.0402 +/- 0.0058 as white noise overwhelms Sauvola variance.",
    ], width=5.5, size=14)
    s9.shapes.add_picture(str(FIG_DIR / "report_fig6_robustness.png"), Inches(6.3), Inches(1.45), width=Inches(6.5))
    _add_notes(s9, "[7:30-8:05] Fatma explains why impulse robustness succeeds while strong Gaussian noise degrades local thresholding.")

    # Slide 10: Failure Taxonomy & Diagnostic Fix
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "9. Held-Out Failure Analysis (Top-20 Worst Cases)", "Root-Cause Taxonomy & Separate Exploratory Fix")
    _add_bullets(s10, [
        "Numerical taxonomy: 8/20 (40%) candidate busbar/border/noise false positives; six saved visual montages.",
        "Crack fragmentation / pruning loss (6/20 = 30%) + subtle diffuse FNs (4/20 = 20%).",
        "Polarity exceptions (2/20 = 10%): bright defects (contrast_gap = -8.40) violate dark_defects=True.",
        "Separate Diagnostic Fix (Adaptive c=14, min_area=20): worst-20 mean IoU 0.0000 -> 0.0086.",
    ], width=5.6, size=14)
    s10.shapes.add_picture(str(FIG_DIR / "m4_failure_taxonomy.png"), Inches(6.4), Inches(1.45), width=Inches(6.4))
    _add_notes(s10, "[8:05-8:45] Habiba reviews the top-20 worst cases honestly and separates the diagnostic fix.")

    # Slide 11: Interactive Demo, Bonus Highlights & Reproducibility
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "10. Live Demo Architecture & Bonus Contributions", "Streamlit 6-Module UI, Unseen CLI, CI & Lossless Compression")
    _add_bullets(s11, [
        "Streamlit App (app/streamlit_app.py): Image Inspection, Pipeline Explorer, Robustness Lab, Comparison, Experiment Dashboard, Report Download.",
        "CLI Unseen Inference: python -m src.run_pipeline --config configs/pipeline_c.yaml --input <image>.",
        "Bonus: actual serialized Huffman bytes across 30 predicted masks: 850.39x vs uint8, 106.30x vs bitpacked; all round trips exact.",
        "ELPV external image-level evaluation: AUC 0.5776 (2,223 extreme labels), no pixel-mask IoU. Dilation k=13: 8.63x operator speedup.",
        "56 local tests passed; CI workflow configured, remote run and public demo still unverified.",
        "Saved Colab: final C 133.94s wall time for 503 images. Team peer reviews and approval remain pending.",
    ], width=11.8, size=15)
    _add_notes(s11, "[8:45-9:35] Mariam switches to live Streamlit/CLI demo and highlights verified bonus work.")

    # Slide 12: Conclusions & Academic Disclaimer
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "11. Conclusion, Team Accountability & Academic Scope", "SolarEye Summary — CSE281 Digital Image Processing")
    _add_bullets(s12, [
        "Explainable classical DIP raises MSPS held-out IoU 140x over Otsu+Open (0.0017 -> 0.2384) in 133.94s on the saved Colab run; absolute IoU remains modest.",
        "Domain-aware ROI + vertical-axis busbar notch + integral Sauvola + area pruning drive almost the entire gain.",
        "4-Member Ownership: Mariam (Lead/Metrics/Integration), Fatma (Data/Restoration/Freq), Fatima (EDA/Enhancement), Habiba (Seg/Morph/Failure) — 4-member team pending formal instructor approval.",
        "AI assisted code, experiments and documents; student contributions and defense are required. Experimental pixel measurements do not certify PV safety.",
    ], width=11.8, size=15)
    _add_notes(s12, "[9:35-10:00] Closing summary + Academic Scope Disclaimer -> Open for 10-min defense Q&A!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved PPTX ({len(prs.slides)} slides): {out_path}")


if __name__ == "__main__":
    build_pptx(OUT_SCRATCH)
    build_pptx(OUT_REPORT)
