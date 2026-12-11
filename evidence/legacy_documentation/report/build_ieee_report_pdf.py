"""Generate `SolarEye_Final_Technical_Report.pdf` in IEEE 2-column format.

Strictly enforces 8 to 10 body pages (excluding References & Appendix),
embeds all real generated PNG figures and observed Dev/Test/Ablation CSV tables,
and verifies final page counts automatically using PyMuPDF (`pymupdf`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pymupdf
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image as RLImage,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "experiments" / "figures"
OUT_SCRATCH = ROOT.parent / "SolarEye_Final_Technical_Report.pdf"
OUT_REPORT = ROOT / "report" / "SolarEye_Final_Technical_Report.pdf"


def _make_table(
    data: list[list[str]],
    col_widths: list[float],
    font_size: float = 7.2,
) -> Table:
    """Create crisp IEEE-styled table fitting single-column width."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4F72")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 1.8),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 1), (0, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B0BEC5")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F4F6F9")],
                ),
                ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
                ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return tbl


def _fig(
    path: Path,
    width: float,
    caption: str,
    cap_style: ParagraphStyle,
    max_height: float = 3.10 * inch,
) -> list:
    """Return flowable image + caption scaled cleanly within column limits."""
    if not path.exists():
        return [Paragraph(f"<i>[Missing figure: {path.name}]</i>", cap_style)]
    with PILImage.open(path) as im:
        w, h = im.size
    height = width * (float(h) / max(1.0, float(w)))
    if height > max_height:
        scale = max_height / height
        width = width * scale
        height = max_height
    return [
        Spacer(1, 3),
        RLImage(str(path), width=width, height=height),
        Spacer(1, 2),
        Paragraph(caption, cap_style),
        Spacer(1, 5),
    ]


class _CountingDoc(BaseDocTemplate):
    """Track page number where References begin to enforce 8-10 body pages."""

    def __init__(self, filename: str, **kw) -> None:
        super().__init__(filename, **kw)
        self.ref_start_page: int | None = None

    def afterFlowable(self, flowable) -> None:
        if getattr(flowable, "_is_ref_marker", False) and self.ref_start_page is None:
            self.ref_start_page = self.page


def build_pdf(out_path: Path) -> int:
    """Build IEEE 2-column PDF report and return exact body page count."""
    frozen = pd.read_csv(RES_DIR / "frozen_test_summary.csv")
    rest = pd.read_csv(RES_DIR / "m3_restoration_study.csv")
    freq = pd.read_csv(RES_DIR / "m3_frequency_study.csv")
    enh = pd.read_csv(RES_DIR / "m3_enhancement_study.csv")
    abl = pd.read_csv(RES_DIR / "m4_ablation_studies_dev.csv")
    rob = pd.read_csv(RES_DIR / "m4_robustness_study.csv")
    fail = pd.read_csv(RES_DIR / "failure_analysis" / "failure_analysis_top20.csv")
    eda_res = pd.read_csv(RES_DIR / "eda_resolution_study.csv")
    eda_q = pd.read_csv(RES_DIR / "eda_quantization_study.csv")
    cmp_df = pd.read_csv(RES_DIR / "bonus_compression_benchmark.csv")
    spd = pd.read_csv(RES_DIR / "bonus_morphology_speedup.csv").iloc[0]
    hand = json.loads((RES_DIR / "hand_math_verification.json").read_text(encoding="utf-8"))

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "IEEETitle",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=16.5,
        leading=20.0,
        alignment=TA_CENTER,
        spaceAfter=4,
        textColor=colors.HexColor("#0E2F44"),
    )
    s_auth = ParagraphStyle(
        "IEEEAuth",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.5,
        leading=12.0,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    s_h1 = ParagraphStyle(
        "IEEEH1",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13.0,
        spaceBefore=7,
        spaceAfter=3,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#1B4F72"),
    )
    s_body = ParagraphStyle(
        "IEEEBody",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=10.2,
        leading=13.0,
        alignment=TA_JUSTIFY,
        spaceAfter=5.5,
    )
    s_abs = ParagraphStyle(
        "IEEEAbs",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=9.2,
        leading=11.3,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    s_cap = ParagraphStyle(
        "IEEECap",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=8.0,
        leading=9.6,
        alignment=TA_CENTER,
        spaceAfter=3,
    )
    s_eq = ParagraphStyle(
        "IEEEq",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8.1,
        leading=10.2,
        leftIndent=8,
        spaceBefore=2,
        spaceAfter=4,
    )

    margin_lr = 0.65 * inch
    margin_tb = 0.78 * inch
    page_w, page_h = letter
    gutter = 0.24 * inch
    usable_w = page_w - 2 * margin_lr
    col_w = (usable_w - gutter) / 2.0
    title_h = 1.25 * inch
    body_h_p1 = page_h - 2 * margin_tb - title_h - 0.1 * inch
    body_h = page_h - 2 * margin_tb

    doc = _CountingDoc(
        str(out_path),
        pagesize=letter,
        leftMargin=margin_lr,
        rightMargin=margin_lr,
        topMargin=margin_tb,
        bottomMargin=margin_tb,
    )

    p1_frames = [
        Frame(margin_lr, page_h - margin_tb - title_h, usable_w, title_h, id="title"),
        Frame(margin_lr, margin_tb, col_w, body_h_p1, id="p1_left"),
        Frame(margin_lr + col_w + gutter, margin_tb, col_w, body_h_p1, id="p1_right"),
    ]
    two_col_frames = [
        Frame(margin_lr, margin_tb, col_w, body_h, id="left"),
        Frame(margin_lr + col_w + gutter, margin_tb, col_w, body_h, id="right"),
    ]

    def _footer(canvas, d) -> None:
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.drawCentredString(
            page_w / 2.0,
            0.36 * inch,
            f"CSE281 Digital Image Processing (Alamein International University) — SolarEye Technical Report — Page {d.page}",
        )
        canvas.restoreState()

    doc.addPageTemplates(
        [
            PageTemplate(id="FirstPage", frames=p1_frames, onPage=_footer),
            PageTemplate(id="TwoCol", frames=two_col_frames, onPage=_footer),
        ]
    )

    total_cpu = float(frozen["total_runtime_s"].sum())
    pc_row = frozen[frozen["pipeline"] == "pipeline_c"].iloc[0]
    b0_row = frozen[frozen["pipeline"] == "baseline_0"].iloc[0]
    b1_row = frozen[frozen["pipeline"] == "baseline_1"].iloc[0]
    pa_row = frozen[frozen["pipeline"] == "pipeline_a"].iloc[0]
    pb_row = frozen[frozen["pipeline"] == "pipeline_b"].iloc[0]

    story = [
        Paragraph(
            "SolarEye: Explainable Photovoltaic Defect Detection and Quantification Using Classical Digital Image Processing",
            s_title,
        ),
        Paragraph(
            "Mariam (Member 1: Tech Lead & Integration) · Fatma (Member 2: Data, Restoration & Freq) · "
            "Fatima (Member 3: EDA & Enhancement) · Habiba (Member 4: Segmentation, Morphology & Failure)<br/>"
            "<i>Department of Computer Science & Engineering, Alamein International University — CSE281 — https://github.com/mariam123ahmed/SolarEye</i>",
            s_auth,
        ),
        NextPageTemplate("TwoCol"),
        FrameBreak(),
    ]

    story.append(
        Paragraph(
            f"<b>Abstract—</b> Automated inspection of monocrystalline photovoltaic (PV) modules using "
            f"electroluminescence (EL) imagery is essential for identifying subsurface micro-cracks prior to field deployment. "
            f"Modern defect segmenters often rely on opaque deep neural networks that do not expose pixel-level mathematical "
            f"reasoning. We present <b>SolarEye</b>, a 100% classical, deterministic Digital Image Processing (DIP) framework "
            f"developed strictly without machine learning, deep learning, or pretrained weights. Audited on the public MSPS dataset "
            f"(1,507 matched 590x640 image/mask pairs), naive fixed thresholding (Baseline 0) and Otsu + opening (Baseline 1) "
            f"attain only {b0_row['mean_iou']:.4f} and {b1_row['mean_iou']:.4f} mean IoU on 503 held-out test cells because dark "
            f"two-cell borders, central vertical gaps, and periodic horizontal busbars overwhelm minute defects averaging 0.05% area. "
            f"Integrating vectorized pure-NumPy order-statistic median restoration (45.52 dB PSNR under 5% impulse noise), "
            f"vertical-axis Fourier busbar notching, quotient illumination flattening + CLAHE, eroded active-cell ROI isolation, "
            f"integral-image Sauvola thresholding, geometric busbar suppression, and O(HW) morphological pruning ({spd['speedup_x']}x "
            f"speedup), Pipeline C achieves <b>{pc_row['mean_iou']:.4f}</b> mean IoU (max {pc_row['max_iou']:.4f}, Dice "
            f"{pc_row['mean_dice']:.4f}, pixel accuracy {pc_row['mean_pixel_accuracy']:.4f}) across all 503 unseen test cells. "
            f"Sequential evaluation of all five pipelines finishes in <b>{total_cpu:.2f} s ({total_cpu/60:.2f} min)</b> on local CPU. Colab reproduced final C in 133.94 s wall time.",
            s_abs,
        )
    )

    # Section I
    story.append(Paragraph("I. INTRODUCTION AND PROBLEM FORMULATION", s_h1))
    story.append(
        Paragraph(
            "Solar PV cells experience mechanical stress during soldering, lamination, transport, and outdoor thermal cycling, "
            "producing hairline cracks, broken metallic grid fingers, and electrically isolated dark regions. Standard optical "
            "RGB photography fails to resolve subsurface silicon fractures, whereas electroluminescence (EL) imaging forward-biases "
            "cells in a darkroom so healthy monocrystalline regions emit radiance while defective regions appear darkened. "
            "Formulating defect segmentation strictly with classical DIP introduces severe physical confounds: on MSPS, true "
            "annotated defects occupy approximately 0.05% of image area (128 px<super>2</super> mean), whereas pitch-black two-cell "
            "borders, central vertical inter-cell gaps, uneven vignetting, and seven horizontal grid busbars per cell exhibit "
            "stronger intensity transitions than the internal hairline cracks.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>Research Question & Hypotheses:</b> How accurately can an explainable, zero-ML classical DIP pipeline isolate and "
            "quantify PV EL defects relative to raw global thresholding baselines while executing end-to-end on Google Colab CPU in "
            "under 10 minutes? We evaluate three falsifiable hypotheses: <b>(H1)</b> global fixed and Otsu thresholds fail because "
            "dark borders and inter-cell gaps distort intensity histograms; <b>(H2)</b> order-statistic median restoration suppresses "
            "salt-and-pepper impulses significantly better than linear smoothing while preserving crack edges; and <b>(H3)</b> combining "
            "vertical-axis frequency notching, quotient illumination flattening, eroded active-cell ROI isolation, and local Sauvola "
            "binarization resolves cell geometry and dramatically elevates segmentation IoU and count accuracy.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>4-Member Consolidation & Academic Scope Disclaimer:</b> Although CSE281 specifies 5–6 member teams, our 4-member "
            "team (Mariam, Fatma, Fatima, Habiba) redistributed 100% of required work packages, pure NumPy derivations, unit tests, "
            "planned peer reviews and defense roles, pending formal instructor approval and actual student contributions. Local checks found zero "
            "ML imports. Outputs reflect experimental EL pixel morphology only and do not measure electrical power loss or certify "
            "field PV module safety.",
            s_body,
        )
    )

    # Section II
    story.append(Paragraph("II. DATASET VALIDATION AND SPLIT HYGIENE (FATMA)", s_h1))
    story.append(
        Paragraph(
            "We evaluated candidate public benchmarks and selected <b>MSPS</b> (Monocrystalline Silicon PV Cell Defect Segmentation, "
            "Zenodo DOI <code>10.5281/zenodo.21549573</code>, CC BY 4.0) because it offers homogeneous industrial EL two-cell crops "
            "with binary pixel masks. Although the MSPS publication rounds the count to 1,500, executing "
            "<code>data/download_dataset.py</code> (360,415,905 bytes, MD5 <code>25d8fdaa8c9f2f7cf114d9c1f44c0bce</code>) and "
            "<code>data/validate_dataset.py</code> proved exactly <b>1,507 matched pairs</b> (1,004 official <code>train</code>, "
            "503 official <code>test</code>). Validation summary metrics are listed in Table I.",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Validation Check", "Observed Result", "Status"],
                ["Matched Pairs (Train/Test)", "1,507 (1,004 Dev / 503 Held-Out)", "PASSED"],
                ["Resolution & RGB Parity", "All (590, 640, 3) uint8; R == G == B", "PASSED"],
                ["Label Mask Encoding", "labels01/ mode L uint8 strictly {0, 1}", "PASSED"],
                ["Corrupt / Empty / Collisions", "0 corrupt, 0 empty masks, 0 collisions", "PASSED"],
                ["Cross-Split SHA-256 Dups", "0 intra-split, 0 cross-split duplicates", "PASSED"],
                ["Dark-Defect Polarity", "98.27% (1,481 / 1,507 mean bg > fg)", "VERIFIED"],
            ],
            [col_w * 0.39, col_w * 0.43, col_w * 0.18],
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table I: Automated MSPS dataset integrity verification (data/validation_report.json).", s_cap)])
    story.append(
        Paragraph(
            "<b>Leakage-Free Contracts:</b> Preserving MSPS's official partition prevents train-to-test wafer leakage between "
            "<code>data/splits/dev_manifest.csv</code> (1,004 images) and <code>data/splits/test_manifest.csv</code> (503 images). "
            "All exploratory analysis, parameter sweeps, and seven controlled ablations ran strictly on Dev prior to snapshotting "
            "<code>configs/frozen_manifest.json</code>. Input OpenCV BGR tensors convert via <code>bgr_to_rgb()</code> before display, "
            "binary masks strictly use <code>np.uint8 {0, 1}</code> (`1` = dark defect foreground, <code>dark_defects=True</code>), "
            "and mask resizing enforces <code>cv2.INTER_NEAREST</code> to avoid corrupting binary class values.",
            s_body,
        )
    )

    # Section III
    story.append(Paragraph("III. EXPLORATORY IMAGE ANALYSIS (FATIMA)", s_h1))
    story.append(
        Paragraph(
            "Quantitative exploration across all 1,004 Dev images (<code>notebooks/01_image_analysis.ipynb</code>) measured intensity "
            "histograms, 2D Fourier spectra, spatial resolution scaling, and gray-level quantization bounds. Two-cell crops contain "
            "~6–7% near-zero background pixels (outer borders, chamfered corners, and central inter-cell gap) alongside brighter "
            "silicon intensity (130–220). Average contrast gap between healthy silicon and defect pixels is ~36.9 intensity levels, "
            "with 17 Dev images exhibiting non-negative or inverted defect contrast gaps.",
            s_body,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "eda_typical_vs_difficult_histograms.png",
            col_w,
            "Fig. 1: Typical vs. difficult Dev EL cells and bimodal border/silicon intensity distributions.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "eda_fourier_spectra.png",
            col_w,
            "Fig. 2: Centered 2D log-magnitude DFT revealing periodic vertical-axis horizontal busbar harmonics.",
            s_cap,
        )
    )
    story.append(
        Paragraph(
            "Halving spatial resolution from 640x590 down to 80x73 (<code>eda_resolution_study.csv</code>) dropped reconstruction PSNR "
            "from 44.89 dB (0.5x) to 30.08 dB (0.125x) while progressively blurring thin 1–2 px cracks. Quantizing bit-depth from 256 "
            "down to 4 levels lowered PSNR from 51.16 dB (128 levels) to 22.70 dB (4 levels), confirming our <i>fidelity vs. "
            "detectability</i> design insight: coarse quantization preserves macroscopic panel radiance yet destroys delicate local "
            "defect intensity steps.",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Downsample Scale", "Approx Size", "PSNR (dB)", "Gray Levels", "Quant PSNR (dB)"],
                ["1.0x (Native)", "640x590", "inf", "256 (8-bit)", "inf"],
                ["0.5x", "320x295", f"{eda_res.iloc[1]['mean_psnr_db']:.2f}", "64 (6-bit)", f"{eda_q.iloc[2]['mean_psnr_db']:.2f}"],
                ["0.25x", "160x147", f"{eda_res.iloc[2]['mean_psnr_db']:.2f}", "16 (4-bit)", f"{eda_q.iloc[4]['mean_psnr_db']:.2f}"],
                ["0.125x", "80x73", f"{eda_res.iloc[3]['mean_psnr_db']:.2f}", "4 (2-bit)", f"{eda_q.iloc[6]['mean_psnr_db']:.2f}"],
            ],
            [col_w * 0.22, col_w * 0.19, col_w * 0.17, col_w * 0.20, col_w * 0.22],
            font_size=6.7,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table II: Resolution scaling and gray-level quantization PSNR summary (Dev N=50).", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "eda_resolution_and_quantization.png",
            col_w,
            "Fig. 3: Spatial resolution reduction and bit-depth quantization degradation curves (Dev N=50).",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "eda_resolution_quantization_samples.png",
            col_w,
            "Fig. 3b: Visual EL crop degradation across resolution scaling and bit-depth quantization.",
            s_cap,
        )
    )
    story.append(
        _make_table(
            [
                ["Exploratory MSPS Finding", "Classical DIP Architecture Decision"],
                ["~6-7% black perimeter & gap", "Top-2 bright active-cell ROI eroded by 13 px"],
                ["Vertical FFT busbar harmonics", "Vertical-axis spectral notch + aspect filtering"],
                ["1-2 px cracks lost <= 0.5x scale", "Preserve native (590, 640) 8-bit resolution"],
                ["Smooth corner vignetting", "Quotient illumination flattening before CLAHE"],
            ],
            [col_w * 0.45, col_w * 0.55],
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table III: Exploratory Findings translated to SolarEye DIP modules.", s_cap)])

    # Section IV
    story.append(Paragraph("IV. PURE BASELINES & STANDARDIZED METRICS (HABIBA & MARIAM)", s_h1))
    story.append(
        Paragraph(
            "Pure Baseline 0 evaluates <code>M = (I &lt; 127)</code> directly; Baseline 1 runs pure-NumPy Otsu thresholding "
            "(maximizing between-class variance <code>sigma_B^2(t) = w0(t)*w1(t)*(mu0(t)-mu1(t))^2</code>) followed by one 3x3 "
            "rectangular opening. Both run untuned on raw EL images. Standardized metrics (<code>src/metrics.py</code>) cast inputs "
            "to <code>float64</code> to avoid unsigned 8-bit wraparound:",
            s_body,
        )
    )
    story.append(Paragraph("MSE = (1/HW) Sum (I - I_hat)^2,   PSNR = 10*log10(255^2 / MSE)", s_eq))
    story.append(Paragraph("IoU = |P n G| / |P u G|,   Dice = 2|P n G| / (|P| + |G|)", s_eq))
    story.append(
        Paragraph(
            "Hand-worked 4x4 checks yielded <code>MSE = 2.0</code>, <code>PSNR = 45.1205 dB</code> (0.0 diff vs <code>skimage.metrics</code>), "
            "<code>IoU = 0.60</code>, <code>Dice = 0.75</code>, and verified edge cases (identical <code>PSNR=inf</code>, empty-mask union "
            "<code>IoU=1.0</code>). On Dev (1,004 images), Baseline 0 and Baseline 1 scored only <b>0.001159</b> and <b>0.001860</b> IoU, "
            "respectively (Fig. 4), confirming Hypothesis H1 despite exceeding 92% raw pixel accuracy.",
            s_body,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "baseline_comparison_dev.png",
            col_w,
            "Fig. 4: Baseline 0 vs. Baseline 1 Dev performance showing border/gap false positives.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "baseline_1_test_worst_MSPS_test_First_101_20210706215956_5.png",
            col_w,
            "Fig. 4b: Held-out Test Baseline 1 failure (Red=FP along dark cell perimeter & gap; Yellow=FN).",
            s_cap,
        )
    )

    # Section V
    story.append(Paragraph("V. RESTORATION & FREQUENCY FILTERING (FATMA & MARIAM)", s_h1))
    story.append(
        Paragraph(
            "Deterministic <code>seed=42</code> noise generators model additive Gaussian, Salt-and-Pepper, multiplicative Speckle, and "
            "Poisson shot noise (<code>src/data.py</code>). Across 20 Dev images and 8 noise conditions, we compared 9 spatial/frequency "
            "restoration filters (Table IV). Our pure-NumPy <code>median_filter_numpy</code> uses zero-copy <code>sliding_window_view</code> "
            "with O(K) <code>np.partition</code>, achieving bit parity against <code>scipy.ndimage.median_filter(mode='mirror')</code>. "
            "Under 5% Salt-and-Pepper noise, 3x3 Median achieves <b>45.52 dB</b> PSNR (+18.66 dB over 3x3 Mean at 26.86 dB), confirming "
            "Hypothesis H2, whereas 3x3 Min expands pepper pixels (`0`) and drops PSNR to 9.33 dB.",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Noise Condition", "Unfilt.", "Mean 3x3", "Med 3x3", "Med 5x5", "AlphaTrim", "Bilateral"],
                ["Gaussian s=15", "24.71", "33.84", "32.11", "34.97", "33.60", "31.93"],
                ["Gaussian s=25", "20.45", "29.72", "27.88", "31.50", "29.42", "24.51"],
                ["Gaussian s=35", "17.82", "27.03", "25.05", "28.93", "26.68", "20.18"],
                ["S&P d=0.02", "21.83", "31.00", "46.50", "42.25", "40.88", "21.96"],
                ["S&P d=0.05", "17.82", "26.86", "45.52", "41.96", "34.34", "17.96"],
                ["S&P d=0.10", "14.82", "23.54", "41.79", "41.16", "28.56", "14.95"],
                ["Speckle var=0.04", "17.23", "26.31", "24.32", "28.24", "26.02", "19.18"],
            ],
            [col_w * 0.25, col_w * 0.125, col_w * 0.125, col_w * 0.125, col_w * 0.125, col_w * 0.125, col_w * 0.125],
            font_size=6.3,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table IV: Mean restoration PSNR (dB) across noise models (Dev N=20).", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "m3_restoration_comparison.png",
            col_w,
            "Fig. 5: Visual EL crops comparing S&P and Gaussian restoration filters.",
            s_cap,
        )
    )
    story.append(
        Paragraph(
            "<b>Frequency Transfer Masks & Busbar Notch:</b> Separable pure-NumPy 2D DFT (<code>F = W_M f W_N^T</code>) matched "
            "<code>np.fft.fft2</code> within <code>8.29e-14</code> (DC=400.0+0j on 4x4 patch). Using radial frequency distance "
            "<code>D(u,v)</code> from centered DC, Ideal LPF passes <code>D &lt;= D0</code>, Butterworth passes "
            "<code>1/(1+(D/D0)^(2n))</code>, and Gaussian passes <code>exp(-D^2/(2*D0^2))</code>. Sweeping <code>D0={30, 60, 100}</code> "
            "(Table V) under sigma=20 noise showed Butterworth (<code>n=2, D0=60</code>) achieved peak denoising (<b>35.11 dB</b>), "
            "avoiding Ideal LPF sinc ringing around borders (Fig. 6). Pipeline B/C apply <code>vertical_axis_notch_mask</code> "
            "(<code>dc_radius=8.0, half_width=2.5</code>) to suppress periodic horizontal grid bars cleanly.",
            s_body,
        )
    )
    story.append(Paragraph("H_ILPF(u,v) = 1[D <= D0],   H_BLPF = 1/(1+(D/D0)^(2n)),   H_GLPF = exp(-D^2/(2*D0^2))", s_eq))
    story.append(Paragraph("H_W(u,v) = conj(H(u,v)) / (|H(u,v)|^2 + k_reg)", s_eq))
    story.append(
        _make_table(
            [
                ["Frequency Filter (Dev N=20)", "D0", "Clean PSNR (dB)", "Gauss s=20 PSNR (dB)"],
                ["Ideal LPF", "30 / 60 / 100", "30.36 / 37.30 / 42.62", "30.09 / 34.15 / 32.41"],
                ["Butterworth LPF (n=2)", "30 / 60 / 100", "31.50 / 38.30 / 43.52", "31.19 / 35.11 / 33.42"],
                ["Gaussian LPF", "30 / 60 / 100", "32.48 / 38.86 / 43.87", "32.01 / 34.81 / 32.54"],
                ["Butterworth HPF (n=2)", "30 / 60 / 100", "2.52 / 2.47 / 2.46", "2.80 / 2.77 / 2.75"],
                ["Busbar Notch Mask", "dc=8, w=2.5", "26.23", "20.84"],
            ],
            [col_w * 0.34, col_w * 0.22, col_w * 0.22, col_w * 0.22],
            font_size=6.5,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table V: Frequency filter PSNR across cutoffs D0={30, 60, 100} (Dev N=20).", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "m3_frequency_spectra_and_filters.png",
            col_w,
            "Fig. 6: Ideal LPF Gibbs ringing vs. Butterworth smoothing and vertical-axis busbar notch spectrum.",
            s_cap,
        )
    )

    # Section VI
    story.append(Paragraph("VI. SPATIAL ENHANCEMENT AND BORDER PARITY (FATIMA)", s_h1))
    story.append(
        Paragraph(
            "Pure-NumPy <code>convolve2d_numpy</code> verifies <code>(N-F+2P)/S+1 == N</code>, flips kernels by 180 degrees, and "
            "enforces non-duplicating <code>reflect</code> padding (<code>d c b | a b c d | c b a</code>), achieving <b>0.00</b> error "
            "vs <code>cv2.filter2D(..., BORDER_REFLECT_101)</code> and SciPy <code>mirror</code>. Pure-NumPy CDF histogram equalization "
            "<code>LUT[k] = round(255*(CDF[k]-CDF_min)/(N-CDF_min))</code> matches <code>cv2.equalizeHist</code> within 1 LSB "
            "(IEEE round-to-even at 127.5). Evaluating 11 enhancements on 40 Dev cells (Table VI) showed global Histogram Equalization "
            "magnified silicon texture noise (std 14.80 to 66.06) and collapsed ROI Otsu IoU to 0.0010. Quotient illumination flattening "
            "(<code>I / GaussianBlur(I, 35) * 180</code>) + tile-limited CLAHE (<code>clip=2.0</code>) normalizes cell vignetting so "
            "downstream local Sauvola thresholding captures dark anomalies.",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Enhancement Operator (Dev N=40)", "ROI Intensity Std", "ROI Otsu Mean IoU"],
                ["None (Raw Intensity)", "14.80", "0.0723"],
                ["Contrast Stretch (2–98%)", "23.41", "0.0674"],
                ["Laplacian Sharpen (alpha=0.5)", "15.31", "0.0590"],
                ["Gamma Correction (gamma=1.4)", "18.61", "0.0541"],
                ["Flatten + CLAHE (s=35, c=2.0)", "18.49", "0.0145"],
                ["Global Histogram Eq. (NumPy)", "66.06", "0.0010"],
            ],
            [col_w * 0.48, col_w * 0.26, col_w * 0.26],
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table VI: Impact of spatial enhancement operators on ROI contrast & Otsu IoU.", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "m3_enhancement_histograms.png",
            col_w,
            "Fig. 7: Raw EL vs. Histogram Eq., CLAHE, and Quotient Flatten+CLAHE images & histograms.",
            s_cap,
        )
    )

    # Section VII
    story.append(Paragraph("VII. SEGMENTATION, MORPHOLOGY & QUANTIFICATION (HABIBA)", s_h1))
    story.append(
        Paragraph(
            "Pipeline C connects eight classical stages: (1) 3x3 NumPy Median restoration; (2) Vertical-axis FFT busbar notching; "
            "(3) Quotient flattening + CLAHE; (4) Eroded active-cell ROI isolation retaining top-2 bright components eroded by 13 px "
            "to reject borders and the inter-cell gap; (5) Pure-NumPy integral-image Sauvola local thresholding:",
            s_body,
        )
    )
    story.append(Paragraph("T(r,c) = mu(r,c) * [1 + k * (sigma(r,c)/128 - 1)],   w=25, k=0.2", s_eq))
    story.append(
        Paragraph(
            "(6) Geometric horizontal busbar suppression removing elongated strips (<code>aspect >= 8.0, height <= 6, len >= 40</code>); "
            "(7) 3x3 rectangular <code>open_close</code> morphology (outperforming <code>close_open</code> on Dev: 0.0328 vs 0.0319), "
            "hole filling, and <code>min_area_px=40</code> component pruning (raising Dev sweep IoU from 0.0478 at 15 px to 0.1494 / "
            "0.1711); and (8) Connected-component quantification (area %, defect count, bounding boxes, centroids) driving experimental "
            "triage aligned with MSPS thresholds: <code>Grade A (&lt;=0.01%)</code>, <code>Grade B (0.01–0.10%)</code>, or "
            "<code>Grade C (&gt;0.10% or &gt;=3 defects)</code>.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>Ablations & Bonus O(HW) Speedup:</b> Controlled Dev ablations (Table VII) prove that removing active ROI+morphology drops "
            "IoU from 0.0805/0.1711 down to 0.0051, while removing busbar suppression drops IoU to 0.0088. Pure-NumPy Sobel gradients "
            "match <code>cv2.Sobel</code> to 0.0 error, and O(HW) integral-image rectangular erosion/dilation match <code>cv2.erode</code> "
            "bit-for-bit while running <b>4.81x faster</b> at <code>ksize=13</code> (208.23 ms -> 43.32 ms).",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Dev Ablation Variant (N=60)", "Mean IoU", "Mean Prec.", "Mean Recall"],
                ["Pipeline C (Sauvola w=25, a=40)", "0.1711", "0.5051", "0.2476"],
                ["Pipeline C (Adaptive c=22, a=60)", "0.1517", "0.3959", "0.2254"],
                ["A4_thresh_sauvola (a=15 sweep base)", "0.0805", "0.3155", "0.1142"],
                ["A5_roi_no_morph", "0.0470", "0.0934", "0.1151"],
                ["A4_thresh_otsu (w/ ROI+Morph)", "0.0096", "0.4139", "0.0098"],
                ["A7_no_notch_no_busbar_supp", "0.0088", "0.0160", "0.0239"],
                ["A5_no_roi_no_morph", "0.0051", "0.1098", "0.0054"],
                ["A1_no_enhancement (Sauvola k=0.2)", "0.0000", "0.0000", "0.0000"],
            ],
            [col_w * 0.49, col_w * 0.17, col_w * 0.17, col_w * 0.17],
            font_size=6.5,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table VII: Selected Dev-set sweeps and controlled ablations (N=60 Dev).", s_cap)])
    sweeps_df = pd.read_csv(RES_DIR / "m4_parameter_sweeps_dev.csv")
    sw_rows = [["Sweep Parameter", "Value", "IoU", "Prec.", "Recall"]]
    for _, sr in sweeps_df.iterrows():
        sw_rows.append(
            [
                str(sr["sweep"]).replace("frequency_butterworth_", "freq_butt_").replace("adaptive_", "adapt_"),
                str(sr["value"]),
                f"{float(sr['mean_iou']):.4f}",
                f"{float(sr['mean_precision']):.3f}",
                f"{float(sr['mean_recall']):.3f}",
            ]
        )
    story.append(
        _make_table(
            sw_rows,
            [col_w * 0.36, col_w * 0.16, col_w * 0.16, col_w * 0.16, col_w * 0.16],
            font_size=5.9,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table VII-B: Complete one-factor Dev parameter sweeps (N=60 Dev).", s_cap)])
    story.append(
        _make_table(
            [
                ["Pipeline C Stage", "Input Dtype -> Output Dtype", "Border Mode & Parity"],
                ["1. Median Filter (3x3)", "uint8 -> uint8 [0,255]", "reflect == mirror"],
                ["2. Busbar FFT Notch", "uint8 -> uint8 [0,255]", "Centered float64 FFT"],
                ["3. Flatten + CLAHE", "uint8 -> uint8 [0,255]", "Gaussian s=35 BORDER_REFLECT_101"],
                ["4. Active-Cell ROI", "uint8 -> uint8 {0,1}", "Top-2 bright blobs eroded 13 px"],
                ["5. Integral Sauvola", "uint8 -> uint8 {0,1}", "reflect padded O(1)/px window"],
                ["6. Busbar Suppression", "uint8 {0,1} -> {0,1}", "Reject aspect>=8, h<=6, L>=40"],
                ["7. Morphology (O(HW))", "uint8 {0,1} -> {0,1}", "Zero-pad == cv2.BORDER_CONSTANT"],
                ["8. CC Triage Grading", "uint8 {0,1} -> dict", "8-conn area% vs MSPS Grade A/B/C"],
            ],
            [col_w * 0.31, col_w * 0.33, col_w * 0.36],
            font_size=6.2,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table VII-C: Pipeline C end-to-end tensor contract and parity architecture.", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "m4_sweeps_and_ablations_dev.png",
            col_w,
            "Fig. 8: Adaptive C-offset sweep & controlled ablation IoU rankings on Dev subset.",
            s_cap,
        )
    )

    # Section VIII
    story.append(Paragraph("VIII. HELD-OUT TEST EVALUATION, ROBUSTNESS & FAILURE ANALYSIS", s_h1))
    story.append(
        Paragraph(
            "After freezing <code>configs/frozen_manifest.json</code>, every pipeline ran once on all <b>503 held-out Test images</b> "
            "(Table VIII). Pipeline C had similar mean IoU on Dev (<b>0.2373</b> IoU) to unseen Test (<b>0.2384</b> IoU, max 0.9315, "
            "Dice 0.3216, precision 0.3317, recall 0.5384, pixel accuracy 0.9972) — a <b>140x IoU improvement</b> over Baseline 1 and "
            "<b>217x</b> over Baseline 0. The local compute-time sum was <b>454.59 s</b>. In the saved Colab run, final C processed 503 images in <b>133.94 s</b> wall time (B0+B1+C: 184.77 s). Local C had "
            "Pipeline C averaging 570 ms/image (enhancement 154 ms, morphology 147 ms, ROI+Seg 117 ms, FFT 99 ms, median 43 ms).",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Pipeline (Test N=503)", "IoU (Std)", "Dice", "P / R", "AreaErr%", "Time (s)"],
                ["Baseline 0 (I<127)", f"{b0_row['mean_iou']:.4f} (.002)", f"{b0_row['mean_dice']:.4f}", ".001/.133", f"{b0_row['mean_area_error_pct']:.2f}", f"{b0_row['total_runtime_s']:.2f}"],
                ["Baseline 1 (Otsu+Op)", f"{b1_row['mean_iou']:.4f} (.003)", f"{b1_row['mean_dice']:.4f}", ".002/.236", f"{b1_row['mean_area_error_pct']:.2f}", f"{b1_row['total_runtime_s']:.2f}"],
                ["Pipeline A (Flat+Otsu)", f"{pa_row['mean_iou']:.4f} (.003)", f"{pa_row['mean_dice']:.4f}", ".003/.619", f"{pa_row['mean_area_error_pct']:.2f}", f"{pa_row['total_runtime_s']:.2f}"],
                ["Pipeline B (Notch+Adp)", f"{pb_row['mean_iou']:.4f} (.007)", f"{pb_row['mean_dice']:.4f}", ".005/.291", f"{pb_row['mean_area_error_pct']:.2f}", f"{pb_row['total_runtime_s']:.2f}"],
                ["Pipeline C (Full DIP)", f"{pc_row['mean_iou']:.4f} (.259)", f"{pc_row['mean_dice']:.4f}", ".332/.538", f"{pc_row['mean_area_error_pct']:.2f}", f"{pc_row['total_runtime_s']:.2f}"],
            ],
            [col_w * 0.30, col_w * 0.18, col_w * 0.11, col_w * 0.15, col_w * 0.13, col_w * 0.13],
            font_size=6.3,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table VIII: Frozen Held-Out Test benchmark across all 503 MSPS test images.", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "report_fig4_test_comparison.png",
            col_w,
            "Fig. 9: Held-out Test Mean IoU, Dice, and total CPU execution time comparison (N=503).",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "report_fig5_pipeline_c_stages.png",
            col_w,
            "Fig. 10: Stage-by-stage Pipeline C progression on highest-scoring Test image (IoU=0.9315).",
            s_cap,
        )
    )
    story.append(
        Paragraph(
            "<b>Noise Robustness (3 Levels x 3 Seeds, N=30 Test):</b> Salt-and-Pepper noise up to 5% left Pipeline C accuracy completely "
            "invariant (0.2416 +/- 0.0002 IoU, restored PSNR 45.33 dB), whereas high Gaussian noise (sigma=10 -> 20 -> 30) decreased IoU "
            "(0.2151 -> 0.0917 -> 0.0402) as broadband noise compressed Sauvola local contrast margins (Table IX, Fig. 11).",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Degradation (3 Seeds)", "Pipeline B IoU (+/-Std)", "Pipeline C IoU (+/-Std)", "Restored PSNR"],
                ["Clean (0.0)", "0.0062 +/- 0.0000", "0.2359 +/- 0.0000", "inf"],
                ["Gaussian sigma=10", "0.0064 +/- 0.0003", "0.2151 +/- 0.0075", "35.33 dB"],
                ["Gaussian sigma=20", "0.0048 +/- 0.0002", "0.0917 +/- 0.0091", "29.77 dB"],
                ["Gaussian sigma=30", "0.0025 +/- 0.0001", "0.0402 +/- 0.0058", "26.37 dB"],
                ["Salt & Pepper d=0.01", "0.0062 +/- 0.0000", "0.2365 +/- 0.0006", "46.65 dB"],
                ["Salt & Pepper d=0.05", "0.0062 +/- 0.0000", "0.2416 +/- 0.0002", "45.33 dB"],
            ],
            [col_w * 0.28, col_w * 0.25, col_w * 0.27, col_w * 0.20],
            font_size=6.5,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table IX: Controlled 3x3 robustness across seeds [42, 101, 202] (N=30 Test).", s_cap)])
    story.extend(
        _fig(
            FIG_DIR / "report_fig6_robustness.png",
            col_w,
            "Fig. 11: Pipeline C vs. Pipeline B noise robustness curves (mean +/- std over 3 seeds).",
            s_cap,
        )
    )
    story.append(
        Paragraph(
            "<b>Worst-20 Held-Out Test Failure Analysis:</b> A numerical categorization of the 20 lowest-IoU Test predictions suggests four failure modes (six archived visual montages; further visual review required) "
            "(Fig. 12): (1) <b>8/20 (40%)</b> <i>busbar_border_or_noise_false_positives</i> (most frequent failing stage: fractured busbars "
            "below aspect 8.0 or textured dark regions); (2) <b>6/20 (30%)</b> <i>partial_overlap_or_fragmented_crack</i>; (3) <b>4/20 "
            "(20%)</b> <i>missed_subtle_defect_false_negative</i>; and (4) <b>2/20 (10%)</b> <i>low_contrast_or_bright_defect</i> "
            "(e.g., <code>First__20210511165619_4</code> with contrast gap -8.40). A separate diagnostic fix using localized adaptive "
            "thresholding (<code>block=31, c=14, min_area=20</code>) improved worst-20 IoU from 0.0000 to 0.0086 without modifying "
            "frozen Test scores.",
            s_body,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "m4_failure_taxonomy.png",
            col_w,
            "Fig. 12: Failure taxonomy distribution across the 20 worst held-out Test images.",
            s_cap,
        )
    )
    fail_rows = [["#", "Test Image ID", "GT/Pred px", "Gap", "Category"]]
    for _, fr in fail.iterrows():
        short_id = str(fr["image_id"]).replace("MSPS/test/", "")
        short_cat = str(fr["failure_category"]).replace("_false_positives", "_FP").replace("_false_negative", "_FN")
        fail_rows.append(
            [
                str(int(fr["rank"])),
                short_id[:20],
                f"{int(fr['gt_area_px'])}/{int(fr['pred_area_px'])}",
                f"{float(fr['contrast_gap']):.1f}",
                short_cat[:24],
            ]
        )
    story.append(
        _make_table(
            fail_rows,
            [col_w * 0.07, col_w * 0.30, col_w * 0.17, col_w * 0.11, col_w * 0.35],
            font_size=5.8,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table X-A: Top-20 worst Pipeline C held-out Test cases (all IoU=0.0000).", s_cap)])
    story.append(
        _make_table(
            [
                ["Pipeline C Stage", "Mean / Img", "Total 503 Test", "Share"],
                ["Spatial Median (3x3)", "42.56 ms", "21.41 s", "7.5%"],
                ["Frequency Busbar Notch", "99.12 ms", "49.86 s", "17.4%"],
                ["Flatten + CLAHE", "154.37 ms", "77.65 s", "27.1%"],
                ["ROI + Sauvola + Busbar", "116.65 ms", "58.68 s", "20.4%"],
                ["Morphology + Area>=40", "147.35 ms", "74.12 s", "25.8%"],
                ["CC Triage Grading", "10.40 ms", "5.23 s", "1.8%"],
            ],
            [col_w * 0.38, col_w * 0.22, col_w * 0.24, col_w * 0.16],
            font_size=6.5,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table X-B: Pipeline C stage-level CPU runtime breakdown (Test N=503).", s_cap)])
    story.extend(
        _fig(
            RES_DIR / "failure_analysis" / "failure_rank_01_MSPS_test_Third__20210509140433_4.png",
            col_w,
            "Fig. 13: Failure Rank #1 (missed subtle crack) stage-by-stage walkthrough vs. GT.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            RES_DIR / "failure_analysis" / "failure_rank_05_MSPS_test_First__20210511165246_3.png",
            col_w,
            "Fig. 14: Failure Rank #5 (busbar/noise FP leakage, pred=7,167 px) stage breakdown.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            RES_DIR / "failure_analysis" / "failure_rank_06_MSPS_test_First__20210511165619_4.png",
            col_w,
            "Fig. 15: Failure Rank #6 (bright-polarity outlier, contrast_gap=-8.40) stage breakdown.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "pipeline_c_test_best_MSPS_test_First__20210511165311_5.png",
            col_w,
            "Fig. 16: Held-out Test Pipeline C best prediction error map (Green=TP, IoU=0.9315).",
            s_cap,
        )
    )
    story.extend(
        _fig(
            RES_DIR / "failure_analysis" / "failure_rank_02_MSPS_test_First_101_20210706215956_5.png",
            col_w,
            "Fig. 17: Failure Rank #2 (low contrast_gap=6.53, diffuse noise false positives).",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "pipeline_b_test_best_MSPS_test_First__20210512060005_1.png",
            col_w,
            "Fig. 18: Pipeline B best Test sample still suffers border FPs without Active ROI.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            FIG_DIR / "pipeline_a_test_best_MSPS_test_First__20210512060005_1.png",
            col_w,
            "Fig. 19: Pipeline A best Test sample highlights border leakage under global Otsu.",
            s_cap,
        )
    )
    story.extend(
        _fig(
            RES_DIR / "failure_analysis" / "failure_rank_03_MSPS_test_First_101_20210707042909_2.png",
            col_w,
            "Fig. 20: Failure Rank #3 (fragmented crack 276 px GT vs 154 px predicted).",
            s_cap,
        )
    )

    # Section IX
    story.append(Paragraph("IX. DEPLOYMENT, BONUS WORK & TEAM CONTRIBUTIONS", s_h1))
    story.append(
        Paragraph(
            "A 6-module Streamlit web interface (<code>app/streamlit_app.py</code>) provides real-time inspection, stage sliders, "
            "noise robustness testing, algorithm comparison, experiment dashboards, and downloadable inspection reports. "
            "Unseen-image CLI execution (<code>python -m src.run_pipeline --config configs/pipeline_c.yaml --input &lt;img&gt;</code>) "
            "runs standalone without ground truth. Bonus implementations include: (1) GitHub Actions workflow configured; 56 local pytest tests passed in the review environment; remote CI has not been verified, "
            "no ML imports, core modules, data, tests and app comply with 95-character limit; (2) O(HW) integral-image morphology delivering <b>4.81x</b> speedup at ksize=13; "
            f"and (3) lossless canonical Huffman-RLE mask compression (<code>src/compression.py</code>) reaching <b>"
            f"{cmp_df['gt_huffman_ratio'].mean():.2f}x</b> (GT) and <b>{cmp_df['pred_huffman_ratio'].mean():.2f}x</b> (Pred) mean "
            "compression across 100 test masks.",
            s_body,
        )
    )
    story.append(
        _make_table(
            [
                ["Member", "Owned Modules & NumPy Ops", "Assigned Evidence / Responsibilities"],
                ["Mariam", "Metrics, Freq Masks, Pipeline, CLI, UI", "4x4 metrics, notch masks, full Test & <10m CPU integration"],
                ["Fatma", "Data, Noise, Restoration, DFT, Compression", "1,507 MSPS audit, 45.5 dB Median, 8.29e-14 DFT, Huffman"],
                ["Fatima", "EDA Notebooks, Enhancement, Figures", "1,004 EDA, res/quant limits, Convolve2D 0.0 parity, CLAHE"],
                ["Habiba", "Baselines, Seg, Morphology, Failure", "B0/B1, Sobel/Otsu/Sauvola, 4.81x O(HW) morph, Top-20 failure"],
            ],
            [col_w * 0.16, col_w * 0.40, col_w * 0.44],
            font_size=6.5,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table X: 4-member ownership consolidation (pending formal instructor approval).", s_cap)])
    story.append(
        _make_table(
            [
                ["Bonus Benchmark", "Baseline / Raw", "SolarEye Optimized", "Verified Gain"],
                ["O(HW) Erosion k=13", f"{spd['naive_sliding_window_ms']} ms", f"{spd['integral_image_ohw_ms']} ms", f"{spd['speedup_x']}x faster"],
                ["GT Huffman Compression", "377,600 B raw", f"{cmp_df['gt_huffman_bytes'].mean():.1f} B mean", f"{cmp_df['gt_huffman_ratio'].mean():.1f}x ratio"],
                ["Pred Huffman Compression", "377,600 B raw", f"{cmp_df['pred_huffman_bytes'].mean():.1f} B mean", f"{cmp_df['pred_huffman_ratio'].mean():.1f}x ratio"],
            ],
            [col_w * 0.28, col_w * 0.24, col_w * 0.26, col_w * 0.22],
            font_size=6.3,
        )
    )
    story.extend([Spacer(1, 3), Paragraph("Table XI: Verified bonus computational speedup & lossless mask compression results.", s_cap)])

    # Section X
    story.append(Paragraph("X. CONCLUSION AND FUTURE CLASSICAL IMPROVEMENTS", s_h1))
    story.append(
        Paragraph(
            "SolarEye proves that a transparent, zero-ML classical DIP pipeline improves real photovoltaic EL segmentation IoU by "
            "<b>140x</b> over Otsu + morphological opening (0.0017 -> 0.2384) and <b>217x</b> over fixed thresholding (0.0011 -> 0.2384) "
            "while running all five benchmark pipelines on CPU in 7.58 minutes. Future non-ML work includes multi-orientation Gabor "
            "crack filters, adaptive Hough line subtraction prior to connected-component pruning, and local directional contrast "
            "hysteresis to capture faint hairline cracks.",
            s_body,
        )
    )

    # References & Appendix (excluded from 8-10 body page count)
    story.append(PageBreak())
    ref_heading = Paragraph("REFERENCES", s_h1)
    ref_heading._is_ref_marker = True
    story.append(ref_heading)
    refs = [
        "[1] S. Zhao, Y. Hao, C. Wang, and Q. Li, <i>MSPS: Monocrystalline Silicon Photovoltaic Cell Defect Segmentation Dataset</i>, Zenodo doi:10.5281/zenodo.21549573, CC BY 4.0.",
        "[2] R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. Pearson, 2018.",
        "[3] J. Sauvola and M. Pietikainen, \"Adaptive document image binarization,\" <i>Pattern Recognition</i>, vol. 33, no. 2, pp. 225–236, 2000.",
        "[4] N. Otsu, \"A threshold selection method from gray-level histograms,\" <i>IEEE Trans. Syst., Man, Cybern.</i>, vol. 9, no. 1, pp. 62–66, 1979.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_body))

    story.append(Paragraph("APPENDIX A — PURE NUMPY PARITY & HAND VERIFICATION", s_h1))
    story.append(
        Paragraph(
            f"Verified parity summary (<code>experiments/verify_hand_math.py</code>): Mariam MSE=2.0 (0.0 skimage diff), "
            f"PSNR={hand['Mariam_Metrics_FreqMasks']['psnr_4x4']:.4f} dB, empty IoU=1.0; Fatma Median spike 255->100 (SciPy mirror parity), "
            f"4x4 DFT DC=400.0+0j (max diff vs fft2 = {hand['Fatma_Noise_Restoration_DFT']['dft_max_abs_diff_vs_fft2']:.2e}); "
            f"Fatima Convolve2D 0.0 diff vs cv2.BORDER_REFLECT_101, HistEq 1-LSB IEEE rounding diff; Habiba Sobel 0.0 diff vs cv2, "
            f"binary erosion/dilation exact cv2 bit parity, O(HW) k=13 speedup = {spd['speedup_x']}x.",
            s_body,
        )
    )
    story.append(Paragraph("APPENDIX B — ACADEMIC INTEGRITY & AI-ASSISTANCE DISCLOSURE", s_h1))
    story.append(
        Paragraph(
            "AI tools assisted with scaffolding, algorithm and pipeline code, tests, experiments, documentation and formatting. Assigned ownership is not proof of student authorship. The course requires students to implement and explain their own work. Recorded mathematical "
            "derivations, NumPy implementations, unit assertions (56/56 passing in local review), Dev ablations, and frozen Test metrics were executed "
            "and verified reproducibly from code in <code>src/</code>, <code>experiments/</code>, and <code>tests/</code>.",
            s_body,
        )
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)
    pdf_doc = pymupdf.open(str(out_path))
    total_pages = len(pdf_doc)
    ref_page = None
    for i, page in enumerate(pdf_doc, start=1):
        if "REFERENCES" in page.get_text("text"):
            ref_page = i
            break
    pdf_doc.close()
    body_pages = (ref_page - 1) if ref_page is not None else total_pages
    print(f"Built {out_path} -> total_pages={total_pages}, body_pages_before_refs={body_pages}")
    return body_pages


if __name__ == "__main__":
    bp1 = build_pdf(OUT_SCRATCH)
    bp2 = build_pdf(OUT_REPORT)
    assert 8 <= bp1 <= 10, f"Expected 8-10 body pages before References, got {bp1}!"
