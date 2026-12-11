"""Generate `notebooks/02_results.ipynb` and `notebooks/00_SolarEye_Final_Colab.ipynb`.

Builds completely portable notebooks without Windows paths and with Colab CPU
reproducibility (including GitHub clone / ZIP setup and Zenodo MD5 verification).
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parent.parent


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def _code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip() + "\n")


def build_results_notebook() -> Path:
    """Create Milestone 4 publication-figures notebook `notebooks/02_results.ipynb`."""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            "# SolarEye — Milestone 4 Reproducible Results & Publication Figures\n\n"
            "**Owners:** Fatima (Figures & Visualization) & Mariam (Aggregation & Metrics)  \n"
            "**Scope:** Generates all Milestone 3/4 comparison tables and publication figures "
            "directly from frozen Dev/Test CSV outputs in `experiments/results/`."
        ),
        _code(
            """
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "experiments" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

log_df = pd.read_csv(ROOT / "experiments" / "experiment_log.csv")
print(f"Total logged experiments: {len(log_df)}")
log_df.tail(10)
            """
        ),
        _md("## 1. Frozen Held-Out Test Comparison (`N = 503` Images)"),
        _code(
            """
frozen_df = pd.read_csv(RES_DIR / "frozen_test_summary.csv")
cols = [
    "pipeline", "num_images", "mean_iou", "std_iou",
    "mean_dice", "mean_precision", "mean_recall",
    "mean_pixel_accuracy", "mean_area_error_pct", "total_runtime_s",
]
print(frozen_df[cols].to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
colors = ["#95a5a6", "#7f8c8d", "#3498db", "#e67e22", "#1b4f72"]
axes[0].bar(frozen_df["pipeline"], frozen_df["mean_iou"], color=colors)
axes[0].set_title("Held-Out Test Mean IoU (N=503)")
axes[0].set_ylabel("Mean IoU")
axes[0].tick_params(axis="x", rotation=20)
for idx, val in enumerate(frozen_df["mean_iou"]):
    axes[0].text(idx, val + 0.002, f"{val:.4f}", ha="center", fontsize=8)

axes[1].bar(frozen_df["pipeline"], frozen_df["mean_dice"], color=colors)
axes[1].set_title("Held-Out Test Mean Dice (N=503)")
axes[1].set_ylabel("Mean Dice")
axes[1].tick_params(axis="x", rotation=20)
for idx, val in enumerate(frozen_df["mean_dice"]):
    axes[1].text(idx, val + 0.002, f"{val:.4f}", ha="center", fontsize=8)

axes[2].bar(frozen_df["pipeline"], frozen_df["total_runtime_s"], color=colors)
axes[2].set_title("CPU Runtime on 503 Held-Out Images (s)")
axes[2].set_ylabel("Seconds")
axes[2].tick_params(axis="x", rotation=20)
for idx, val in enumerate(frozen_df["total_runtime_s"]):
    axes[2].text(idx, val + 1.5, f"{val:.1f}s", ha="center", fontsize=8)

plt.tight_layout()
out_bar = FIG_DIR / "report_fig4_test_comparison.png"
fig.savefig(out_bar, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_bar.relative_to(ROOT))
            """
        ),
        _md("## 2. Noise Robustness (`3 Noise Levels x 3 Seeds`, Mean +/- Std)"),
        _code(
            """
rob_df = pd.read_csv(RES_DIR / "m4_robustness_study.csv")
print(rob_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for idx, (ntype, xlabel, title) in enumerate([
    ("gaussian", "Gaussian sigma", "IoU Under Gaussian Noise (Mean +/- Std)"),
    ("salt_pepper", "Salt-and-Pepper Density", "IoU Under Impulse Noise (Mean +/- Std)"),
]):
    for pname, col in [("pipeline_c", "#1b4f72"), ("pipeline_b", "#e67e22")]:
        c_row = rob_df[(rob_df["pipeline"] == pname) & (rob_df["noise_type"] == "clean")]
        sub = rob_df[(rob_df["pipeline"] == pname) & (rob_df["noise_type"] == ntype)]
        xs = [0.0] + sub["level"].tolist()
        ys = [float(c_row["mean_iou"].iloc[0])] + sub["mean_iou"].tolist()
        es = [0.0] + sub["std_iou_across_seeds"].tolist()
        axes[idx].errorbar(xs, ys, yerr=es, marker="o", lw=2, capsize=4, label=pname, color=col)
    axes[idx].set_xlabel(xlabel)
    axes[idx].set_ylabel("Mean IoU (3 seeds)")
    axes[idx].set_title(title)
    axes[idx].grid(True, alpha=0.3)
    axes[idx].legend()

plt.tight_layout()
out_rob = FIG_DIR / "report_fig6_robustness.png"
fig.savefig(out_rob, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_rob.relative_to(ROOT))
            """
        ),
        _md("## 3. Stage-by-Stage Qualitative Progression & Failure Taxonomy (`>= 20` Cases)"),
        _code(
            """
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import load_image_mask_pair
from src.pipeline import run_single_image

cfg_c = load_config(ROOT / "configs" / "pipeline_c.yaml")
pc_df = pd.read_csv(RES_DIR / "pipeline_c_test_per_image.csv").sort_values("iou", ascending=False)
best_row = pc_df.iloc[0]

img, gt = load_image_mask_pair(ROOT / best_row["image_path"], ROOT / best_row["mask_path"], grayscale=True)
res = run_single_image(img, cfg_c)
stages = res["stages"]

fig, axes = plt.subplots(2, 4, figsize=(15, 7))
items = list(stages.items()) + [("08_ground_truth", (gt * 255).astype(np.uint8))]
for ax, (name, arr) in zip(axes.ravel(), items):
    ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
    ax.set_title(name, fontsize=9)
    ax.axis("off")
fig.suptitle(
    f"Pipeline C Best Test Sample: {best_row['image_id']} | IoU={best_row['iou']:.4f} | Grade={res['triage_label']}",
    fontsize=11,
)
plt.tight_layout()
out_prog = FIG_DIR / "report_fig5_pipeline_c_stages.png"
fig.savefig(out_prog, dpi=180, bbox_inches="tight")
plt.close(fig)

fail_df = pd.read_csv(RES_DIR / "failure_analysis" / "failure_analysis_top20.csv")
print("Failure Taxonomy Counts (Worst 20 Test Cases):")
print(fail_df["failure_category"].value_counts().to_string())
            """
        ),
        _md("## 4. Restoration, Parameter Sweeps, Ablations & Bonus Summaries"),
        _code(
            """
rest_df = pd.read_csv(RES_DIR / "m3_restoration_study.csv")
abl_df = pd.read_csv(RES_DIR / "m4_ablation_studies_dev.csv")
cmp_df = pd.read_csv(RES_DIR / "bonus_compression_benchmark.csv")
spd_df = pd.read_csv(RES_DIR / "bonus_morphology_speedup.csv")

print("Salt-and-Pepper (d=0.05) Top 3 Filters:")
print(
    rest_df[(rest_df["noise_type"] == "salt_pepper") & (rest_df["noise_params"].str.contains("0.05"))]
    .sort_values("mean_psnr_db", ascending=False)
    .head(3)[["filter_method", "mean_mse", "mean_psnr_db"]]
    .to_string(index=False)
)
print("\\nTop Dev Ablation Variants:")
print(abl_df.sort_values("mean_iou", ascending=False).head(5)[["ablation_variant", "noise_mode", "mean_iou", "mean_precision"]].to_string(index=False))
print("\\nBonus Speedup:", spd_df.to_dict(orient="records")[0])
print(f"Bonus Huffman Mean Ratio (100 Test Masks): GT={cmp_df['gt_huffman_ratio'].mean():.2f}x, Pred={cmp_df['pred_huffman_ratio'].mean():.2f}x")
            """
        ),
    ]
    out_p = ROOT / "notebooks" / "02_results.ipynb"
    nbf.write(nb, out_p)
    return out_p


def build_final_colab_notebook() -> Path:
    """Create 14-section portable Colab notebook `notebooks/00_SolarEye_Final_Colab.ipynb`."""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            "# SolarEye — Complete CSE281 End-to-End Classical DIP Pipeline (Final Google Colab Edition)\n\n"
            "**Course:** CSE281 Digital Image Processing — Alamein International University  \n"
            "**Repository:** `https://github.com/mariam123ahmed/SolarEye`  \n"
            "**Team:** Mariam (Tech Lead, Metrics, Freq Masks, Integration) · Fatma (Data, Restoration, Freq) · "
            "Fatima (EDA, Spatial Enhancement) · Habiba (Segmentation, Morphology, Failure Analysis)  \n"
            "**Strict Policy:** 100% Classical Digital Image Processing (no ML/DL/neural networks). "
            "CPU end-to-end test execution `< 10` minutes (`seed=42`, `dark_defects=True`, `{0, 1}` masks)."
        ),
        _md("## Section 1 — Portable Project Setup & Pinned Environment Verification"),
        _code(
            """
import os
import platform
import subprocess
import sys
from pathlib import Path

print("Python:", sys.version.split()[0], "| Platform:", platform.platform())

# Auto-detect local repo root or clone from GitHub when running inside fresh Google Colab
cwd = Path.cwd()
if (cwd / "src" / "pipeline.py").exists():
    PROJECT_ROOT = cwd
elif (cwd.parent / "src" / "pipeline.py").exists():
    PROJECT_ROOT = cwd.parent
else:
    target = Path("/content/SolarEye")
    if not target.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/mariam123ahmed/SolarEye.git", str(target)],
            check=True,
        )
    PROJECT_ROOT = target

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# In Google Colab, install exact pinned classical-DIP requirements
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

import cv2
import matplotlib
import numpy as np
import pandas as pd
import scipy
import skimage

print("PROJECT_ROOT:", PROJECT_ROOT)
print(
    f"numpy={np.__version__} scipy={scipy.__version__} cv2={cv2.__version__} "
    f"skimage={skimage.__version__} pandas={pd.__version__} matplotlib={matplotlib.__version__}"
)
            """
        ),
        _md("## Section 2 — Dataset Download (Zenodo MD5 Verified) & Automated Split Validation"),
        _code(
            """
import json

val_report_path = PROJECT_ROOT / "data" / "validation_report.json"
msps_dir = PROJECT_ROOT / "data" / "raw" / "msps"

if not msps_dir.exists() or not (PROJECT_ROOT / "data" / "splits" / "test_manifest.csv").exists():
    subprocess.run([sys.executable, "data/download_dataset.py", "--dataset", "msps", "--out_dir", "data/raw/msps"], check=True)
    subprocess.run(
        [
            sys.executable,
            "data/validate_dataset.py",
            "--data_dir",
            "data/raw/msps",
            "--out_report",
            "data/validation_report.json",
        ],
        check=True,
    )
else:
    print("Verified local MSPS directory and Dev/Test splits already present; skipping re-download.")

report = json.loads(val_report_path.read_text(encoding="utf-8"))
counts = report["counts"]
dev_df_chk = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "dev_manifest.csv")
test_df_chk = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test_manifest.csv")
sha_overlap = len(set(dev_df_chk["image_sha256"]) & set(test_df_chk["image_sha256"]))
print("Validation status:", report["status"])
print(
    f"Matched pairs: {counts['matched_pairs']} | "
    f"Dev={len(dev_df_chk)}, Test={len(test_df_chk)}"
)
print("Dark-defect polarity fraction:", round(report["dark_defect_polarity_fraction"], 4))
print(
    "Corrupt / Dim Mismatch / SHA Overlap:",
    counts["corrupt_files"],
    counts["dimension_mismatches"],
    sha_overlap,
)
            """
        ),
        _md("## Section 3 — Unit & Contract Verification Suite (`pytest`)"),
        _code(
            """
proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
print(proc.stdout.strip())
assert proc.returncode == 0, proc.stderr
            """
        ),
        _md("## Section 4 — Exploratory Analysis: Intensity Histograms & Centered 2D Log-FFT"),
        _code(
            """
import matplotlib.pyplot as plt
from src.data import load_image_mask_pair
from src.frequency import compute_fft_spectrum

dev_df = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "dev_manifest.csv")
row = dev_df.iloc[0]
sample_img, sample_gt = load_image_mask_pair(
    PROJECT_ROOT / row["image_path"], PROJECT_ROOT / row["mask_path"], grayscale=True
)
_, log_spec = compute_fft_spectrum(sample_img)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].imshow(sample_img, cmap="gray")
axes[0].set_title(f"Dev EL Sample ({sample_img.shape})")
axes[0].axis("off")
axes[1].hist(sample_img.ravel(), bins=64, range=(0, 255), color="steelblue")
axes[1].set_title("Intensity Histogram (Dark Borders + Silicon)")
axes[2].imshow(log_spec, cmap="magma")
axes[2].set_title("Centered 2D Log-Magnitude Spectrum")
axes[2].axis("off")
plt.tight_layout()
plt.show()
            """
        ),
        _md("## Section 5 — Deterministic Noise Synthesis (`seed=42`) & Spatial Restoration Comparison"),
        _code(
            """
from src.data import add_gaussian_noise, add_salt_pepper_noise
from src.metrics import compute_psnr
from src.restoration import (
    alpha_trimmed_mean_filter_numpy,
    bilateral_denoise,
    mean_filter_spatial,
    median_filter_numpy,
)

sp_noisy = add_salt_pepper_noise(sample_img, density=0.05, seed=42)
g_noisy = add_gaussian_noise(sample_img, sigma=25.0, seed=42)

med_sp = median_filter_numpy(sp_noisy, ksize=3)
mean_sp = mean_filter_spatial(sp_noisy, ksize=3)
alpha_sp = alpha_trimmed_mean_filter_numpy(sp_noisy, ksize=3, d=2)
bilat_g = bilateral_denoise(g_noisy, d=5, sigma_color=25.0, sigma_space=5.0)

print(f"S&P d=0.05 PSNR (dB) -> Noisy: {compute_psnr(sample_img, sp_noisy):.2f} | Mean 3x3: {compute_psnr(sample_img, mean_sp):.2f} | Alpha-Trimmed: {compute_psnr(sample_img, alpha_sp):.2f} | Median NumPy 3x3: {compute_psnr(sample_img, med_sp):.2f}")
print(f"Gauss s=25 PSNR (dB) -> Noisy: {compute_psnr(sample_img, g_noisy):.2f} | Bilateral: {compute_psnr(sample_img, bilat_g):.2f}")
            """
        ),
        _md("## Section 6 — Frequency-Domain Masks, Gibbs Ringing vs Smooth Roll-Off & Busbar Notching"),
        _code(
            """
from src.frequency import apply_frequency_mask
from src.frequency_masks import (
    butterworth_frequency_mask,
    gaussian_frequency_mask,
    ideal_frequency_mask,
    vertical_axis_notch_mask,
)

ideal_m = ideal_frequency_mask(sample_img.shape, cutoff=60.0, highpass=False)
butt_m = butterworth_frequency_mask(sample_img.shape, cutoff=60.0, order=2, highpass=False)
gauss_m = gaussian_frequency_mask(sample_img.shape, cutoff=60.0, highpass=False)
notch_m = vertical_axis_notch_mask(sample_img.shape, dc_preserve_radius=8.0, half_width=2.5)

g20 = add_gaussian_noise(sample_img, sigma=20.0, seed=42)
print(
    f"Gauss sigma=20 LPF PSNR (D0=60): Ideal={compute_psnr(sample_img, apply_frequency_mask(g20, ideal_m)):.2f} dB | "
    f"Butterworth={compute_psnr(sample_img, apply_frequency_mask(g20, butt_m)):.2f} dB | "
    f"Gaussian={compute_psnr(sample_img, apply_frequency_mask(g20, gauss_m)):.2f} dB"
)
notch_out = apply_frequency_mask(sample_img, notch_m)
_, spec_after = compute_fft_spectrum(notch_out)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(notch_m, cmap="gray")
axes[0].set_title("Vertical-Axis Busbar Notch Mask")
axes[1].imshow(spec_after, cmap="magma")
axes[1].set_title("Filtered Spectrum After Busbar Notch")
for ax in axes:
    ax.axis("off")
plt.show()
            """
        ),
        _md("## Section 7 — Spatial Enhancement & Illumination Flattening"),
        _code(
            """
from src.enhancement import (
    apply_clahe,
    apply_contrast_stretching,
    flatten_illumination,
    histogram_equalization_numpy,
)

he_img = histogram_equalization_numpy(sample_img)
flat_clahe = apply_clahe(flatten_illumination(sample_img, sigma=35.0), clip_limit=2.0)
stretch_img = apply_contrast_stretching(sample_img, 2.0, 98.0)
print("Normalized Std -> Raw:", round(float(sample_img.std()), 2), "| Global HE:", round(float(he_img.std()), 2), "| Flatten+CLAHE:", round(float(flat_clahe.std()), 2))
            """
        ),
        _md("## Section 8 — Pure NumPy Parity & Hand-Worked Mathematical Verification"),
        _code(
            """
from experiments.verify_hand_math import main as verify_math_main
verify_math_main()
            """
        ),
        _md("## Section 9 — Active Cell ROI, Local Sauvola, Morphology & Defect Triage Walkthrough"),
        _code(
            """
from src.config import load_config
from src.metrics import compute_dice, compute_iou
from src.pipeline import run_single_image

cfg_c = load_config(PROJECT_ROOT / "configs" / "pipeline_c.yaml")
demo_res = run_single_image(sample_img, cfg_c)
print("Sample Defect Area (%):", round(demo_res["stats"]["area_pct"], 4), "| Regions:", demo_res["stats"]["defect_count"], "| Triage:", demo_res["triage_label"])
print("Sample IoU vs GT:", round(compute_iou(sample_gt, demo_res["mask"]), 4), "| Dice:", round(compute_dice(sample_gt, demo_res["mask"]), 4))
            """
        ),
        _md("## Section 10 — Frozen Held-Out Test Evaluation (`503` Images, `< 10 min` CPU Budget)"),
        _code(
            """
import time
from src.evaluate import evaluate_manifest

TEST_MANIFEST = PROJECT_ROOT / "data" / "splits" / "test_manifest.csv"
OUT_COLAB = PROJECT_ROOT / "experiments" / "results" / "colab_repro"
OUT_COLAB.mkdir(parents=True, exist_ok=True)

# Stream all 503 held-out Test images end-to-end for Baseline 0, Baseline 1, and Final Pipeline C
t_eval0 = time.perf_counter()
live_rows = []
for cfg_file in ["baseline_0.yaml", "baseline_1.yaml", "pipeline_c.yaml"]:
    cfg = load_config(PROJECT_ROOT / "configs" / cfg_file)
    summ = evaluate_manifest(
        TEST_MANIFEST,
        cfg,
        OUT_COLAB,
        append_to_log=False,
        save_figures=False,
    )
    live_rows.append(summ)

t_total_test = time.perf_counter() - t_eval0
live_df = pd.DataFrame(live_rows)
print("Live Held-Out Test Reproduction (N = 503 images):")
print(
    live_df[
        ["pipeline", "num_images", "mean_iou", "std_iou", "mean_dice", "mean_precision", "mean_recall", "total_runtime_s"]
    ].to_string(index=False)
)
print(f"Total End-to-End CPU Time (Baseline 0 + Baseline 1 + Pipeline C x 503 Images): {t_total_test:.2f}s (< 600s required)")
assert t_total_test < 600.0, f"Exceeded 10-minute Colab CPU budget: {t_total_test:.2f}s"

frozen_csv = PROJECT_ROOT / "experiments" / "results" / "frozen_test_summary.csv"
if frozen_csv.exists():
    print("\\nComplete 5-Pipeline Frozen Held-Out Test Benchmark:")
    print(
        pd.read_csv(frozen_csv)[
            ["pipeline", "mean_iou", "mean_dice", "mean_precision", "mean_recall", "total_runtime_s"]
        ].to_string(index=False)
    )
            """
        ),
        _md("## Section 11 — Robustness Summary (`3 Noise Levels x 3 Seeds`) & Failure Analysis Summary"),
        _code(
            """
rob_csv = PROJECT_ROOT / "experiments" / "results" / "m4_robustness_study.csv"
fail_csv = PROJECT_ROOT / "experiments" / "results" / "failure_analysis" / "failure_analysis_top20.csv"
if rob_csv.exists():
    print("Noise Robustness (Pipeline C):")
    rob_df = pd.read_csv(rob_csv)
    print(rob_df[rob_df["pipeline"] == "pipeline_c"][["noise_type", "level", "mean_iou", "std_iou_across_seeds"]].to_string(index=False))
if fail_csv.exists():
    print("\\nWorst-20 Held-Out Test Failure Categories:")
    print(pd.read_csv(fail_csv)["failure_category"].value_counts().to_string())
            """
        ),
        _md("## Section 12 — Bonus Highlights: $O(HW)$ Morphology Speedup & Lossless Mask Compression"),
        _code(
            """
from src.compression import decode_huffman_rle, encode_huffman_rle, measure_mask_compression
spd_csv = PROJECT_ROOT / "experiments" / "results" / "bonus_morphology_speedup.csv"
if spd_csv.exists():
    print("O(HW) Integral Rect Erosion Speedup:", pd.read_csv(spd_csv).to_dict(orient="records")[0])

huff = encode_huffman_rle(sample_gt)
assert np.array_equal(sample_gt, decode_huffman_rle(huff))
print("Exact lossless Huffman round-trip compression stats on Dev sample:", measure_mask_compression(sample_gt))
            """
        ),
        _md("## Section 13 — Interactive / CLI Unseen-Image Inspection Demo"),
        _code(
            """
# Reproducible CLI inference demo without ground-truth dependency
demo_out = PROJECT_ROOT / "experiments" / "results" / "colab_cli_demo"
sample_path = PROJECT_ROOT / row["image_path"]
cli_proc = subprocess.run(
    [
        sys.executable, "-m", "src.run_pipeline",
        "--config", "configs/pipeline_c.yaml",
        "--input", str(sample_path),
        "--output_dir", str(demo_out),
    ],
    capture_output=True, text=True, check=True,
)
print(cli_proc.stdout[:700])
            """
        ),
        _md(
            "## Section 14 — Academic Scope Disclaimer\n\n"
            "> **Academic Classical DIP Prototype (CSE281):** Outputs reflect experimental visual defect "
            "segmentation on Electroluminescence (EL) photovoltaic images only. SolarEye does **not** measure "
            "electrical I–V power degradation or certify PV safety, and standard smartphone RGB photos cannot "
            "capture EL-only subsurface micro-cracks."
        ),
    ]
    out_p = ROOT / "notebooks" / "00_SolarEye_Final_Colab.ipynb"
    nbf.write(nb, out_p)
    return out_p


if __name__ == "__main__":
    p1 = build_results_notebook()
    p2 = build_final_colab_notebook()
    print("Generated:", p1)
    print("Generated:", p2)
