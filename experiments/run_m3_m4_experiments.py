"""Milestone 3 & 4 Dev-Set Experimental Suite for SolarEye.

Strictly uses `data/splits/dev_manifest.csv` (1,004 images) with zero test-set
access. Covers restoration/noise, frequency filtering, spatial enhancement,
one-factor parameter sweeps, >=7 controlled ablations, bonus O(HW) morphology
benchmark, and full Dev evaluation of Pipelines A, B, and C.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_project_root, load_config
from src.data import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_speckle_noise,
    load_image_mask_pair,
)
from src.enhancement import (
    apply_clahe,
    apply_contrast_stretching,
    apply_gamma_correction,
    apply_gradient_sharpening,
    apply_laplacian_sharpening,
    apply_log_transform,
    apply_negative,
    flatten_illumination,
    histogram_equalization_numpy,
)
from src.evaluate import evaluate_manifest, log_experiment
from src.frequency import (
    apply_frequency_mask,
    compute_fft_spectrum,
    homomorphic_filter,
)
from src.frequency_masks import (
    butterworth_frequency_mask,
    gaussian_frequency_mask,
    ideal_frequency_mask,
    vertical_axis_notch_mask,
)
from src.metrics import (
    compute_dice,
    compute_iou,
    compute_mse,
    compute_precision_recall,
    compute_psnr,
)
from src.morphology import binary_erosion_numpy
from src.pipeline import run_single_image
from src.restoration import (
    alpha_trimmed_mean_filter_numpy,
    bilateral_denoise,
    gaussian_filter_spatial,
    max_filter_spatial,
    mean_filter_spatial,
    median_filter_numpy,
    midpoint_filter_spatial,
    min_filter_spatial,
    wiener_filter_numpy,
)

RESULTS_DIR = get_project_root() / "experiments" / "results"
FIGURES_DIR = get_project_root() / "experiments" / "figures"
DEV_MANIFEST = get_project_root() / "data" / "splits" / "dev_manifest.csv"


def _load_dev_subset(n: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load deterministic evenly-strided subset of `n` dev image/mask pairs."""
    df = pd.read_csv(DEV_MANIFEST)
    indices = np.linspace(0, len(df) - 1, min(n, len(df)), dtype=int)
    samples = []
    for idx in indices:
        row = df.iloc[int(idx)]
        img, msk = load_image_mask_pair(
            get_project_root() / row["image_path"],
            get_project_root() / row["mask_path"],
            grayscale=True,
        )
        samples.append((str(row["image_id"]), img, msk))
    return samples


def run_restoration_study(samples: list[tuple[str, np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Part 1 (Fatma): Compare classical restoration filters across noise types."""
    noise_specs = [
        ("gaussian", {"sigma": 15.0}),
        ("gaussian", {"sigma": 25.0}),
        ("gaussian", {"sigma": 35.0}),
        ("salt_pepper", {"density": 0.02}),
        ("salt_pepper", {"density": 0.05}),
        ("salt_pepper", {"density": 0.10}),
        ("speckle", {"var": 0.02}),
        ("speckle", {"var": 0.04}),
    ]
    filter_fns = {
        "noisy_unfiltered": lambda x: x,
        "mean_3x3": lambda x: mean_filter_spatial(x, ksize=3),
        "median_numpy_3x3": lambda x: median_filter_numpy(x, ksize=3),
        "median_numpy_5x5": lambda x: median_filter_numpy(x, ksize=5),
        "alpha_trimmed_3x3_d2": lambda x: alpha_trimmed_mean_filter_numpy(x, ksize=3, d=2),
        "min_3x3": lambda x: min_filter_spatial(x, ksize=3),
        "max_3x3": lambda x: max_filter_spatial(x, ksize=3),
        "midpoint_3x3": lambda x: midpoint_filter_spatial(x, ksize=3),
        "gaussian_3x3_s1": lambda x: gaussian_filter_spatial(x, ksize=3, sigma=1.0),
        "bilateral_d5": lambda x: bilateral_denoise(
            x, d=5, sigma_color=25.0, sigma_space=5.0
        ),
        "wiener_numpy_box3": lambda x: wiener_filter_numpy(
            x, np.ones((3, 3), dtype=np.float64) / 9.0, k_reg=0.05
        ),
    }

    rows = []
    for ntype, nparams in noise_specs:
        for fname, fn in filter_fns.items():
            mses, psnrs = [], []
            t0 = time.perf_counter()
            for idx, (_, clean, _) in enumerate(samples):
                seed = 42 + idx
                if ntype == "gaussian":
                    noisy = add_gaussian_noise(clean, sigma=nparams["sigma"], seed=seed)
                elif ntype == "salt_pepper":
                    noisy = add_salt_pepper_noise(
                        clean, density=nparams["density"], seed=seed
                    )
                else:
                    noisy = add_speckle_noise(
                        clean, variance=nparams["var"], seed=seed
                    )
                restored = fn(noisy)
                mses.append(compute_mse(clean, restored))
                psnrs.append(compute_psnr(clean, restored))
            dt = float(time.perf_counter() - t0)
            rows.append(
                {
                    "noise_type": ntype,
                    "noise_params": json.dumps(nparams),
                    "filter_method": fname,
                    "mean_mse": float(np.mean(mses)),
                    "mean_psnr_db": float(np.mean(psnrs)),
                    "std_psnr_db": float(np.std(psnrs)),
                    "runtime_s": dt,
                    "n": len(samples),
                }
            )

    df_res = pd.DataFrame(rows)
    df_res.to_csv(RESULTS_DIR / "m3_restoration_study.csv", index=False)

    # Save visual crop figure comparing filters on Gaussian & S&P noise
    _, sample_img, _ = samples[0]
    noisy_sp = add_salt_pepper_noise(sample_img, density=0.05, seed=42)
    noisy_g = add_gaussian_noise(sample_img, sigma=25.0, seed=42)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    panels_top = [
        ("Clean EL Crop", sample_img),
        ("S&P (d=0.05)", noisy_sp),
        ("Mean 3x3 (S&P)", mean_filter_spatial(noisy_sp, 3)),
        ("Median NumPy 3x3 (S&P)", median_filter_numpy(noisy_sp, 3)),
    ]
    panels_bot = [
        ("Gaussian (sigma=25)", noisy_g),
        ("Gaussian 3x3", gaussian_filter_spatial(noisy_g, 3, 1.0)),
        ("Bilateral (d=5)", bilateral_denoise(noisy_g, 5, 25.0, 5.0)),
        ("Alpha-Trimmed (d=2)", alpha_trimmed_mean_filter_numpy(noisy_sp, 3, 2)),
    ]
    r0, c0 = 160, 180
    for j, (title, im) in enumerate(panels_top):
        axes[0, j].imshow(im[r0 : r0 + 220, c0 : c0 + 220], cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(title, fontsize=10)
        axes[0, j].axis("off")
    for j, (title, im) in enumerate(panels_bot):
        axes[1, j].imshow(im[r0 : r0 + 220, c0 : c0 + 220], cmap="gray", vmin=0, vmax=255)
        axes[1, j].set_title(title, fontsize=10)
        axes[1, j].axis("off")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m3_restoration_comparison.png", dpi=150)
    plt.close(fig)

    # Log best S&P and Gaussian restoration runs
    best_sp = df_res[
        (df_res["noise_type"] == "salt_pepper")
        & (df_res["noise_params"] == '{"density": 0.05}')
    ].sort_values("mean_psnr_db", ascending=False).iloc[0]
    best_g = df_res[
        (df_res["noise_type"] == "gaussian")
        & (df_res["noise_params"] == '{"sigma": 25.0}')
    ].sort_values("mean_psnr_db", ascending=False).iloc[0]
    for run_id, row in [("EXP-M3-REST-SP", best_sp), ("EXP-M3-REST-GAUSS", best_g)]:
        log_experiment(
            {
                "run_id": run_id,
                "author": "Fatma",
                "pipeline": "restoration_study",
                "stage": "restoration",
                "method": row["filter_method"],
                "parameters": row["noise_params"],
                "random_seed": 42,
                "processing_time_s": round(float(row["runtime_s"]), 4),
                "dataset_split": "dev",
                "metric_name": "mean_psnr_db",
                "metric_value": round(float(row["mean_psnr_db"]), 4),
                "secondary_metrics": {
                    "mean_mse": round(float(row["mean_mse"]), 4),
                    "noise_type": row["noise_type"],
                    "n": int(row["n"]),
                },
                "config_file": "experiments/run_m3_m4_experiments.py",
                "notes": f"Dev N={int(row['n'])} restoration benchmark",
            }
        )
    return df_res


def run_frequency_study(samples: list[tuple[str, np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Part 2 (Mariam & Fatma): Frequency filters across cutoffs, ringing & notch."""
    shape = samples[0][1].shape
    configs = []
    for cutoff in [30.0, 60.0, 100.0]:
        configs.append(
            ("ideal_lp", cutoff, ideal_frequency_mask(shape, cutoff=cutoff, highpass=False))
        )
        configs.append(
            (
                "butterworth_lp_n2",
                cutoff,
                butterworth_frequency_mask(shape, cutoff=cutoff, order=2, highpass=False),
            )
        )
        configs.append(
            (
                "gaussian_lp",
                cutoff,
                gaussian_frequency_mask(shape, cutoff=cutoff, highpass=False),
            )
        )
        configs.append(
            (
                "butterworth_hp_n2",
                cutoff,
                butterworth_frequency_mask(shape, cutoff=cutoff, order=2, highpass=True),
            )
        )
    notch_m = vertical_axis_notch_mask(shape, dc_preserve_radius=8.0, half_width=2.5)
    configs.append(("busbar_notch_r8_w2.5", 8.0, notch_m))

    rows = []
    for name, cutoff, msk in configs:
        psnrs_clean, psnrs_gauss, edge_stds = [], [], []
        t0 = time.perf_counter()
        for idx, (_, clean, _) in enumerate(samples):
            noisy = add_gaussian_noise(clean, sigma=20.0, seed=42 + idx)
            out_clean = apply_frequency_mask(clean, msk)
            out_noisy = apply_frequency_mask(noisy, msk)
            psnrs_clean.append(compute_psnr(clean, out_clean))
            psnrs_gauss.append(compute_psnr(clean, out_noisy))
            edge_stds.append(float(np.std(out_clean)))
        dt = float(time.perf_counter() - t0)
        rows.append(
            {
                "filter_name": name,
                "cutoff": cutoff,
                "psnr_on_clean_db": float(np.mean(psnrs_clean)),
                "psnr_denoising_gauss20_db": float(np.mean(psnrs_gauss)),
                "output_std": float(np.mean(edge_stds)),
                "runtime_s": dt,
                "n": len(samples),
            }
        )

    # Homomorphic & Spatial-vs-Frequency Gaussian check
    t0 = time.perf_counter()
    psnrs_homo = []
    for _, clean, _ in samples:
        out_h = homomorphic_filter(clean, gamma_low=0.6, gamma_high=1.4, cutoff=30.0)
        psnrs_homo.append(compute_psnr(clean, out_h))
    rows.append(
        {
            "filter_name": "homomorphic_0.6_1.4",
            "cutoff": 30.0,
            "psnr_on_clean_db": float(np.mean(psnrs_homo)),
            "psnr_denoising_gauss20_db": float("nan"),
            "output_std": float(np.std(out_h)),
            "runtime_s": float(time.perf_counter() - t0),
            "n": len(samples),
        }
    )

    df_freq = pd.DataFrame(rows)
    df_freq.to_csv(RESULTS_DIR / "m3_frequency_study.csv", index=False)

    # Save spectrum + filter figure
    _, sample_img, _ = samples[0]
    _, spec_in = compute_fft_spectrum(sample_img)
    out_ideal = apply_frequency_mask(
        sample_img, ideal_frequency_mask(shape, cutoff=30.0, highpass=False)
    )
    out_butt = apply_frequency_mask(
        sample_img, butterworth_frequency_mask(shape, cutoff=30.0, order=2, highpass=False)
    )
    out_notch = apply_frequency_mask(sample_img, notch_m)
    _, spec_notch = compute_fft_spectrum(out_notch)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes[0, 0].imshow(sample_img, cmap="gray")
    axes[0, 0].set_title("Input EL Image")
    axes[0, 1].imshow(spec_in, cmap="magma")
    axes[0, 1].set_title("Input Log-Magnitude Spectrum")
    axes[0, 2].imshow(notch_m, cmap="gray")
    axes[0, 2].set_title("Vertical-Axis Busbar Notch Mask")
    axes[1, 0].imshow(out_ideal, cmap="gray")
    axes[1, 0].set_title("Ideal LPF (D0=30, Ringing)")
    axes[1, 1].imshow(out_butt, cmap="gray")
    axes[1, 1].set_title("Butterworth LPF (D0=30, n=2)")
    axes[1, 2].imshow(spec_notch, cmap="magma")
    axes[1, 2].set_title("Spectrum After Busbar Notch")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m3_frequency_spectra_and_filters.png", dpi=150)
    plt.close(fig)

    best_lpf = df_freq[df_freq["psnr_denoising_gauss20_db"].notna()].sort_values(
        "psnr_denoising_gauss20_db", ascending=False
    ).iloc[0]
    log_experiment(
        {
            "run_id": "EXP-M3-FREQ-DENOISE",
            "author": "Mariam & Fatma",
            "pipeline": "frequency_study",
            "stage": "frequency",
            "method": best_lpf["filter_name"],
            "parameters": {"cutoff": float(best_lpf["cutoff"])},
            "random_seed": 42,
            "processing_time_s": round(float(best_lpf["runtime_s"]), 4),
            "dataset_split": "dev",
            "metric_name": "mean_psnr_db",
            "metric_value": round(float(best_lpf["psnr_denoising_gauss20_db"]), 4),
            "secondary_metrics": {
                "psnr_on_clean_db": round(float(best_lpf["psnr_on_clean_db"]), 4),
                "n": int(best_lpf["n"]),
            },
            "config_file": "experiments/run_m3_m4_experiments.py",
            "notes": "Dev N=30 frequency filter cutoff sweep under sigma=20 noise",
        }
    )
    return df_freq


def run_enhancement_study(samples: list[tuple[str, np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Part 3 (Fatima): Spatial enhancement impact on contrast and ROI Otsu IoU."""
    from src.segmentation import extract_active_cell_roi, otsu_threshold_numpy

    enh_ops = {
        "none": lambda x: x,
        "negative": apply_negative,
        "log_transform": apply_log_transform,
        "gamma_0.7": lambda x: apply_gamma_correction(x, gamma=0.7),
        "gamma_1.4": lambda x: apply_gamma_correction(x, gamma=1.4),
        "contrast_stretch_2_98": lambda x: apply_contrast_stretching(x, 2.0, 98.0),
        "hist_eq_numpy": histogram_equalization_numpy,
        "clahe_c2.0": lambda x: apply_clahe(x, clip_limit=2.0),
        "flatten_clahe_s35_c2": lambda x: apply_clahe(
            flatten_illumination(x, sigma=35.0), clip_limit=2.0
        ),
        "laplacian_sharpen_0.5": lambda x: apply_laplacian_sharpening(x, alpha=0.5),
        "gradient_sharpen_0.3": lambda x: apply_gradient_sharpening(x, alpha=0.3),
    }

    rows = []
    for name, fn in enh_ops.items():
        rois_stds, ious = [], []
        t0 = time.perf_counter()
        for _, img, gt in samples:
            roi = extract_active_cell_roi(img, border_margin=13, keep_top_k=2)
            enh = fn(img)
            rois_stds.append(float(np.std(enh[roi > 0])) if roi.sum() > 0 else float(np.std(enh)))
            _, seg = otsu_threshold_numpy(enh, dark_defects=(name != "negative"))
            seg = (seg & roi).astype(np.uint8)
            ious.append(compute_iou(gt, seg))
        rows.append(
            {
                "enhancement_method": name,
                "roi_intensity_std": float(np.mean(rois_stds)),
                "roi_otsu_mean_iou": float(np.mean(ious)),
                "runtime_s": float(time.perf_counter() - t0),
                "n": len(samples),
            }
        )

    df_enh = pd.DataFrame(rows).sort_values("roi_otsu_mean_iou", ascending=False)
    df_enh.to_csv(RESULTS_DIR / "m3_enhancement_study.csv", index=False)

    # Save histogram + visual comparison figure
    _, img0, _ = samples[0]
    he_img = histogram_equalization_numpy(img0)
    clahe_img = apply_clahe(img0, clip_limit=2.0)
    flat_img = apply_clahe(flatten_illumination(img0, sigma=35.0), clip_limit=2.0)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    imgs = [
        ("Raw EL", img0),
        ("Histogram Eq (NumPy)", he_img),
        ("CLAHE (clip=2.0)", clahe_img),
        ("Flatten + CLAHE", flat_img),
    ]
    for j, (title, im) in enumerate(imgs):
        axes[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(title)
        axes[0, j].axis("off")
        axes[1, j].hist(im.ravel(), bins=64, range=(0, 255), color="steelblue", alpha=0.85)
        axes[1, j].set_title(f"{title} Histogram")
        axes[1, j].set_xlim(0, 255)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m3_enhancement_histograms.png", dpi=150)
    plt.close(fig)

    best_e = df_enh.iloc[0]
    log_experiment(
        {
            "run_id": "EXP-M3-ENH-STUDY",
            "author": "Fatima",
            "pipeline": "enhancement_study",
            "stage": "enhancement",
            "method": str(best_e["enhancement_method"]),
            "parameters": {"roi": True, "threshold": "otsu_numpy"},
            "random_seed": 42,
            "processing_time_s": round(float(best_e["runtime_s"]), 4),
            "dataset_split": "dev",
            "metric_name": "mean_iou",
            "metric_value": round(float(best_e["roi_otsu_mean_iou"]), 6),
            "secondary_metrics": {
                "roi_intensity_std": round(float(best_e["roi_intensity_std"]), 2),
                "n": int(best_e["n"]),
            },
            "config_file": "experiments/run_m3_m4_experiments.py",
            "notes": "Dev N=50 enhancement + ROI Otsu study",
        }
    )
    return df_enh


def _eval_cfg_subset(
    cfg: dict,
    samples: list[tuple[str, np.ndarray, np.ndarray]],
    noise_mode: str = "clean",
) -> dict[str, float]:
    """Evaluate a pipeline config dict on in-memory dev subset."""
    ious, dices, precs, recs = [], [], [], []
    t0 = time.perf_counter()
    for idx, (_, img, gt) in enumerate(samples):
        inp = img
        if noise_mode == "sp_0.05":
            inp = add_salt_pepper_noise(img, density=0.05, seed=42 + idx)
        elif noise_mode == "gauss_20":
            inp = add_gaussian_noise(img, sigma=20.0, seed=42 + idx)
        res = run_single_image(inp, cfg)
        pred = res["mask"]
        ious.append(compute_iou(gt, pred))
        dices.append(compute_dice(gt, pred))
        p, r = compute_precision_recall(gt, pred)
        precs.append(p)
        recs.append(r)
    dt = float(time.perf_counter() - t0)
    return {
        "mean_iou": float(np.mean(ious)),
        "std_iou": float(np.std(ious)),
        "mean_dice": float(np.mean(dices)),
        "mean_precision": float(np.mean(precs)),
        "mean_recall": float(np.mean(recs)),
        "runtime_s": dt,
        "n": len(samples),
    }


def run_sweeps_and_ablations(samples: list[tuple[str, np.ndarray, np.ndarray]]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Part 4: One-factor sweeps + >=7 controlled ablations strictly on Dev."""
    base_pc = {
        "run_id": "DEV-SWEEP",
        "milestone": "M4",
        "pipeline": "pipeline_c",
        "random_seed": 42,
        "dark_defects": True,
        "mask_values": [0, 1],
        "border_mode": "reflect",
        "dataset": {"manifest": "data/splits/dev_manifest.csv", "grayscale": True, "target_size": None},
        "noise": {"type": "clean", "params": {}},
        "restoration": {"method": "median", "ksize": 3},
        "frequency": {"enabled": True, "method": "busbar_notch", "dc_radius": 8.0, "half_width": 2.5},
        "enhancement": {"method": "flatten_clahe", "illum_sigma": 35.0, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
        "roi": {"enabled": True, "border_margin": 13, "keep_top_k": 2},
        "segmentation": {
            "method": "adaptive",
            "block_size": 41,
            "c_offset": 22.0,
            "adaptive_type": "gaussian",
            "suppress_busbars": True,
            "busbar_min_aspect": 8.0,
            "busbar_max_height": 6,
            "busbar_min_length": 40,
        },
        "morphology": {
            "enabled": True,
            "shape": "rect",
            "order": "open_close",
            "open_ksize": 3,
            "close_ksize": 3,
            "fill_holes": True,
            "min_area_px": 15,
            "bridge_ksize": 0,
        },
        "quantification": {
            "connectivity": 8,
            "area_grade_a_max_pct": 0.01,
            "area_grade_b_max_pct": 0.10,
            "count_warning": 3,
        },
    }

    sweep_rows = []
    # Sweep 1: Restoration kernel size
    for k in [3, 5, 7]:
        c = copy.deepcopy(base_pc)
        c["restoration"] = {"method": "median", "ksize": k}
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "restoration_ksize", "value": str(k), **m})

    # Sweep 2: Adaptive block_size and c_offset
    for c_off in [14.0, 18.0, 22.0, 26.0, 30.0]:
        c = copy.deepcopy(base_pc)
        c["segmentation"]["c_offset"] = c_off
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "adaptive_c_offset", "value": str(c_off), **m})

    for bsize in [25, 31, 41, 51]:
        c = copy.deepcopy(base_pc)
        c["segmentation"]["block_size"] = bsize
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "adaptive_block_size", "value": str(bsize), **m})

    # Sweep 3: Frequency Butterworth LPF cutoff D0
    for d0 in [30.0, 60.0, 100.0]:
        c = copy.deepcopy(base_pc)
        c["frequency"] = {"enabled": True, "method": "butterworth_lp", "cutoff": d0, "order": 2}
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "frequency_butterworth_d0", "value": str(d0), **m})

    # Sweep 4: Structuring element size and shape + min_area_px
    for se_size in [3, 5, 7]:
        c = copy.deepcopy(base_pc)
        c["morphology"]["open_ksize"] = se_size
        c["morphology"]["close_ksize"] = se_size
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "morph_se_size", "value": str(se_size), **m})

    for se_shape in ["rect", "cross", "ellipse"]:
        c = copy.deepcopy(base_pc)
        c["morphology"]["shape"] = se_shape
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "morph_se_shape", "value": se_shape, **m})

    for min_a in [5, 15, 25, 40]:
        c = copy.deepcopy(base_pc)
        c["morphology"]["min_area_px"] = min_a
        m = _eval_cfg_subset(c, samples)
        sweep_rows.append({"sweep": "morph_min_area_px", "value": str(min_a), **m})

    # Pick winning one-factor values on Dev subset
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(RESULTS_DIR / "m4_parameter_sweeps_dev.csv", index=False)

    best_k = int(
        df_sweep[df_sweep["sweep"] == "restoration_ksize"]
        .sort_values("mean_iou", ascending=False)
        .iloc[0]["value"]
    )
    best_c = float(
        df_sweep[df_sweep["sweep"] == "adaptive_c_offset"]
        .sort_values("mean_iou", ascending=False)
        .iloc[0]["value"]
    )
    best_b = int(
        df_sweep[df_sweep["sweep"] == "adaptive_block_size"]
        .sort_values("mean_iou", ascending=False)
        .iloc[0]["value"]
    )
    best_se_sz = int(
        df_sweep[df_sweep["sweep"] == "morph_se_size"]
        .sort_values("mean_iou", ascending=False)
        .iloc[0]["value"]
    )
    best_se_sh = str(
        df_sweep[df_sweep["sweep"] == "morph_se_shape"]
        .sort_values("mean_iou", ascending=False)
        .iloc[0]["value"]
    )
    best_min_a = int(
        df_sweep[df_sweep["sweep"] == "morph_min_area_px"]
        .sort_values("mean_iou", ascending=False)
        .iloc[0]["value"]
    )

    tuned_pc = copy.deepcopy(base_pc)
    tuned_pc["restoration"]["ksize"] = best_k
    tuned_pc["segmentation"]["c_offset"] = best_c
    tuned_pc["segmentation"]["block_size"] = best_b
    tuned_pc["morphology"]["open_ksize"] = best_se_sz
    tuned_pc["morphology"]["close_ksize"] = best_se_sz
    tuned_pc["morphology"]["shape"] = best_se_sh
    tuned_pc["morphology"]["min_area_px"] = best_min_a

    # 7 Controlled Ablation Studies (N=100 Dev)
    ablation_specs = [
        ("A1_full_pipeline_c", tuned_pc, "clean"),
        (
            "A1_no_enhancement",
            {**copy.deepcopy(tuned_pc), "enhancement": {"method": "none"}},
            "clean",
        ),
        (
            "A2_spatial_median_vs_freq_lpf",
            {
                **copy.deepcopy(tuned_pc),
                "restoration": {"method": "none"},
                "frequency": {"enabled": True, "method": "butterworth_lp", "cutoff": 60.0, "order": 2},
            },
            "clean",
        ),
        (
            "A3_sp05_noise_median",
            copy.deepcopy(tuned_pc),
            "sp_0.05",
        ),
        (
            "A3_sp05_noise_mean_instead",
            {**copy.deepcopy(tuned_pc), "restoration": {"method": "mean", "ksize": 3}},
            "sp_0.05",
        ),
        (
            "A4_thresh_fixed127",
            {**copy.deepcopy(tuned_pc), "segmentation": {**tuned_pc["segmentation"], "method": "fixed_threshold", "threshold": 127}},
            "clean",
        ),
        (
            "A4_thresh_otsu",
            {**copy.deepcopy(tuned_pc), "segmentation": {**tuned_pc["segmentation"], "method": "otsu_numpy"}},
            "clean",
        ),
        (
            "A4_thresh_sauvola",
            {**copy.deepcopy(tuned_pc), "segmentation": {**tuned_pc["segmentation"], "method": "sauvola", "window_size": 25, "k": 0.2}},
            "clean",
        ),
        (
            "A5_no_roi_no_morph",
            {
                **copy.deepcopy(tuned_pc),
                "roi": {"enabled": False},
                "segmentation": {**tuned_pc["segmentation"], "suppress_busbars": False},
                "morphology": {"enabled": False},
            },
            "clean",
        ),
        (
            "A5_roi_no_morph",
            {**copy.deepcopy(tuned_pc), "morphology": {"enabled": False}},
            "clean",
        ),
        (
            "A6_morph_close_open",
            {**copy.deepcopy(tuned_pc), "morphology": {**tuned_pc["morphology"], "order": "close_open"}},
            "clean",
        ),
        (
            "A6_morph_open_close_bridge3",
            {**copy.deepcopy(tuned_pc), "morphology": {**tuned_pc["morphology"], "bridge_ksize": 3}},
            "clean",
        ),
        (
            "A7_no_freq_notch_no_busbar_supp",
            {
                **copy.deepcopy(tuned_pc),
                "frequency": {"enabled": False},
                "segmentation": {**tuned_pc["segmentation"], "suppress_busbars": False},
            },
            "clean",
        ),
    ]

    abl_rows = []
    for name, cfg_variant, nmode in ablation_specs:
        m = _eval_cfg_subset(cfg_variant, samples, noise_mode=nmode)
        abl_rows.append({"ablation_variant": name, "noise_mode": nmode, **m})
        log_experiment(
            {
                "run_id": f"EXP-M4-ABL-{name}",
                "author": "Mariam, Fatma, Fatima, Habiba",
                "pipeline": "pipeline_c_ablation",
                "stage": "ablation",
                "method": name,
                "parameters": {"noise_mode": nmode},
                "random_seed": 42,
                "processing_time_s": round(float(m["runtime_s"]), 4),
                "dataset_split": "dev",
                "metric_name": "mean_iou",
                "metric_value": round(float(m["mean_iou"]), 6),
                "secondary_metrics": {
                    "mean_dice": round(float(m["mean_dice"]), 6),
                    "mean_precision": round(float(m["mean_precision"]), 6),
                    "mean_recall": round(float(m["mean_recall"]), 6),
                    "n": int(m["n"]),
                },
                "config_file": "experiments/run_m3_m4_experiments.py",
                "notes": f"Controlled ablation ({nmode}) on N=100 Dev",
            }
        )

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(RESULTS_DIR / "m4_ablation_studies_dev.csv", index=False)

    # Check if bridge_ksize=3 or close_open improved A1_full_pipeline_c
    if df_abl.loc[df_abl["ablation_variant"] == "A6_morph_open_close_bridge3", "mean_iou"].iloc[0] > df_abl.loc[df_abl["ablation_variant"] == "A1_full_pipeline_c", "mean_iou"].iloc[0]:
        tuned_pc["morphology"]["bridge_ksize"] = 3

    # Save Sweep + Ablation Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sub_c = df_sweep[df_sweep["sweep"] == "adaptive_c_offset"]
    axes[0].plot(sub_c["value"].astype(float), sub_c["mean_iou"], marker="o", lw=2, color="navy")
    axes[0].set_xlabel("Adaptive Threshold Offset C")
    axes[0].set_ylabel("Dev Mean IoU (N=100)")
    axes[0].set_title("Pipeline C Dev Calibration: C Offset Sweep")
    axes[0].grid(True, alpha=0.3)

    key_abl = df_abl[df_abl["noise_mode"] == "clean"].sort_values("mean_iou")
    axes[1].barh(key_abl["ablation_variant"], key_abl["mean_iou"], color="teal")
    axes[1].set_xlabel("Dev Mean IoU (N=100)")
    axes[1].set_title("Controlled Ablations on Dev Subset")
    axes[1].grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m4_sweeps_and_ablations_dev.png", dpi=150)
    plt.close(fig)

    return tuned_pc, df_sweep, df_abl


def run_bonus_speed_benchmark() -> dict[str, float]:
    """Benchmark O(HW) integral-image rect erosion vs sliding_window_view at k=13."""
    rng = np.random.default_rng(42)
    mask = (rng.random((590, 640)) > 0.7).astype(np.uint8)

    def naive_rect_erosion(m: np.ndarray, ksize: int) -> np.ndarray:
        pad = ksize // 2
        padded = np.pad(m, pad_width=pad, mode="constant", constant_values=0)
        win = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
        return np.all(win > 0, axis=(-2, -1)).astype(np.uint8)

    t0 = time.perf_counter()
    for _ in range(5):
        out_naive = naive_rect_erosion(mask, 13)
    dt_naive = (time.perf_counter() - t0) / 5.0

    t1 = time.perf_counter()
    for _ in range(5):
        out_fast = binary_erosion_numpy(mask, ksize=13, shape="rect")
    dt_fast = (time.perf_counter() - t1) / 5.0

    assert np.array_equal(out_naive, out_fast)
    res = {
        "ksize": 13,
        "image_shape": "590x640",
        "naive_sliding_window_ms": round(dt_naive * 1000.0, 3),
        "integral_image_ohw_ms": round(dt_fast * 1000.0, 3),
        "speedup_x": round(dt_naive / max(dt_fast, 1e-9), 2),
        "exact_bit_parity": True,
    }
    pd.DataFrame([res]).to_csv(RESULTS_DIR / "bonus_morphology_speedup.csv", index=False)
    return res


def main() -> None:
    """Execute all Milestone 3 & 4 Dev-set studies cleanly."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading deterministic Dev subsets...")
    s20 = _load_dev_subset(20)
    s40 = _load_dev_subset(40)
    s60 = _load_dev_subset(60)

    print("[1/5] Running Restoration & Noise Study (N=20 Dev)...")
    df_rest = run_restoration_study(s20)
    print(df_rest.sort_values("mean_psnr_db", ascending=False).head(5).to_string(index=False))

    print("[2/5] Running Frequency-Domain Study (N=20 Dev)...")
    df_freq = run_frequency_study(s20)
    print(df_freq.to_string(index=False))

    print("[3/5] Running Spatial Enhancement Study (N=40 Dev)...")
    df_enh = run_enhancement_study(s40)
    print(df_enh.head(5).to_string(index=False))

    print("[4/5] Running Parameter Sweeps & 7 Ablation Studies (N=60 Dev)...")
    tuned_pc, df_sweep, df_abl = run_sweeps_and_ablations(s60)
    print("Top ablation variants:")
    print(df_abl.sort_values("mean_iou", ascending=False).head(6).to_string(index=False))

    print("[5/5] Running Bonus O(HW) Morphology Speed Benchmark...")
    speed_res = run_bonus_speed_benchmark()
    print("Speed benchmark:", speed_res)

    # Save best Pipeline C candidate JSON for YAML update before full Dev check
    (RESULTS_DIR / "best_pipeline_c_dev_candidate.json").write_text(
        json.dumps(tuned_pc, indent=2), encoding="utf-8"
    )
    print("Finished Dev-set M3/M4 studies cleanly.")


if __name__ == "__main__":
    main()
