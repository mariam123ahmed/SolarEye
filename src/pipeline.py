"""End-to-end SolarEye classical DIP pipeline orchestration (M2/M3).

Owner: Mariam (Member 1 — Tech Lead, Integration & Metrics).
Keeps Baselines 0 & 1 strictly pure and separated from Pipelines A, B, and C.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.enhancement import (
    apply_clahe,
    apply_contrast_stretching,
    apply_gamma_correction,
    apply_gradient_sharpening,
    apply_laplacian_sharpening,
    apply_log_transform,
    flatten_illumination,
    histogram_equalization_numpy,
)
from src.frequency import apply_frequency_mask, homomorphic_filter
from src.frequency_masks import (
    butterworth_frequency_mask,
    gaussian_frequency_mask,
    ideal_frequency_mask,
    vertical_axis_notch_mask,
)
from src.morphology import (
    classify_cell_status,
    connected_component_stats,
    connect_broken_cracks,
    fill_holes,
    morph_closing,
    morph_opening,
    morphological_open_close,
    quantify_defects,
    remove_small_components,
)
from src.restoration import (
    alpha_trimmed_mean_filter_numpy,
    bilateral_denoise,
    gaussian_filter_spatial,
    mean_filter_spatial,
    median_filter_numpy,
)
from src.segmentation import (
    adaptive_threshold_dark,
    baseline0_fixed_threshold,
    baseline1_otsu_opening,
    extract_active_cell_roi,
    global_threshold,
    otsu_threshold_numpy,
    sauvola_threshold_numpy,
    sobel_gradients_numpy,
    suppress_horizontal_busbars,
)


def run_baseline_0(
    image: np.ndarray,
    threshold: int = 127,
    dark_defects: bool = True,
) -> dict[str, Any]:
    """Execute strictly pure Baseline 0 (`raw < 127`, no pre/post-processing)."""
    t0 = time.perf_counter()
    mask = baseline0_fixed_threshold(
        image, thresh=threshold, dark_defects=dark_defects
    )
    stats = connected_component_stats(mask, connectivity=8)
    elapsed = float(time.perf_counter() - t0)
    return {
        "mask": mask,
        "stages": {
            "01_raw_gray": image,
            "02_fixed_threshold_127": (mask * 255).astype(np.uint8),
        },
        "stage_timings_s": {"threshold": elapsed},
        "runtime_s": elapsed,
        "stats": stats,
        "metadata": {
            "pipeline": "baseline_0",
            "threshold": int(threshold),
            "dark_defects": bool(dark_defects),
        },
    }


def run_baseline_1(
    image: np.ndarray,
    opening_size: int = 3,
    opening_shape: str = "rect",
    dark_defects: bool = True,
) -> dict[str, Any]:
    """Execute Baseline 1 (Otsu polarity inversion + single `3x3` opening)."""
    t0 = time.perf_counter()
    otsu_thresh, opened = baseline1_otsu_opening(
        image,
        opening_size=opening_size,
        opening_shape=opening_shape,
        dark_defects=dark_defects,
    )
    stats = connected_component_stats(opened, connectivity=8)
    elapsed = float(time.perf_counter() - t0)
    return {
        "mask": opened,
        "stages": {
            "01_raw_gray": image,
            "02_otsu_plus_opening": (opened * 255).astype(np.uint8),
        },
        "stage_timings_s": {"otsu_and_opening": elapsed},
        "runtime_s": elapsed,
        "stats": stats,
        "metadata": {
            "pipeline": "baseline_1",
            "otsu_threshold": int(otsu_thresh),
            "opening_size": int(opening_size),
            "opening_shape": opening_shape,
            "dark_defects": bool(dark_defects),
        },
    }


def _apply_restoration_stage(
    image: np.ndarray,
    rest_cfg: dict[str, Any],
) -> np.ndarray:
    """Dispatch configured spatial restoration method."""
    method = str(rest_cfg.get("method", "none")).lower()
    ksize = int(rest_cfg.get("ksize", 3))
    if method in ("none", ""):
        return image.copy()
    if method == "mean":
        return mean_filter_spatial(image, ksize=ksize)
    if method == "median":
        return median_filter_numpy(image, ksize=ksize)
    if method == "alpha_trimmed":
        return alpha_trimmed_mean_filter_numpy(
            image, ksize=ksize, d=int(rest_cfg.get("d", 2))
        )
    if method == "gaussian":
        return gaussian_filter_spatial(
            image, ksize=ksize, sigma=float(rest_cfg.get("sigma", 1.0))
        )
    if method == "bilateral":
        return bilateral_denoise(
            image,
            d=int(rest_cfg.get("d", 5)),
            sigma_color=float(rest_cfg.get("sigma_color", 25.0)),
            sigma_space=float(rest_cfg.get("sigma_space", 5.0)),
        )
    raise ValueError(f"Unsupported restoration method '{method}'.")


def _apply_frequency_stage(
    image: np.ndarray,
    freq_cfg: dict[str, Any],
) -> np.ndarray:
    """Dispatch configured frequency-domain filtering stage."""
    if not bool(freq_cfg.get("enabled", False)):
        return image
    method = str(freq_cfg.get("method", "butterworth_lp")).lower()
    cutoff = float(freq_cfg.get("cutoff", 45.0))
    order = int(freq_cfg.get("order", 2))
    if method == "homomorphic":
        return homomorphic_filter(
            image,
            gamma_low=float(freq_cfg.get("gamma_low", 0.6)),
            gamma_high=float(freq_cfg.get("gamma_high", 1.4)),
            cutoff=cutoff,
        )
    if method == "ideal_lp":
        msk = ideal_frequency_mask(image.shape, cutoff=cutoff, highpass=False)
        return apply_frequency_mask(image, msk)
    if method == "butterworth_lp":
        msk = butterworth_frequency_mask(
            image.shape, cutoff=cutoff, order=order, highpass=False
        )
        return apply_frequency_mask(image, msk)
    if method == "gaussian_lp":
        msk = gaussian_frequency_mask(image.shape, cutoff=cutoff, highpass=False)
        return apply_frequency_mask(image, msk)
    if method == "busbar_notch":
        msk = vertical_axis_notch_mask(
            image.shape,
            dc_preserve_radius=float(freq_cfg.get("dc_radius", 8.0)),
            half_width=float(freq_cfg.get("half_width", 2.5)),
        )
        return apply_frequency_mask(image, msk)
    raise ValueError(f"Unsupported frequency method '{method}'.")


def _apply_enhancement_stage(
    image: np.ndarray,
    enh_cfg: dict[str, Any],
) -> np.ndarray:
    """Dispatch configured spatial enhancement method."""
    method = str(enh_cfg.get("method", "none")).lower()
    if method in ("none", ""):
        return image.copy()
    if method == "clahe":
        tiles = tuple(enh_cfg.get("tile_grid_size", (8, 8)))
        return apply_clahe(
            image,
            clip_limit=float(enh_cfg.get("clip_limit", 2.0)),
            tile_grid_size=(int(tiles[0]), int(tiles[1])),
        )
    if method == "hist_eq":
        return histogram_equalization_numpy(image)
    if method == "contrast_stretch":
        return apply_contrast_stretching(
            image,
            low_pct=float(enh_cfg.get("low_pct", 2.0)),
            high_pct=float(enh_cfg.get("high_pct", 98.0)),
        )
    if method == "gamma":
        return apply_gamma_correction(image, gamma=float(enh_cfg.get("gamma", 1.0)))
    if method == "log":
        return apply_log_transform(image)
    if method == "flatten_clahe":
        flat = flatten_illumination(
            image, sigma=float(enh_cfg.get("illum_sigma", 35.0))
        )
        tiles = tuple(enh_cfg.get("tile_grid_size", (8, 8)))
        return apply_clahe(
            flat,
            clip_limit=float(enh_cfg.get("clip_limit", 2.0)),
            tile_grid_size=(int(tiles[0]), int(tiles[1])),
        )
    if method == "laplacian_sharpen":
        return apply_laplacian_sharpening(
            image, alpha=float(enh_cfg.get("alpha", 0.5))
        )
    if method == "gradient_sharpen":
        return apply_gradient_sharpening(
            image, alpha=float(enh_cfg.get("alpha", 0.3))
        )
    raise ValueError(f"Unsupported enhancement method '{method}'.")


def _apply_segmentation_stage(
    image: np.ndarray,
    seg_cfg: dict[str, Any],
    dark_defects: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dispatch configured segmentation stage."""
    method = str(seg_cfg.get("method", "otsu_numpy")).lower()
    if method == "fixed_threshold":
        t_val = int(seg_cfg.get("threshold", 127))
        return global_threshold(image, t_val, dark_defects), {"threshold": t_val}
    if method == "otsu_numpy":
        t_val, msk = otsu_threshold_numpy(image, dark_defects=dark_defects)
        return msk, {"otsu_threshold": t_val}
    if method == "adaptive":
        msk = adaptive_threshold_dark(
            image,
            block_size=int(seg_cfg.get("block_size", 31)),
            c_offset=float(seg_cfg.get("c_offset", 8.0)),
            method=str(seg_cfg.get("adaptive_type", "gaussian")),
        )
        return msk, {}
    if method == "sauvola":
        msk = sauvola_threshold_numpy(
            image,
            window_size=int(seg_cfg.get("window_size", 25)),
            k=float(seg_cfg.get("k", 0.2)),
            r_dyn=float(seg_cfg.get("r_dyn", 128.0)),
        )
        return msk, {}
    if method == "sobel_otsu":
        _, _, mag = sobel_gradients_numpy(image)
        scale = max(float(mag.max()), 1.0)
        mag_u8 = np.clip(np.rint(mag / scale * 255.0), 0, 255).astype(np.uint8)
        t_val, msk = otsu_threshold_numpy(mag_u8, dark_defects=False)
        return msk, {"sobel_otsu_threshold": t_val}
    raise ValueError(f"Unsupported segmentation method '{method}'.")


def run_pipeline_a(
    image: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Pipeline A: Spatial enhancement -> Global or Otsu thresholding."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    dark = bool(config.get("dark_defects", True))

    t0 = time.perf_counter()
    enhanced = _apply_enhancement_stage(image, config.get("enhancement", {}))
    timings["enhancement"] = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    mask, seg_meta = _apply_segmentation_stage(
        enhanced, config.get("segmentation", {}), dark_defects=dark
    )
    timings["segmentation"] = float(time.perf_counter() - t1)

    stats = connected_component_stats(mask, connectivity=8)
    total_t = float(time.perf_counter() - t_start)
    return {
        "mask": mask,
        "stages": {
            "01_raw_gray": image,
            "02_enhanced": enhanced,
            "03_segmented": (mask * 255).astype(np.uint8),
        },
        "stage_timings_s": timings,
        "runtime_s": total_t,
        "stats": stats,
        "metadata": {"pipeline": "pipeline_a", **seg_meta},
    }


def run_pipeline_b(
    image: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Pipeline B: Spatial/frequency restoration -> Adaptive/edge segmentation."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    dark = bool(config.get("dark_defects", True))

    t0 = time.perf_counter()
    restored = _apply_restoration_stage(image, config.get("restoration", {}))
    timings["restoration"] = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    freq_out = _apply_frequency_stage(restored, config.get("frequency", {}))
    timings["frequency"] = float(time.perf_counter() - t1)

    t2 = time.perf_counter()
    mask, seg_meta = _apply_segmentation_stage(
        freq_out, config.get("segmentation", {}), dark_defects=dark
    )
    timings["segmentation"] = float(time.perf_counter() - t2)

    stats = connected_component_stats(mask, connectivity=8)
    total_t = float(time.perf_counter() - t_start)
    return {
        "mask": mask,
        "stages": {
            "01_raw_gray": image,
            "02_restored": restored,
            "03_frequency": freq_out,
            "04_segmented": (mask * 255).astype(np.uint8),
        },
        "stage_timings_s": timings,
        "runtime_s": total_t,
        "stats": stats,
        "metadata": {"pipeline": "pipeline_b", **seg_meta},
    }


def run_pipeline_c(
    image: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Pipeline C: Restoration + Enhancement + Active ROI -> Seg -> Morphology."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    dark = bool(config.get("dark_defects", True))

    t0 = time.perf_counter()
    restored = _apply_restoration_stage(image, config.get("restoration", {}))
    timings["restoration"] = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    freq_out = _apply_frequency_stage(restored, config.get("frequency", {}))
    timings["frequency"] = float(time.perf_counter() - t1)

    t2 = time.perf_counter()
    enhanced = _apply_enhancement_stage(freq_out, config.get("enhancement", {}))
    timings["enhancement"] = float(time.perf_counter() - t2)

    t3 = time.perf_counter()
    roi_cfg = config.get("roi", {})
    use_roi = bool(roi_cfg.get("enabled", True))
    if use_roi:
        cell_roi = extract_active_cell_roi(
            restored,
            border_margin=int(roi_cfg.get("border_margin", 13)),
            keep_top_k=int(roi_cfg.get("keep_top_k", 2)),
        )
    else:
        cell_roi = np.ones_like(image, dtype=np.uint8)
    raw_seg, seg_meta = _apply_segmentation_stage(
        enhanced, config.get("segmentation", {}), dark_defects=dark
    )
    masked_seg = (raw_seg & cell_roi).astype(np.uint8)
    if bool(config.get("segmentation", {}).get("suppress_busbars", True)):
        masked_seg = suppress_horizontal_busbars(
            masked_seg,
            min_aspect=float(
                config.get("segmentation", {}).get("busbar_min_aspect", 8.0)
            ),
            max_height_px=int(
                config.get("segmentation", {}).get("busbar_max_height", 6)
            ),
            min_length_px=int(
                config.get("segmentation", {}).get("busbar_min_length", 40)
            ),
        )
    timings["segmentation_and_roi"] = float(time.perf_counter() - t3)

    t4 = time.perf_counter()
    morph_cfg = config.get("morphology", {})
    refined = masked_seg.copy()
    if bool(morph_cfg.get("enabled", True)):
        shape = str(morph_cfg.get("shape", "rect"))
        order = str(morph_cfg.get("order", "open_close"))
        open_k = int(morph_cfg.get("open_ksize", 0))
        close_k = int(morph_cfg.get("close_ksize", 0))
        if order == "close_open":
            if close_k >= 3:
                refined = morph_closing(refined, ksize=close_k, shape=shape)
            if open_k >= 3:
                refined = morph_opening(refined, ksize=open_k, shape=shape)
        elif open_k >= 3 and close_k >= 3:
            refined = morphological_open_close(
                refined, open_ksize=open_k, close_ksize=close_k, shape=shape
            )
        elif open_k >= 3:
            refined = morph_opening(refined, ksize=open_k, shape=shape)
        elif close_k >= 3:
            refined = morph_closing(refined, ksize=close_k, shape=shape)

        if bool(morph_cfg.get("fill_holes", True)):
            refined = fill_holes(refined)
        min_area = int(morph_cfg.get("min_area_px", 15))
        if min_area > 1:
            refined = remove_small_components(refined, min_area_px=min_area)
        bridge_k = int(morph_cfg.get("bridge_ksize", 0))
        if bridge_k >= 3:
            refined = connect_broken_cracks(
                refined, ksize=bridge_k, shape=str(morph_cfg.get("bridge_shape", "ellipse"))
            )
    timings["morphology"] = float(time.perf_counter() - t4)

    t5 = time.perf_counter()
    q_cfg = config.get("quantification", {})
    cell_area = int(cell_roi.sum()) if use_roi else image.size
    stats = quantify_defects(
        refined,
        cell_area_px=cell_area,
        connectivity=int(q_cfg.get("connectivity", 8)),
    )
    triage = classify_cell_status(
        stats,
        area_grade_a_max_pct=float(q_cfg.get("area_grade_a_max_pct", 0.01)),
        area_grade_b_max_pct=float(q_cfg.get("area_grade_b_max_pct", 0.10)),
        count_warning=int(q_cfg.get("count_warning", 3)),
    )
    timings["quantification"] = float(time.perf_counter() - t5)

    total_t = float(time.perf_counter() - t_start)
    return {
        "mask": refined,
        "cell_roi": cell_roi,
        "stages": {
            "01_raw_gray": image,
            "02_restored": restored,
            "03_frequency": freq_out,
            "04_enhanced": enhanced,
            "05_cell_roi": (cell_roi * 255).astype(np.uint8),
            "06_raw_seg": (masked_seg * 255).astype(np.uint8),
            "07_final_refined": (refined * 255).astype(np.uint8),
        },
        "stage_timings_s": timings,
        "runtime_s": total_t,
        "stats": stats,
        "triage_label": triage,
        "metadata": {"pipeline": "pipeline_c", **seg_meta, "triage_label": triage},
    }


def run_single_image(
    image: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch `image` to the pipeline named in `cfg['pipeline']`."""
    name = str(cfg.get("pipeline", "")).strip()
    dark = bool(cfg.get("dark_defects", True))
    if name == "baseline_0":
        thresh = int(cfg.get("segmentation", {}).get("threshold", 127))
        return run_baseline_0(image, threshold=thresh, dark_defects=dark)
    if name == "baseline_1":
        morph = cfg.get("morphology", {})
        ksize = int(morph.get("opening_ksize", 3))
        shape = str(morph.get("opening_shape", "rect"))
        return run_baseline_1(
            image, opening_size=ksize, opening_shape=shape, dark_defects=dark
        )
    if name == "pipeline_a":
        return run_pipeline_a(image, cfg)
    if name == "pipeline_b":
        return run_pipeline_b(image, cfg)
    if name == "pipeline_c":
        return run_pipeline_c(image, cfg)
    if name in ("pipeline_e", "pipeline_f", "pipeline_f_fast"):
        from src.component_ranking import run_pipeline_e
        return run_pipeline_e(image, cfg)
    if name == "pipeline_e13":
        from src.e13 import run_e13
        return run_e13(image, cfg)
    if name == "pipeline_d":
        from src.classical_v2 import run_pipeline_d
        return run_pipeline_d(image, cfg)
    raise ValueError(f"Unsupported pipeline name in config: '{name}'.")
