"""Component-confidence ranking for Pipeline E (M04 improvement, classical rules only).

Failure analysis of Pipeline D on the development-tuning images showed that most
error comes from whole false-positive components rather than from bad boundaries:
1,936 false components against 679 true ones, and about 10x the true defect area.
True defects are darker relative to their local background than the clutter around
them, so each connected component is scored by a fixed contrast statistic of the
Sauvola response and only the strongest components in each image are kept.

The rule has no learned weights. Its parameters (score statistic, keep count, relative
cut-off) are chosen by grouped cross-validation on the development-tuning subset only.
"""
from __future__ import annotations

import cv2
import numpy as np

SCORES = ("p90", "mean", "max", "mass")


def component_table(mask: np.ndarray, response: np.ndarray) -> list[dict]:
    """Return per-component geometry and response statistics for an 8-connected mask.

    `mask` is binary uint8 0/1; `response` is the float Sauvola critical-k map.
    Each entry: label, area, bbox (x, y, w, h), mean, p90, max and mass of response.
    """
    return _labelled_table(mask, response)[1]


def _labelled_table(mask: np.ndarray, response: np.ndarray) -> tuple[np.ndarray, list]:
    """Label once and return (labels, rows) so ranking and masking always agree."""
    if mask.shape != response.shape or mask.ndim != 2:
        raise ValueError("mask and response must be equal 2D shapes.")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    rows = []
    flat_labels = labels.ravel()
    flat_resp = response.astype(np.float32).ravel()
    order = np.argsort(flat_labels, kind="stable")
    sorted_labels = flat_labels[order]
    bounds = np.searchsorted(sorted_labels, np.arange(count + 1))
    for k in range(1, count):
        values = flat_resp[order[bounds[k]:bounds[k + 1]]]
        x, y, w, h, area = (int(v) for v in stats[k])
        rows.append({"label": k, "area": area, "bbox": (x, y, w, h),
                     "mean": float(values.mean()),
                     "p90": float(np.percentile(values, 90)),
                     "max": float(values.max()),
                     "mass": float(values.sum())})
    return labels, rows


def rank_components(mask: np.ndarray, response: np.ndarray, score: str = "p90",
                    keep_top: int = 2, rel_cut: float = 0.0) -> np.ndarray:
    """Keep the `keep_top` highest-scoring components whose score >= rel_cut * best.

    keep_top <= 0 disables the count limit. rel_cut in [0, 1]; 0 disables it.
    Returns a uint8 0/1 mask. An empty input returns an empty mask.
    """
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}.")
    if not 0.0 <= rel_cut <= 1.0:
        raise ValueError("rel_cut must lie in [0, 1].")
    labels, table = _labelled_table(mask, response)
    out = np.zeros(mask.shape, np.uint8)
    if not table:
        return out
    table.sort(key=lambda row: row[score], reverse=True)
    best = table[0][score]
    chosen = [row for row in table if row[score] >= rel_cut * best]
    if keep_top > 0:
        chosen = chosen[:keep_top]
    keep = np.zeros(labels.max() + 1, bool)
    for row in chosen:
        keep[row["label"]] = True
    return keep[labels].astype(np.uint8)


def run_pipeline_e(image: np.ndarray, config: dict) -> dict:
    """Pipeline E/F: frozen Pipeline D front end plus component-confidence ranking.

    Pipeline F additionally enables `config['seam']` (vertical seam suppression).

    Stages: restoration (none) -> busbar notch (frequency) -> flatten + CLAHE ->
    convex cell ROI -> Sauvola critical-k response -> threshold, busbar suppression,
    open/close, hole filling, area filter (Pipeline D refinement at `high`) ->
    keep the `keep_top` components with the largest response maximum whose score is
    at least `rel_cut` of the strongest one. Returns the shared pipeline contract.
    """
    import time

    from src.classical_v2 import refine_c_mask, refined_features
    from src.morphology import quantify_defects

    if image.dtype != np.uint8 or image.ndim != 2 or not image.size:
        raise ValueError("Expected nonempty 2D uint8 image.")
    c = config["v2"]
    rank = config.get("ranking", {})
    start = time.perf_counter()
    timings: dict = {}
    restored, freq, enhanced, roi, response = refined_features(image, c, timings)
    t = time.perf_counter()
    candidates = refine_c_mask(response, roi, c)
    seam = config.get("seam")
    if seam and seam.get("enabled", False):
        candidates = suppress_vertical_seams(candidates, float(seam["height_frac"]),
                                             int(seam["max_width"]))
    timings["segmentation_morphology"] = time.perf_counter() - t
    t = time.perf_counter()
    mask = rank_components(candidates, response, score=rank.get("score", "max"),
                           keep_top=int(rank.get("keep_top", 2)),
                           rel_cut=float(rank.get("rel_cut", 0.85)))
    timings["component_ranking"] = time.perf_counter() - t
    t = time.perf_counter()
    stats = quantify_defects(mask, cell_area_px=int(roi.sum()))
    timings["quantification"] = time.perf_counter() - t
    return {"mask": mask, "cell_roi": roi, "response": response, "stats": stats,
            "runtime_s": time.perf_counter() - start, "stage_timings_s": timings,
            "stages": {"01_raw_gray": image, "02_restored": restored,
                       "03_frequency": freq, "04_enhanced": enhanced,
                       "05_cell_roi": roi * 255,
                       "06_raw_seg": ((response > c["high"]) & (roi > 0)).astype(
                           np.uint8) * 255,
                       "07_candidates": candidates * 255,
                       "08_final_ranked": mask * 255},
            "metadata": {"pipeline": config.get("pipeline", "pipeline_e"),
                         "engine": "refined_c+ranking",
                         "ai_assisted": True}}


def suppress_vertical_seams(mask: np.ndarray, height_frac: float = 0.3,
                            max_width: int = 40) -> np.ndarray:
    """Remove components taller than height_frac*H and at most max_width px wide.

    Targets the dark vertical gap between half-cells, which otherwise produces the
    strongest Sauvola response in the image. Mirrors D's horizontal busbar rule.
    """
    if not 0 < height_frac <= 1 or max_width < 1:
        raise ValueError("height_frac must be in (0, 1] and max_width >= 1.")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    remove = (stats[:, cv2.CC_STAT_HEIGHT] >= height_frac * mask.shape[0])
    remove &= stats[:, cv2.CC_STAT_WIDTH] <= max_width
    remove[0] = False
    out = mask.astype(np.uint8).copy()
    out[remove[labels]] = 0
    return out
