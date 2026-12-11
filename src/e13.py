"""Expose the frozen study operator through the stage explorer contract."""
from time import perf_counter
import numpy as np
from experiments.m04.candidate import refine
from src.classical_v2 import refined_features
from src.morphology import quantify_defects


def run_e13(image, cfg):
    """Use only the grayscale field and fixed parameters during inference."""
    if image.dtype != np.uint8 or image.ndim != 2 or not image.size:
        raise ValueError("Expected nonempty 2D uint8 image")
    base = cfg["v2"]
    start = perf_counter()
    timings = {}
    restored, freq, enhanced, roi, response = refined_features(image, base, timings)
    t = perf_counter()
    mask, roi = refine(image, roi, response, base, cfg["candidate"])
    timings["segmentation_morphology"] = perf_counter() - t
    t = perf_counter()
    stats = quantify_defects(mask, cell_area_px=int(roi.sum()))
    timings["quantification"] = perf_counter() - t
    raw = ((response > base["high"]) & (roi > 0)).astype(np.uint8)
    return dict(mask=mask, cell_roi=roi, response=response, stats=stats,
                runtime_s=perf_counter() - start, stage_timings_s=timings,
                metadata=dict(pipeline="pipeline_e13", classical_only=True),
                stages={"01_raw_gray": image, "02_restored": restored,
                        "03_frequency": freq, "04_enhanced": enhanced,
                        "05_cell_roi": roi * 255, "06_raw_seg": raw * 255,
                        "07_final_refined": mask * 255})
