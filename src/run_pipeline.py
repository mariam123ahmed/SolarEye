"""Runnable entry point: full pipeline on a single raw image file.

Usage:
    python -m src.run_pipeline path/to/image.png
    python -m src.run_pipeline path/to/image.png --pipeline C --save out.png

The final mask is returned (and optionally saved) together with the defect-
area ratio and the A/B/C grade.  This module is what the demo app calls, so the
command line and the GUI never drift apart.
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from . import data as D
from . import pipeline as P
from . import morphology as M


def run_on_file(path: str, pipeline_name: str | None = None,
                save_mask: str | None = None) -> dict:
    """Run the named pipeline on a single image file.

    Returns a dict with the mask, the defect-area ratio, the A/B/C grade and
    per-stage timing.  When ``save_mask`` is given the mask is written there.
    """
    img = D.load_image(path, as_gray=True)
    res = run_on_image(img, pipeline_name)
    if save_mask:
        os.makedirs(os.path.dirname(save_mask) or ".", exist_ok=True)
        if not cv2.imwrite(save_mask, (res['mask'] * 255).astype(np.uint8)):
            raise OSError(f"Could not save {save_mask}")
    return res


def run_on_image(img: np.ndarray, pipeline_name: str | None = None) -> dict:
    """Shared inference for normalized grayscale inputs: CLI and live demo."""
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError('Expected uint8 grayscale image')
    pipeline_name = pipeline_name or P.selected_pipeline()
    t0 = time.perf_counter()
    stages = []
    if pipeline_name == "trivial":
        mask = P.baseline_trivial(img)
    elif pipeline_name == "simple":
        mask = P.baseline_simple(img)
    elif pipeline_name == "A":
        mask, stages = P.pipeline_a(img)
    elif pipeline_name == "B":
        mask, stages = P.pipeline_b(img)
    elif pipeline_name == "C":
        mask, stages = P.pipeline_c(img)
    else:
        raise ValueError(f"unknown pipeline {pipeline_name!r}")
    cfg = P.selected_c_config() if pipeline_name == "C" else P.PipelineCConfig()
    grade, ratio = M.grade_decision(mask, cfg.grade_a_pct, cfg.grade_b_pct)
    from .compression import compression_stats
    return {
        "mask": mask, "stages": stages, "grade": grade,
        "pipeline": pipeline_name, "n_stages": len(stages),
        "elapsed_ms": (time.perf_counter()-t0)*1000,
        "stage_ms": {s.name:s.elapsed_ms for s in stages if s.elapsed_ms > 0},
        **M.measure(mask), **compression_stats(mask),
    }


def _main():
    ap = argparse.ArgumentParser(description="Run the MSPS defect pipeline.")
    ap.add_argument("image", help="path to a raw PV cell image")
    ap.add_argument("--pipeline", default=None,
                    choices=["trivial", "simple", "A", "B", "C"])
    ap.add_argument("--save", default=None,
                    help="optional path to save the predicted mask")
    args = ap.parse_args()

    t0 = time.time()
    res = run_on_file(args.image, args.pipeline, args.save)
    dt = time.time() - t0
    print(f"pipeline     : {res['pipeline']}")
    print(f"image        : {args.image}")
    print(f"grade        : {res['grade']}")
    print(f"defect ratio : {res['defect_ratio_pct']:.4f} %")
    print(f"elapsed      : {dt * 1000:.1f} ms")
    if args.save:
        print(f"mask saved to: {args.save}")


if __name__ == "__main__":
    _main()
