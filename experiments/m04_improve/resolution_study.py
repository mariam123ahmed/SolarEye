"""Spec 3.1 resolution / gray-level study with the final Pipeline F (tuning images only).

Spatial: downsample by s in {1, 0.75, 0.5, 0.25} (INTER_AREA), run F unchanged,
upsample the mask to native size (nearest) and score IoU against the native mask.
Gray levels: requantise to L in {256, 64, 16, 8, 4} levels (floor to bin, keep the
0-255 range), run F, score IoU. A fixed 120-image sample (seed 42) bounds runtime.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT, read_pairs
from src.config import load_config
from src.metrics import compute_iou
from src.pipeline import run_single_image

SCALES = (1.0, 0.75, 0.5, 0.25)
LEVELS = (256, 64, 16, 8, 4)


def main() -> None:
    """Write per-setting mean IoU to experiments/m04_improve/resolution/."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/pipeline_f.yaml")
    frame = pd.read_csv(ROOT / "experiments/v2/development_tuning_manifest.csv")
    pairs = [(i, g) for _, i, g in read_pairs(frame.sample(120, random_state=42),
                                              args.data_root)]
    rows = []
    for s in SCALES:
        ious = []
        for img, gt in pairs:
            small = img if s == 1 else cv2.resize(img, None, fx=s, fy=s,
                                                  interpolation=cv2.INTER_AREA)
            mask = run_single_image(small, cfg)["mask"]
            mask = cv2.resize(mask, gt.shape[::-1], interpolation=cv2.INTER_NEAREST)
            ious.append(compute_iou(mask, gt))
        rows.append({"study": "spatial", "setting": s, "mean_iou": float(np.mean(ious))})
        print(rows[-1], flush=True)
    for levels in LEVELS:
        step = 256 // levels
        ious = [compute_iou(run_single_image(((img // step) * step).astype(np.uint8),
                                             cfg)["mask"], gt) for img, gt in pairs]
        rows.append({"study": "gray_levels", "setting": levels,
                     "mean_iou": float(np.mean(ious))})
        print(rows[-1], flush=True)
    out = ROOT / "experiments/m04_improve/resolution"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "resolution_quantization_f.csv", index=False)
    (out / "protocol.json").write_text(json.dumps({"images": len(pairs), "seed": 42,
        "subset": "development_tuning", "pipeline": "pipeline_f (unchanged parameters)"}))


if __name__ == "__main__":
    main()
