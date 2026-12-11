"""Bonus 5: full-pipeline runtime of Pipeline F (final), reference vs optimised front ends.

1. Equivalence: run reference, 'exact' and 'f32' modes on every validation and test
   image (779) and count images whose final mask differs, plus differing pixels.
2. Timing: same 60 validation images, same process, 3 warm-up passes then 5 timed
   passes per mode, interleaved; report median and mean full-pipeline time per image.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import time

import cv2
import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT, read_pairs
from src.config import load_config
from src.pipeline import run_single_image

MODES = ("off", "exact", "f32")


def with_mode(cfg: dict, mode: str) -> dict:
    """Return a deep copy of `cfg` using the given fast_frontend mode."""
    out = copy.deepcopy(cfg)
    out["v2"]["fast_frontend"] = mode
    return out


def main() -> None:
    """Write equivalence and timing evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default="experiments/m04_improve/benchmark")
    args = parser.parse_args()
    base = load_config(ROOT / "configs/pipeline_f.yaml")
    cfgs = {m: with_mode(base, m) for m in MODES}
    frames = [pd.read_csv(ROOT / "experiments/v2/development_validation_manifest.csv"),
              pd.read_csv(ROOT / "data/splits/test_manifest.csv")]
    images = [img for f in frames for _, img, _ in read_pairs(f, args.data_root)]
    diff = {m: {"images_differing": 0, "pixels_differing": 0} for m in MODES[1:]}
    for img in images:
        ref = run_single_image(img, cfgs["off"])["mask"]
        for m in MODES[1:]:
            d = int((run_single_image(img, cfgs[m])["mask"] != ref).sum())
            diff[m]["pixels_differing"] += d
            diff[m]["images_differing"] += int(d > 0)
    sample = images[:60]
    for _ in range(3):
        for m in MODES:
            for img in sample:
                run_single_image(img, cfgs[m])
    times = {m: [] for m in MODES}
    for _ in range(5):
        for m in MODES:
            t = time.perf_counter()
            for img in sample:
                run_single_image(img, cfgs[m])
            times[m].append((time.perf_counter() - t) / len(sample))
    result = {
        "images_checked": len(images), "equivalence_vs_reference": diff,
        "timed_images": len(sample), "warmup_passes": 3, "timed_passes": 5,
        "per_image_s": {m: {"median": float(np.median(v)), "mean": float(np.mean(v)),
                            "passes": v} for m, v in times.items()},
        "speedup_median": {m: float(np.median(times["off"]) / np.median(times[m]))
                           for m in MODES[1:]},
        "environment": {"python": platform.python_version(),
                        "platform": platform.platform(), "numpy": np.__version__,
                        "opencv": cv2.__version__, "cpu": platform.processor() or "n/a"},
        "scope": "full Pipeline F per image, including quantification",
    }
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("equivalence_vs_reference", "speedup_median")},
                     indent=2))
    print({m: result["per_image_s"][m]["median"] for m in MODES})


if __name__ == "__main__":
    main()
