"""Noise robustness of frozen D and E: 3 noise levels x 3 seeds on validation images.

Gaussian sigma in {5, 10, 20} and salt-and-pepper amount in {0.01, 0.03, 0.08},
seeds {7, 42, 2026}, plus the clean reference. Ground truth is the clean mask.
Reports mean IoU per trial and mean +/- population SD over seeds per level.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT, read_pairs
from src.config import load_config
from src.data import add_gaussian_noise, add_salt_pepper_noise
from src.metrics import compute_iou
from src.pipeline import run_single_image

LEVELS = {"gaussian": (5.0, 10.0, 20.0), "salt_pepper": (0.01, 0.03, 0.08)}
SEEDS = (7, 42, 2026)


def degrade(image: np.ndarray, kind: str, level: float, seed: int) -> np.ndarray:
    """Apply one controlled degradation with a fixed seed."""
    if kind == "gaussian":
        return add_gaussian_noise(image, sigma=level, seed=seed)
    return add_salt_pepper_noise(image, density=level, seed=seed)


def main() -> None:
    """Write one row per (pipeline, noise, level, seed) and a level summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--out", default="experiments/m04_improve/robustness")
    args = parser.parse_args()
    cfg = load_config(ROOT / f"configs/{args.pipeline}.yaml")
    frame = pd.read_csv(ROOT / "experiments/v2/development_validation_manifest.csv")
    pairs = [(image, gt) for _, image, gt in read_pairs(frame, args.data_root)]
    rows = [{"pipeline": args.pipeline, "noise": "clean", "level": 0.0, "seed": -1,
             "mean_iou": float(np.mean([compute_iou(run_single_image(i, cfg)["mask"], g)
                                        for i, g in pairs]))}]
    for kind, levels in LEVELS.items():
        for level in levels:
            for seed in SEEDS:
                ious = [compute_iou(run_single_image(degrade(i, kind, level, seed),
                                                     cfg)["mask"], g) for i, g in pairs]
                rows.append({"pipeline": args.pipeline, "noise": kind, "level": level,
                             "seed": seed, "mean_iou": float(np.mean(ious))})
                print(json.dumps(rows[-1]), flush=True)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(rows)
    trials.to_csv(out / f"{args.pipeline}_trials.csv", index=False)
    summary = (trials.groupby(["noise", "level"])["mean_iou"]
               .agg(mean="mean", std=lambda x: x.std(ddof=0), seeds="count").reset_index())
    summary.to_csv(out / f"{args.pipeline}_summary.csv", index=False)


if __name__ == "__main__":
    main()
