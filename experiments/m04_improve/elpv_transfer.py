"""Bonus 3: image-level transfer of frozen C, D, E and F to the full ELPV dataset.

ELPV (Deitsch et al., CC BY-NC-SA 4.0) gives 2,624 300x300 EL cell images with a
defect probability in {0, 1/3, 2/3, 1}; there are no pixel masks, so pixel IoU is
undefined. Score = predicted defect area fraction. Positive = probability 1.0,
negative = probability 0.0; the 1/3 and 2/3 'uncertain' labels are excluded.
ROC AUC uses the Mann-Whitney statistic with a 1,000-draw stratified bootstrap.
No parameter is changed for ELPV: this is a pure transfer test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.v2_bonus import auc
from experiments.v2_prepare import ROOT
from src.config import load_config
from src.data import load_image
from src.pipeline import run_single_image

PIPELINES = ("pipeline_c", "pipeline_d", "pipeline_e", "pipeline_f")


def main() -> None:
    """Run all images, write per-image scores and AUC summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--elpv-root", required=True,
                        help="folder containing labels.csv and images/")
    parser.add_argument("--out", default="experiments/m04_improve/elpv")
    args = parser.parse_args()
    root = Path(args.elpv_root)
    labels = pd.read_csv(root / "labels.csv", sep=r"\s+", header=None,
                         names=["path", "probability", "type"])
    labels = labels[labels.probability.isin([0.0, 1.0])].reset_index(drop=True)
    cfgs = {p: load_config(ROOT / f"configs/{p}.yaml") for p in PIPELINES}
    records = []
    for row in labels.to_dict("records"):
        image = load_image(root / row["path"])
        for name, cfg in cfgs.items():
            mask = run_single_image(image, cfg)["mask"]
            records.append({**row, "pipeline": name, "area_fraction": float(mask.mean())})
    frame = pd.DataFrame(records)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "per_image.csv", index=False)
    rows = []
    for name, g in frame.groupby("pipeline"):
        for cell, sub in [("all", g), ("mono", g[g.type == "mono"]),
                          ("poly", g[g.type == "poly"])]:
            y = (sub.probability == 1.0).to_numpy(int)
            s = sub.area_fraction.to_numpy(float)
            rng = np.random.default_rng(42)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            boots = [auc(y[i], s[i]) for i in (np.r_[rng.choice(pos, len(pos)),
                                                       rng.choice(neg, len(neg))]
                                               for _ in range(1000))]
            rows.append({"pipeline": name, "cells": cell, "n": len(sub),
                         "positives": int(y.sum()), "roc_auc": auc(y, s),
                         "ci95_low": float(np.quantile(boots, .025)),
                         "ci95_high": float(np.quantile(boots, .975)),
                         "mean_area_fraction_pos": float(s[y == 1].mean()),
                         "mean_area_fraction_neg": float(s[y == 0].mean())})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    (out / "protocol.json").write_text(json.dumps({
        "images_used": int(len(labels)), "excluded": "probability 1/3 and 2/3",
        "source": "https://github.com/zae-bayern/elpv-dataset (CC BY-NC-SA 4.0)",
        "images_redistributed": False}, indent=2))


if __name__ == "__main__":
    main()
