"""Summarise frozen C, D, E and F on identical images: means, pooled IoU, CIs, size bins.

Reads per-image CSVs written by experiments/v2_evaluate.py. Pooled IoU is computed from
summed TP/FP/FN pixels; mean IoU averages per-image IoU. The paired bootstrap resamples
images (10,000 draws, seed 20261210) to give a 95% interval for mean-IoU differences.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT

RES = ROOT / "experiments/m04_improve"
SOURCES = {
    "development_validation": [ROOT / "experiments/v2/verify_val_base/all_per_image.csv",
                               ROOT / "experiments/v2/verify_val_cd/all_per_image.csv",
                               RES / "validation_e/all_per_image.csv",
                               RES / "validation_f/all_per_image.csv"],
    "official_test": [RES / "official_test_rest/all_per_image.csv",
                      RES / "official_test_ce/all_per_image.csv",
                      RES / "official_test_f/all_per_image.csv"],
}
SIZE_BINS = [0, 100, 300, 1000, np.inf]
SIZE_LABELS = ["<=100 px", "101-300 px", "301-1000 px", ">1000 px"]


def table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per pipeline with mean and pooled metrics and failure counts."""
    rows = []
    for name, g in frame.groupby("pipeline"):
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        rows.append({"pipeline": name, "n": len(g), "mean_iou": g.iou.mean(),
                     "std_iou": g.iou.std(ddof=0), "median_iou": g.iou.median(),
                     "pooled_iou": tp / (tp + fp + fn), "mean_dice": g.dice.mean(),
                     "mean_precision": g.precision.mean(), "mean_recall": g.recall.mean(),
                     "fp_pixels": int(fp), "fn_pixels": int(fn),
                     "zero_iou_images": int((g.iou == 0).sum()),
                     "best_iou": g.iou.max(), "worst_iou": g.iou.min(),
                     "median_runtime_s": g.runtime_s.median(),
                     "mean_runtime_s": g.runtime_s.mean()})
    return pd.DataFrame(rows).sort_values("mean_iou", ascending=False)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, draws: int = 10000) -> dict:
    """95% percentile interval for mean(a - b) over images."""
    rng = np.random.default_rng(20261210)
    diff = a - b
    idx = rng.integers(0, len(diff), (draws, len(diff)))
    boots = diff[idx].mean(1)
    return {"mean_diff": float(diff.mean()), "ci95_low": float(np.quantile(boots, .025)),
            "ci95_high": float(np.quantile(boots, .975)),
            "images_better": int((diff > 0).sum()), "images_worse": int((diff < 0).sum())}


def main() -> None:
    """Write comparison tables and a JSON summary for both protocols."""
    summary = {}
    for protocol, files in SOURCES.items():
        frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        frame["gt_px"] = frame.tp + frame.fn
        tab = table(frame)
        tab.to_csv(RES / f"comparison_{protocol}.csv", index=False)
        wide = frame.pivot(index="image_id", columns="pipeline", values="iou")
        tests = {f"{a[-1].upper()}_vs_{b}": paired_bootstrap(wide[a].to_numpy(),
                                                             wide[b].to_numpy())
                 for a, b in (("pipeline_f", "pipeline_e"), ("pipeline_f", "pipeline_d"),
                              ("pipeline_f", "pipeline_c"), ("pipeline_e", "pipeline_d"))}
        gt = frame.drop_duplicates("image_id").set_index("image_id").gt_px
        bins = pd.cut(gt, SIZE_BINS, labels=SIZE_LABELS)
        cols = ["pipeline_c", "pipeline_d", "pipeline_e", "pipeline_f"]
        size = wide[cols].groupby(bins, observed=True).agg(["mean", "count"])
        size.columns = [f"{a}_{b}" for a, b in size.columns]
        size.to_csv(RES / f"by_defect_size_{protocol}.csv")
        summary[protocol] = {"table": tab.round(6).to_dict("records"), "paired": tests}
        print(protocol)
        print(tab[["pipeline", "mean_iou", "pooled_iou", "mean_dice", "mean_precision",
                   "mean_recall", "zero_iou_images", "median_runtime_s"]].round(4)
              .to_string(index=False))
        print(json.dumps(tests, indent=1))
        print(size.round(4).to_string())
    (RES / "comparison_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
