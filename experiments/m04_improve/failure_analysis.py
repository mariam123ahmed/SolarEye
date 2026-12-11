"""Stage-attributed failure analysis of a frozen pipeline (E or F) on the official test split.

Each image with IoU < 0.1 is assigned the earliest stage that explains the loss:
  roi_excluded       - most ground-truth pixels lie outside the cell ROI
  below_threshold    - no candidate component touches the ground truth
                       (defect contrast too low for the Sauvola threshold)
  ranking_dropped    - a candidate touched the ground truth but ranking removed it
  false_positive_only- prediction kept, overlaps truth weakly (boundary/merge errors)
  empty_prediction   - nothing survived thresholding and filtering at all
The 20 worst images get a figure showing every intermediate stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.v2_prepare import ROOT, read_pairs  # noqa: E402
from src.config import load_config  # noqa: E402
from src.metrics import compute_iou  # noqa: E402
from src.pipeline import run_single_image  # noqa: E402


def categorise(out: dict, gt: np.ndarray) -> str:
    """Return the failure category for one low-IoU image."""
    g = gt.astype(bool)
    roi = out["cell_roi"].astype(bool)
    cand = out["stages"]["07_candidates"] > 0
    final = out["mask"].astype(bool)
    if g.any() and (g & ~roi).sum() > 0.5 * g.sum():
        return "roi_excluded"
    if not cand.any():
        return "empty_prediction"
    if not (cand & g).any():
        return "below_threshold"
    if not (final & g).any():
        return "ranking_dropped"
    return "false_positive_only"


def main() -> None:
    """Write per-image categories, counts and the worst-20 stage figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--pipeline", default="pipeline_f")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = ROOT / (args.out or f"experiments/m04_improve/failure_{args.pipeline}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / f"configs/{args.pipeline}.yaml")
    frame = pd.read_csv(ROOT / "data/splits/test_manifest.csv")
    rows, keep = [], {}
    for row, image, gt in read_pairs(frame, args.data_root):
        out = run_single_image(image, cfg)
        iou = compute_iou(out["mask"], gt)
        cat = categorise(out, gt) if iou < 0.1 else "ok"
        rows.append({"image_id": row["image_id"], "iou": iou, "category": cat,
                     "gt_px": int(gt.sum()), "pred_px": int(out["mask"].sum())})
        keep[row["image_id"]] = (image, gt, out)
        if len(keep) > 60:  # keep memory bounded: retain only current worst candidates
            worst = sorted(rows, key=lambda r: (r["iou"], r["gt_px"]))[:40]
            ids = {r["image_id"] for r in worst}
            keep = {k: v for k, v in keep.items() if k in ids}
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "test_categories.csv", index=False)
    counts = table[table.category != "ok"].category.value_counts().to_dict()
    worst = table.nsmallest(20, ["iou", "gt_px"])
    worst.to_csv(out_dir / "worst20.csv", index=False)
    stages = ["01_raw_gray", "03_frequency", "04_enhanced", "05_cell_roi",
              "06_raw_seg", "07_candidates", "08_final_ranked"]
    fig, axes = plt.subplots(20, len(stages) + 1, figsize=(2.0 * (len(stages) + 1), 40))
    for r, rec in enumerate(worst.to_dict("records")):
        image, gt, out = keep[rec["image_id"]]
        for c, key in enumerate(stages):
            axes[r, c].imshow(out["stages"][key], cmap="gray", vmin=0, vmax=255)
            if r == 0:
                axes[r, c].set_title(key[3:], fontsize=8)
        axes[r, -1].imshow(image, cmap="gray")
        axes[r, -1].contour(gt, levels=[.5], colors=["lime"], linewidths=.6)
        axes[r, -1].contour(out["mask"], levels=[.5], colors=["red"], linewidths=.6)
        if r == 0:
            axes[r, -1].set_title("GT green / pred red", fontsize=8)
        axes[r, 0].set_ylabel(f"{rec['category']}\nIoU={rec['iou']:.2f}", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / "worst20_stages.png", dpi=80)
    plt.close(fig)
    summary = {"test_images": len(table), "low_iou_images(<0.1)": int((table.iou < .1).sum()),
               "category_counts": counts,
               "most_common": max(counts, key=counts.get) if counts else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
