"""Bounded grouped study of Pipeline E candidates on development-tuning images only.

Grid: ROI margin x Sauvola high threshold x hysteresis low ratio x minimum area
(24 front-end settings) times 28 component-ranking rules (including 'no ranking',
which reproduces Pipeline D when the front end equals D). Per-image IoU is computed
for every configuration. Selection is then checked with 5-fold grouped cross-validation:
pick the best mean-IoU configuration on four folds of groups, score it on the fifth.
The validation (276) and legacy test (503) images are never loaded here.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT
from src.classical_v2 import convex_cell_roi, refine_c_mask
from src.component_ranking import _labelled_table
from src.config import load_config

MARGINS = (2, 5)
HIGHS = (0.16, 0.19, 0.22)
LOWS = (1.0, 0.75)
MIN_AREAS = (20, 40)
RANKINGS = [("none", 0, 0.0)] + [
    (s, k, r) for s in ("p90", "mean", "max") for k in (1, 2, 3) for r in (0.0, 0.7, 0.85)]


def ranking_iou(rows: list, inter: np.ndarray, gt_area: int, rule: tuple) -> float:
    """IoU after keeping components chosen by `rule`, from per-component intersections."""
    score, top, cut = rule
    if score == "none" or not rows:
        chosen = range(len(rows))
    else:
        order = sorted(range(len(rows)), key=lambda i: rows[i][score], reverse=True)
        best = rows[order[0]][score]
        chosen = [i for i in order if rows[i][score] >= cut * best][:top]
    tp = sum(int(inter[i]) for i in chosen)
    area = sum(rows[i]["area"] for i in chosen)
    union = gt_area + area - tp
    return 1.0 if union == 0 else tp / union


def score_grid(cache: Path) -> pd.DataFrame:
    """Return one row per (image, configuration) with IoU."""
    with np.load(cache) as archive:  # load once: npz members decompress on every access
        data = {k: archive[k] for k in archive.files}
    data["response"] = data["response"].astype(np.float32)
    base = load_config(ROOT / "configs/pipeline_d.yaml")["v2"]
    records = []
    rois = {m: [convex_cell_roi(img, m) for img in data["image"]] for m in MARGINS}
    for margin, high, low, min_area in itertools.product(MARGINS, HIGHS, LOWS, MIN_AREAS):
        cfg = {**base, "high": high, "low_ratio": low, "min_area": min_area}
        front = f"m{margin}_h{high}_l{low}_a{min_area}"
        for idx, image_id in enumerate(data["ids"]):
            response = data["response"][idx]
            gt = data["gt"][idx].astype(bool)
            mask = refine_c_mask(response, rois[margin][idx], cfg)
            labels, rows = _labelled_table(mask, response)
            inter = np.bincount(labels[gt], minlength=len(rows) + 1)[1:]
            for rule in RANKINGS:
                records.append({"image_id": image_id, "front": front,
                                "rank": f"{rule[0]}_k{rule[1]}_r{rule[2]}",
                                "iou": ranking_iou(rows, inter, int(gt.sum()), rule)})
        print("front done", front, flush=True)
    frame = pd.DataFrame(records)
    frame["config"] = frame["front"] + "|" + frame["rank"]
    return frame


def grouped_cv(frame: pd.DataFrame, groups: pd.Series, folds: int = 5,
               seed: int = 20261210) -> tuple[pd.DataFrame, list]:
    """Outer grouped CV of the 'pick best mean IoU' selection rule."""
    wide = frame.pivot(index="image_id", columns="config", values="iou")
    g = groups.reindex(wide.index)
    unique = np.array(sorted(g.unique()))
    np.random.default_rng(seed).shuffle(unique)
    fold_of = {grp: i % folds for i, grp in enumerate(unique)}
    fold = g.map(fold_of).to_numpy()
    out = []
    picks = []
    for k in range(folds):
        train, test = wide[fold != k], wide[fold == k]
        best = train.mean().idxmax()
        picks.append(best)
        out.append({"fold": k, "selected": best, "n_test": len(test),
                    "inner_iou": train[best].mean(), "outer_iou": test[best].mean(),
                    "outer_iou_D": test[D_CONFIG].mean()})
    return pd.DataFrame(out), picks


D_CONFIG = "m5_h0.22_l1.0_a40|none_k0_r0.0"


def main() -> None:
    """Run the grid, grouped CV, and write evidence CSV/JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", default="experiments/m04_improve/results")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    frame = score_grid(Path(args.cache))
    frame.to_csv(out / "tuning_grid_per_image.csv.gz", index=False)
    summary = frame.groupby("config")["iou"].agg(["mean", "std", "median"]).reset_index()
    summary["zero_iou"] = frame.groupby("config")["iou"].apply(
        lambda x: int((x == 0).sum())).to_numpy()
    summary.sort_values("mean", ascending=False).to_csv(out / "tuning_grid_summary.csv",
                                                        index=False)
    manifest = pd.read_csv(ROOT / "experiments/v2/development_tuning_manifest.csv")
    groups = manifest.set_index("image_id")["group_id"]
    cv, _ = grouped_cv(frame, groups)
    cv.to_csv(out / "grouped_cv.csv", index=False)
    best = summary.sort_values("mean", ascending=False).iloc[0]
    report = {"configs": int(summary.shape[0]), "images": int(frame.image_id.nunique()),
              "D_reproduced_tuning_iou": float(summary.set_index("config").loc[D_CONFIG,
                                                                                 "mean"]),
              "best_config_full_tuning": best["config"], "best_tuning_iou": best["mean"],
              "cv_outer_mean": float(cv.outer_iou.mean()),
              "cv_outer_mean_D": float(cv.outer_iou_D.mean()),
              "cv_selected": cv.selected.tolist()}
    (out / "study_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
