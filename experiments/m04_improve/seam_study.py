"""Seam-suppression study for Pipeline F, development-tuning images only.

Motivation: E's failure analysis showed the dark vertical seam between half-cells
(when the ROI spans it) is the strongest component and wins the ranking. Components
taller than `seam_hfrac` x image height and at most `seam_maxw` px wide are removed
before ranking, mirroring D's horizontal busbar suppression. Grid: 3 x 4 seam
settings x 2 ranking rules on cached D features; 5-fold grouped CV of the selection.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT
from src.classical_v2 import refine_c_mask
from src.component_ranking import rank_components, suppress_vertical_seams
from src.config import load_config

HFRAC = (0.2, 0.3, 0.4)
MAXW = (40, 60, 80, 120)
RANK = ((2, 0.85), (3, 0.85))


def main() -> None:
    """Score the grid per image and cross-validate the pick-best rule."""
    with np.load("/home/claude/cache/tuning.npz") as archive:
        data = {k: archive[k] for k in archive.files}
    base = load_config(ROOT / "configs/pipeline_e.yaml")["v2"]
    rows = []
    for i, image_id in enumerate(data["ids"]):
        response = data["response"][i].astype(np.float32)
        gt = data["gt"][i].astype(bool)
        cand = refine_c_mask(response, data["roi"][i], base)
        for hf in HFRAC:
            for mw in MAXW:
                kept = suppress_vertical_seams(cand, hf, mw)
                for k, rc in RANK:
                    pred = rank_components(kept, response, "max", k, rc).astype(bool)
                    union = (pred | gt).sum()
                    rows.append({"image_id": image_id, "config": f"h{hf}_w{mw}_k{k}_r{rc}",
                                 "iou": (pred & gt).sum() / union if union else 1.0})
    frame = pd.DataFrame(rows)
    out = ROOT / "experiments/m04_improve/results"
    frame.to_csv(out / "seam_study_per_image.csv.gz", index=False)
    summary = frame.groupby("config").iou.agg(
        mean="mean", zero=lambda x: int((x == 0).sum())).sort_values("mean", ascending=False)
    summary.to_csv(out / "seam_study_summary.csv")
    manifest = pd.read_csv(ROOT / "experiments/v2/development_tuning_manifest.csv")
    groups = manifest.set_index("image_id").group_id
    wide = frame.pivot(index="image_id", columns="config", values="iou")
    g = groups.reindex(wide.index)
    uniq = np.array(sorted(g.unique()))
    np.random.default_rng(20261210).shuffle(uniq)
    fold = g.map({u: i % 5 for i, u in enumerate(uniq)}).to_numpy()
    cv = []
    for k in range(5):
        best = wide[fold != k].mean().idxmax()
        cv.append({"fold": k, "selected": best, "outer_iou": wide[fold == k][best].mean()})
    report = {"best_full_tuning": summary.index[0], "best_mean": summary.iloc[0]["mean"],
              "cv_outer_mean": float(np.mean([c["outer_iou"] for c in cv])), "folds": cv}
    (out / "seam_study_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(summary.head(8).to_string())
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
