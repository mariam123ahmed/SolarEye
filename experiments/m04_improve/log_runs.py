"""Append M04 runs to experiments/experiment_log.csv (idempotent by run_id prefix M04-).

Every row points at the evidence file it summarises. Author is the operator, not a
claim of student authorship.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from experiments.v2_prepare import ROOT

RES = ROOT / "experiments/m04_improve"
OP = "AI-assisted execution for team review"


def main() -> None:
    """Build rows from evidence files and rewrite the log without old M04 rows."""
    log_path = ROOT / "experiments/experiment_log.csv"
    log = pd.read_csv(log_path)
    log = log[~log.run_id.astype(str).str.startswith("M04-")]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []

    def add(run, pipe, stage, method, params, seed, split, metric, value, extra, cfg, note):
        """Append one log row in the shared experiment-log schema."""
        rows.append({"run_id": run, "date": now, "author": OP, "pipeline": pipe,
                     "stage": stage, "method": method, "parameters": json.dumps(params),
                     "random_seed": seed, "processing_time_s": "", "dataset_split": split,
                     "metric_name": metric, "metric_value": value,
                     "secondary_metrics": json.dumps(extra), "config_file": cfg,
                     "git_commit": "see release tag", "notes": note})

    study = json.loads((RES / "results/study_report.json").read_text())
    add("M04-E-study", "pipeline_e", "component_ranking", "grid+grouped_cv",
        {"configs": study["configs"]}, 20261210, "development_tuning", "cv_outer_mean_iou",
        study["cv_outer_mean"], {"D_same_folds": study["cv_outer_mean_D"]},
        "configs/pipeline_e.yaml", "experiments/m04_improve/results/study_report.json")
    seam = json.loads((RES / "results/seam_study_report.json").read_text())
    add("M04-F-study", "pipeline_f", "seam_suppression", "grid+grouped_cv",
        {"best": seam["best_full_tuning"]}, 20261210, "development_tuning",
        "cv_outer_mean_iou", seam["cv_outer_mean"], {}, "configs/pipeline_f.yaml",
        "experiments/m04_improve/results/seam_study_report.json")
    for protocol, split in [("development_validation", "development_validation"),
                            ("official_test", "official_test")]:
        table = pd.read_csv(RES / f"comparison_{protocol}.csv")
        for rec in table.to_dict("records"):
            add(f"M04-eval-{split}-{rec['pipeline']}", rec["pipeline"], "evaluation",
                "frozen", {}, 42, split, "mean_iou", rec["mean_iou"],
                {k: rec[k] for k in ("pooled_iou", "mean_dice", "mean_precision",
                                     "mean_recall", "zero_iou_images", "std_iou")},
                f"configs/{rec['pipeline']}.yaml", f"comparison_{protocol}.csv")
    for pipe in ("pipeline_d", "pipeline_f"):
        trials = pd.read_csv(RES / f"robustness/{pipe}_trials.csv")
        for rec in trials.to_dict("records"):
            add(f"M04-rob-{pipe}-{rec['noise']}-{rec['level']}-{rec['seed']}", pipe,
                "robustness", rec["noise"], {"level": rec["level"]}, rec["seed"],
                "development_validation", "mean_iou", rec["mean_iou"], {"n_images": 276},
                f"configs/{pipe}.yaml", "robustness/" + f"{pipe}_trials.csv")
    for rec in pd.read_csv(RES / "resolution/resolution_quantization_f.csv").to_dict(
            "records"):
        add(f"M04-res-{rec['study']}-{rec['setting']}", "pipeline_f",
            "resolution_quantization", rec["study"], {"setting": rec["setting"]}, 42,
            "development_tuning", "mean_iou", rec["mean_iou"], {"n_images": 120},
            "configs/pipeline_f.yaml", "resolution/resolution_quantization_f.csv")
    bench = json.loads((RES / "benchmark/benchmark.json").read_text())
    for mode, val in bench["speedup_median"].items():
        add(f"M04-bonus-speed-{mode}", "pipeline_f", "runtime", mode, {}, "", "val+test",
            "median_speedup", val, bench["equivalence_vs_reference"][mode],
            "configs/pipeline_f.yaml", "benchmark/benchmark.json")
    comp = json.loads((RES / "compression/summary.json").read_text())
    for codec, val in comp["pooled_ratio_vs_uint8"].items():
        add(f"M04-bonus-compress-{codec}", "pipeline_f", "compression", codec, {}, "",
            "development_validation", "pooled_ratio_vs_uint8", val,
            {"bit_exact": comp["all_bit_exact"]}, "configs/pipeline_f.yaml",
            "compression/summary.json")
    for rec in pd.read_csv(RES / "elpv/summary.csv").to_dict("records"):
        add(f"M04-bonus-elpv-{rec['pipeline']}-{rec['cells']}", rec["pipeline"],
            "external_transfer", "area_fraction_score", {"cells": rec["cells"]}, 42,
            "elpv_external", "roc_auc", rec["roc_auc"],
            {"ci95": [rec["ci95_low"], rec["ci95_high"]], "n": rec["n"]},
            f"configs/{rec['pipeline']}.yaml", "elpv/summary.csv")
    out = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(log_path, index=False)
    print(len(rows), "M04 rows; log now", len(out), "rows")


if __name__ == "__main__":
    main()
