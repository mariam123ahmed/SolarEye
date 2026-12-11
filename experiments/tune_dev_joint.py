"""Targeted joint Dev calibration for Pipelines A, B, and C (N=60 Dev only)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_m3_m4_experiments import _eval_cfg_subset, _load_dev_subset

RESULTS_DIR = ROOT / "experiments" / "results"


def main() -> None:
    """Compare clean Pipeline A/B/C refinements on N=60 Dev subset only."""
    s60 = _load_dev_subset(60)
    rows = []

    # Pipeline A candidates
    pa_base = {
        "run_id": "EXP-M3-PA",
        "milestone": "M3",
        "pipeline": "pipeline_a",
        "random_seed": 42,
        "dark_defects": True,
        "mask_values": [0, 1],
        "border_mode": "reflect",
        "dataset": {"manifest": "data/splits/dev_manifest.csv", "grayscale": True, "target_size": None},
        "noise": {"type": "clean", "params": {}},
        "enhancement": {"method": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]},
        "segmentation": {"method": "otsu_numpy", "threshold": 127},
        "morphology": {"enabled": False},
    }
    for name, enh in [
        ("PA_clahe_otsu", {"method": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]}),
        ("PA_contrast_otsu", {"method": "contrast_stretch", "low_pct": 2.0, "high_pct": 98.0}),
        ("PA_flatten_clahe_otsu", {"method": "flatten_clahe", "illum_sigma": 35.0, "clip_limit": 2.0, "tile_grid_size": [8, 8]}),
    ]:
        c = copy.deepcopy(pa_base)
        c["enhancement"] = enh
        m = _eval_cfg_subset(c, s60)
        rows.append({"candidate": name, "cfg": c, **m})

    # Pipeline B candidates
    pb_base = {
        "run_id": "EXP-M3-PB",
        "milestone": "M3",
        "pipeline": "pipeline_b",
        "random_seed": 42,
        "dark_defects": True,
        "mask_values": [0, 1],
        "border_mode": "reflect",
        "dataset": {"manifest": "data/splits/dev_manifest.csv", "grayscale": True, "target_size": None},
        "noise": {"type": "clean", "params": {}},
        "restoration": {"method": "median", "ksize": 3},
        "frequency": {"enabled": True, "method": "busbar_notch", "dc_radius": 8.0, "half_width": 2.5},
        "segmentation": {"method": "adaptive", "block_size": 41, "c_offset": 18.0, "adaptive_type": "gaussian"},
        "morphology": {"enabled": False},
    }
    for name, freq, seg in [
        ("PB_med_adapt", {"enabled": False, "method": "butterworth_lp", "cutoff": 60.0, "order": 2}, {"method": "adaptive", "block_size": 31, "c_offset": 8.0}),
        ("PB_med_notch_adapt", {"enabled": True, "method": "busbar_notch", "dc_radius": 8.0, "half_width": 2.5}, {"method": "adaptive", "block_size": 41, "c_offset": 18.0}),
        ("PB_med_notch_sauvola", {"enabled": True, "method": "busbar_notch", "dc_radius": 8.0, "half_width": 2.5}, {"method": "sauvola", "window_size": 25, "k": 0.2}),
    ]:
        c = copy.deepcopy(pb_base)
        c["frequency"] = freq
        c["segmentation"] = seg
        m = _eval_cfg_subset(c, s60)
        rows.append({"candidate": name, "cfg": c, **m})

    # Pipeline C targeted joint refinement around the min_area=40 winner
    pc_base = {
        "run_id": "EXP-M4-PC",
        "milestone": "M4",
        "pipeline": "pipeline_c",
        "random_seed": 42,
        "dark_defects": True,
        "mask_values": [0, 1],
        "border_mode": "reflect",
        "dataset": {"manifest": "data/splits/dev_manifest.csv", "grayscale": True, "target_size": None},
        "noise": {"type": "clean", "params": {}},
        "restoration": {"method": "median", "ksize": 3},
        "frequency": {"enabled": True, "method": "busbar_notch", "dc_radius": 8.0, "half_width": 2.5},
        "enhancement": {"method": "flatten_clahe", "illum_sigma": 35.0, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
        "roi": {"enabled": True, "border_margin": 13, "keep_top_k": 2},
        "segmentation": {
            "method": "adaptive",
            "block_size": 41,
            "c_offset": 22.0,
            "adaptive_type": "gaussian",
            "suppress_busbars": True,
            "busbar_min_aspect": 8.0,
            "busbar_max_height": 6,
            "busbar_min_length": 40,
        },
        "morphology": {
            "enabled": True,
            "shape": "rect",
            "order": "open_close",
            "open_ksize": 3,
            "close_ksize": 3,
            "fill_holes": True,
            "min_area_px": 40,
            "bridge_ksize": 0,
        },
        "quantification": {
            "connectivity": 8,
            "area_grade_a_max_pct": 0.01,
            "area_grade_b_max_pct": 0.10,
            "count_warning": 3,
        },
    }
    pc_specs = [
        ("PC_adapt_c22_a40", 3, 22.0, 41, 3, 40, "adaptive", 0.2),
        ("PC_adapt_c22_a60", 3, 22.0, 41, 3, 60, "adaptive", 0.2),
        ("PC_adapt_c22_a80", 3, 22.0, 41, 3, 80, "adaptive", 0.2),
        ("PC_adapt_c18_a60", 3, 18.0, 41, 3, 60, "adaptive", 0.2),
        ("PC_adapt_c16_a60", 3, 16.0, 41, 3, 60, "adaptive", 0.2),
        ("PC_adapt_c22_se5_a40", 3, 22.0, 41, 5, 40, "adaptive", 0.2),
        ("PC_sauvola_k02_a40", 3, 22.0, 25, 3, 40, "sauvola", 0.2),
        ("PC_sauvola_k02_a60", 3, 22.0, 25, 3, 60, "sauvola", 0.2),
    ]
    for name, mk, coff, bsz, se, ma, meth, sk in pc_specs:
        c = copy.deepcopy(pc_base)
        c["restoration"]["ksize"] = mk
        c["morphology"]["open_ksize"] = se
        c["morphology"]["close_ksize"] = se
        c["morphology"]["min_area_px"] = ma
        if meth == "adaptive":
            c["segmentation"]["method"] = "adaptive"
            c["segmentation"]["block_size"] = bsz
            c["segmentation"]["c_offset"] = coff
        else:
            c["segmentation"]["method"] = "sauvola"
            c["segmentation"]["window_size"] = bsz
            c["segmentation"]["k"] = sk
        m = _eval_cfg_subset(c, s60)
        rows.append({"candidate": name, "cfg": c, **m})

    summary = [{k: v for k, v in r.items() if k != "cfg"} for r in rows]
    df = pd.DataFrame(summary)
    df.to_csv(RESULTS_DIR / "dev_joint_refinement.csv", index=False)
    print(df.to_string(index=False))

    # Save best A, B, C configs
    best_a = max([r for r in rows if r["candidate"].startswith("PA_")], key=lambda x: x["mean_iou"])
    best_b = max([r for r in rows if r["candidate"].startswith("PB_")], key=lambda x: x["mean_iou"])
    best_c = max([r for r in rows if r["candidate"].startswith("PC_")], key=lambda x: x["mean_iou"])
    (RESULTS_DIR / "best_configs_dev.json").write_text(
        json.dumps(
            {
                "pipeline_a": {"name": best_a["candidate"], "mean_iou": best_a["mean_iou"], "cfg": best_a["cfg"]},
                "pipeline_b": {"name": best_b["candidate"], "mean_iou": best_b["mean_iou"], "cfg": best_b["cfg"]},
                "pipeline_c": {"name": best_c["candidate"], "mean_iou": best_c["mean_iou"], "cfg": best_c["cfg"]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
