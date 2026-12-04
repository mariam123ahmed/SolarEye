"""Frozen Milestone 4 Test Suite, Dev Full Check, Robustness, Failure & Compression."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compression import decode_huffman_rle, measure_mask_compression
from src.config import get_project_root, load_config
from src.data import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    load_image_mask_pair,
)
from src.evaluate import evaluate_manifest, log_experiment, run_failure_analysis
from src.metrics import compute_dice, compute_iou, compute_psnr
from src.pipeline import run_single_image

RESULTS_DIR = get_project_root() / "experiments" / "results"
FIGURES_DIR = get_project_root() / "experiments" / "figures"
DEV_MANIFEST = get_project_root() / "data" / "splits" / "dev_manifest.csv"
TEST_MANIFEST = get_project_root() / "data" / "splits" / "test_manifest.csv"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_frozen_configs() -> dict:
    """Freeze and hash YAML configs before touching test_manifest.csv."""
    cfg_names = [
        "baseline_0.yaml",
        "baseline_1.yaml",
        "pipeline_a.yaml",
        "pipeline_b.yaml",
        "pipeline_c.yaml",
    ]
    frozen = {
        "frozen_before_test_evaluation": True,
        "calibration_split": "data/splits/dev_manifest.csv",
        "test_split": "data/splits/test_manifest.csv",
        "configs": {},
    }
    for name in cfg_names:
        p = get_project_root() / "configs" / name
        frozen["configs"][name] = {
            "sha256": _sha256_file(p),
            "parsed": load_config(p),
        }
    out_p = get_project_root() / "configs" / "frozen_manifest.json"
    if out_p.exists():
        existing = json.loads(out_p.read_text(encoding="utf-8"))
        for name in cfg_names:
            if existing["configs"][name]["sha256"] != frozen["configs"][name]["sha256"]:
                raise ValueError(f"Frozen config changed: {name}")
        return existing
    out_p.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    return frozen


def run_robustness_experiment(cfg_c: dict, cfg_b: dict) -> pd.DataFrame:
    """3 noise levels x 3 seeds on 30 deterministic Test samples (mean +/- std)."""
    df = pd.read_csv(TEST_MANIFEST)
    indices = np.linspace(0, len(df) - 1, 30, dtype=int)
    samples = []
    for idx in indices:
        row = df.iloc[int(idx)]
        img, gt = load_image_mask_pair(
            get_project_root() / row["image_path"],
            get_project_root() / row["mask_path"],
            grayscale=True,
        )
        samples.append((img, gt))

    seeds = [42, 101, 202]
    degradations = [
        ("clean", 0.0),
        ("gaussian", 10.0),
        ("gaussian", 20.0),
        ("gaussian", 30.0),
        ("salt_pepper", 0.01),
        ("salt_pepper", 0.03),
        ("salt_pepper", 0.05),
    ]

    rows = []
    for pname, cfg in [("pipeline_b", cfg_b), ("pipeline_c", cfg_c)]:
        for dtype, level in degradations:
            seed_ious, seed_dices, seed_psnrs = [], [], []
            for seed in seeds:
                ious, dices, psnrs = [], [], []
                for idx, (clean, gt) in enumerate(samples):
                    s = seed + idx
                    if dtype == "clean":
                        inp = clean
                    elif dtype == "gaussian":
                        inp = add_gaussian_noise(clean, sigma=level, seed=s)
                    else:
                        inp = add_salt_pepper_noise(clean, density=level, seed=s)
                    res = run_single_image(inp, cfg)
                    pred = res["mask"]
                    rest_stage = res["stages"].get("02_restored", inp)
                    ious.append(compute_iou(gt, pred))
                    dices.append(compute_dice(gt, pred))
                    if dtype != "clean":
                        psnrs.append(compute_psnr(clean, rest_stage))
                seed_ious.append(float(np.mean(ious)))
                seed_dices.append(float(np.mean(dices)))
                seed_psnrs.append(float(np.mean(psnrs)) if psnrs else float("inf"))

            row_rec = {
                "pipeline": pname,
                "noise_type": dtype,
                "level": level,
                "mean_iou": float(np.mean(seed_ious)),
                "std_iou_across_seeds": float(np.std(seed_ious, ddof=0)),
                "mean_dice": float(np.mean(seed_dices)),
                "std_dice_across_seeds": float(np.std(seed_dices, ddof=0)),
                "mean_restored_psnr_db": float(np.mean(seed_psnrs))
                if dtype != "clean"
                else float("inf"),
                "seeds": str(seeds),
                "n_images": len(samples),
            }
            rows.append(row_rec)

    df_rob = pd.DataFrame(rows)
    df_rob.to_csv(RESULTS_DIR / "m4_robustness_study.csv", index=False)

    # Save Robustness Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for i, (ntype, xlabel, title) in enumerate(
        [
            ("gaussian", "Gaussian sigma", "Robustness Under Gaussian Noise"),
            ("salt_pepper", "Salt-and-Pepper Density", "Robustness Under S&P Noise"),
        ]
    ):
        for pname, col in [("pipeline_c", "navy"), ("pipeline_b", "darkorange")]:
            sub = df_rob[(df_rob["pipeline"] == pname) & (df_rob["noise_type"] == ntype)]
            clean_row = df_rob[
                (df_rob["pipeline"] == pname) & (df_rob["noise_type"] == "clean")
            ]
            xs = [0.0] + sub["level"].tolist()
            ys = [float(clean_row["mean_iou"].iloc[0])] + sub["mean_iou"].tolist()
            es = [0.0] + sub["std_iou_across_seeds"].tolist()
            axes[i].errorbar(xs, ys, yerr=es, marker="o", lw=2, capsize=4, label=pname, color=col)
        axes[i].set_xlabel(xlabel)
        axes[i].set_ylabel("Mean IoU (mean +/- std across 3 seeds)")
        axes[i].set_title(title)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m4_robustness_curves.png", dpi=150)
    plt.close(fig)

    log_experiment(
        {
            "run_id": "EXP-M4-ROBUSTNESS-C",
            "author": "Mariam & Fatma",
            "pipeline": "pipeline_c",
            "stage": "robustness_3x3",
            "method": "gaussian_and_sp_3levels_3seeds",
            "parameters": {"seeds": seeds, "n_images": 30},
            "random_seed": 42,
            "processing_time_s": 0.0,
            "dataset_split": "test_subset_30",
            "metric_name": "mean_iou_sp05",
            "metric_value": round(
                float(
                    df_rob[
                        (df_rob["pipeline"] == "pipeline_c")
                        & (df_rob["noise_type"] == "salt_pepper")
                        & (df_rob["level"] == 0.05)
                    ]["mean_iou"].iloc[0]
                ),
                6,
            ),
            "secondary_metrics": {
                "gauss_30_iou": round(
                    float(
                        df_rob[
                            (df_rob["pipeline"] == "pipeline_c")
                            & (df_rob["noise_type"] == "gaussian")
                            & (df_rob["level"] == 30.0)
                        ]["mean_iou"].iloc[0]
                    ),
                    6,
                )
            },
            "config_file": "configs/pipeline_c.yaml",
            "notes": "3 noise levels x 3 seeds robustness on 30 held-out test images",
        }
    )
    return df_rob


def run_compression_benchmark(per_image_csv: Path) -> pd.DataFrame:
    """Bonus RLE & Huffman-RLE lossless mask compression on 100 test masks."""
    df = pd.read_csv(per_image_csv).iloc[:100]
    cfg_c = load_config(get_project_root() / "configs" / "pipeline_c.yaml")
    rows = []
    for row in df.to_dict(orient="records"):
        img, gt = load_image_mask_pair(
            get_project_root() / row["image_path"],
            get_project_root() / row["mask_path"],
            grayscale=True,
        )
        gt_m = measure_mask_compression(gt)
        pred = run_single_image(img, cfg_c)["mask"]
        pr_m = measure_mask_compression(pred)
        rows.append(
            {
                "image_id": row["image_id"],
                "gt_raw_bytes": gt_m["raw_uint8_bytes"],
                "gt_rle_bytes": gt_m["rle_bytes"],
                "gt_huffman_bytes": gt_m["huffman_rle_bytes"],
                "gt_huffman_ratio": gt_m["huffman_ratio_vs_uint8"],
                "pred_raw_bytes": pr_m["raw_uint8_bytes"],
                "pred_huffman_bytes": pr_m["huffman_rle_bytes"],
                "pred_huffman_ratio": pr_m["huffman_ratio_vs_uint8"],
            }
        )
    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(RESULTS_DIR / "bonus_compression_benchmark.csv", index=False)
    return df_cmp


def main() -> None:
    """Run full Dev check, freeze configs, run Test suite, failure & compression."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Full Dev evaluation (N=1,004) for frozen Pipelines A, B, C
    print("[1/5] Evaluating tuned Pipelines A, B, C on FULL Dev split (1,004 images)...")
    for fname, rid, author in [
        ("pipeline_a.yaml", "EXP-M3-PA", "Fatima & Mariam"),
        ("pipeline_b.yaml", "EXP-M3-PB", "Fatma & Mariam"),
        ("pipeline_c.yaml", "EXP-M4-PC", "Mariam, Fatma, Fatima, Habiba"),
    ]:
        cfg = load_config(get_project_root() / "configs" / fname)
        cfg["run_id"] = rid
        summary = evaluate_manifest(
            DEV_MANIFEST,
            cfg,
            RESULTS_DIR,
            author=author,
            config_file=f"configs/{fname}",
        )
        print(
            f"  DEV {fname}: IoU={summary['mean_iou']:.6f} "
            f"Dice={summary['mean_dice']:.6f} time={summary['total_runtime_s']:.2f}s"
        )

    # 2. Freeze configurations BEFORE held-out Test evaluation
    print("[2/5] Snapshotting frozen configs into configs/frozen_manifest.json...")
    snapshot_frozen_configs()

    # 3. Single Frozen Evaluation on ALL 503 Held-Out Test Images
    print("[3/5] Running ONE frozen evaluation on ALL 503 held-out Test images...")
    test_summaries = []
    t_all_test0 = time.perf_counter()
    for fname, rid, author in [
        ("baseline_0.yaml", "EXP-M4-TEST-B0", "Mariam & Habiba"),
        ("baseline_1.yaml", "EXP-M4-TEST-B1", "Mariam & Habiba"),
        ("pipeline_a.yaml", "EXP-M4-TEST-PA", "Fatima & Mariam"),
        ("pipeline_b.yaml", "EXP-M4-TEST-PB", "Fatma & Mariam"),
        ("pipeline_c.yaml", "EXP-M4-TEST-PC", "Mariam, Fatma, Fatima, Habiba"),
    ]:
        cfg = load_config(get_project_root() / "configs" / fname)
        cfg["run_id"] = rid
        summary = evaluate_manifest(
            TEST_MANIFEST,
            cfg,
            RESULTS_DIR,
            author=author,
            config_file=f"configs/{fname}",
        )
        test_summaries.append(summary)
        print(
            f"  TEST {summary['pipeline']}: IoU={summary['mean_iou']:.6f} "
            f"(std={summary['std_iou']:.6f}, min={summary['min_iou']:.6f}, "
            f"max={summary['max_iou']:.6f}) "
            f"Dice={summary['mean_dice']:.6f} P={summary['mean_precision']:.4f} "
            f"R={summary['mean_recall']:.4f} Acc={summary['mean_pixel_accuracy']:.4f} "
            f"time={summary['total_runtime_s']:.2f}s"
        )
    all_test_wall_s = float(time.perf_counter() - t_all_test0)
    pd.DataFrame(test_summaries).to_csv(RESULTS_DIR / "frozen_test_summary.csv", index=False)
    (RESULTS_DIR / "frozen_test_summary.json").write_text(
        json.dumps(
            {
                "total_wall_clock_s": all_test_wall_s,
                "pipelines": test_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save Test Comparison Bar Chart (IoU, Dice, Runtime)
    df_ts = pd.DataFrame(test_summaries)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(df_ts["pipeline"], df_ts["mean_iou"], color="navy")
    axes[0].set_title("Held-Out Test Mean IoU (N=503)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(df_ts["pipeline"], df_ts["mean_dice"], color="teal")
    axes[1].set_title("Held-Out Test Mean Dice (N=503)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[2].bar(df_ts["pipeline"], df_ts["total_runtime_s"], color="slategray")
    axes[2].set_title("CPU Total Runtime on 503 Test Images (s)")
    axes[2].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m4_test_pipeline_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Robustness (3x3) + Failure Analysis (>=20 worst cases) + Diagnostic Fix
    print("[4/5] Running Robustness (3 levels x 3 seeds) and >=20-case Failure Analysis...")
    cfg_c = load_config(get_project_root() / "configs" / "pipeline_c.yaml")
    cfg_b = load_config(get_project_root() / "configs" / "pipeline_b.yaml")
    run_robustness_experiment(cfg_c, cfg_b)

    pc_test_csv = RESULTS_DIR / "pipeline_c_test_per_image.csv"
    findings = run_failure_analysis(
        pc_test_csv, cfg_c, RESULTS_DIR / "failure_analysis", top_k=20
    )
    df_fail = pd.DataFrame(findings)
    print("Failure category distribution (top-20 worst Test cases):")
    print(df_fail["failure_category"].value_counts().to_string())

    # Plot failure category bar chart
    counts = df_fail["failure_category"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(counts.index, counts.values, color="crimson")
    ax.set_xlabel("Count Among Worst 20 Held-Out Test Cases")
    ax.set_title("Pipeline C Test Failure Taxonomy (Top-20 Worst IoU Cases)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "m4_failure_taxonomy.png", dpi=150)
    plt.close(fig)

    # Diagnostic Proposed Fix on the 20 worst failure cases ONLY (clearly separate!)
    diag_cfg = copy.deepcopy(cfg_c)
    diag_cfg["segmentation"]["method"] = "adaptive"
    diag_cfg["segmentation"]["block_size"] = 31
    diag_cfg["segmentation"]["c_offset"] = 14.0
    diag_cfg["morphology"]["min_area_px"] = 20
    diag_rows = []
    for row in findings:
        df_sub = pd.read_csv(pc_test_csv)
        match = df_sub[df_sub["image_id"] == row["image_id"]].iloc[0]
        img, gt = load_image_mask_pair(
            get_project_root() / match["image_path"],
            get_project_root() / match["mask_path"],
            grayscale=True,
        )
        new_pred = run_single_image(img, diag_cfg)["mask"]
        diag_rows.append(
            {
                "image_id": row["image_id"],
                "frozen_iou": row["iou"],
                "proposed_fix_iou": compute_iou(gt, new_pred),
            }
        )
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(RESULTS_DIR / "failure_analysis" / "diagnostic_fix_top20.csv", index=False)
    print(
        f"Diagnostic Fix on Top-20 Worst (SEPARATE FROM FROZEN): "
        f"mean IoU {df_diag['frozen_iou'].mean():.6f} -> {df_diag['proposed_fix_iou'].mean():.6f}"
    )

    # 5. Bonus RLE + Huffman Mask Compression on 100 Test masks
    print("[5/5] Running Bonus Lossless Mask Compression Benchmark (100 Test masks)...")
    df_cmp = run_compression_benchmark(pc_test_csv)
    print(
        f"Mean GT Huffman Ratio: {df_cmp['gt_huffman_ratio'].mean():.2f}x | "
        f"Mean Pred Huffman Ratio: {df_cmp['pred_huffman_ratio'].mean():.2f}x"
    )
    print("ALL M4 FROZEN EVALUATIONS COMPLETE.")


if __name__ == "__main__":
    main()
