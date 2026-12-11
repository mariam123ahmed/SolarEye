"""Report figures for M04 (all from committed evidence plus a few development images).

fig_samples        development images with ground-truth outlines
fig_analysis       histogram of a typical and a difficult image, centred log spectrum
                   before and after the busbar notch
fig_resolution     task visibility under reduced resolution and gray levels
fig_stages_f       every Pipeline F stage on one development-validation image
fig_results        mean IoU (validation and test) for all pipelines with 95% CIs
fig_size           mean IoU by ground-truth defect size (test)
fig_robustness     D and F under Gaussian and salt-and-pepper noise (mean +/- SD)
Only development images are displayed; test images appear only in failure figures.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.v2_prepare import ROOT, read_pairs  # noqa: E402
from src.config import load_config  # noqa: E402
from src.frequency import compute_fft_spectrum  # noqa: E402
from src.pipeline import run_single_image  # noqa: E402

OUT = ROOT / "experiments/m04_improve/figures"
RES = ROOT / "experiments/m04_improve"
LABELS = {"baseline_0": "B0 fixed 127", "baseline_1": "B1 Otsu+open", "pipeline_a": "A",
          "pipeline_b": "B", "pipeline_c": "C", "pipeline_d": "D", "pipeline_e": "E",
          "pipeline_f": "F (final)"}


def save(fig, name: str) -> None:
    """Write a PNG at 150 dpi and close the figure."""
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def dev_images(data_root: str, n: int) -> list:
    """First n development-tuning pairs, sorted by ground-truth size for variety."""
    frame = pd.read_csv(ROOT / "experiments/v2/development_tuning_manifest.csv")
    frame = frame.sort_values("gt_pixels").iloc[np.linspace(0, len(frame) - 1, n).astype(int)]
    return [(row["image_id"], img, gt) for row, img, gt in read_pairs(frame, data_root)]


def fig_samples(pairs: list) -> None:
    """Grid of development images with red ground-truth outlines."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (name, img, gt) in zip(axes.flat, pairs):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.contour(gt, levels=[.5], colors=["red"], linewidths=.8)
        ax.set_title(f"{name.split('/')[-1][:22]}\nGT {int(gt.sum())} px", fontsize=7)
        ax.axis("off")
    save(fig, "fig_samples")


def fig_analysis(pairs: list) -> None:
    """Histograms of two images and the spectrum before/after the notch."""
    cfg = load_config(ROOT / "configs/pipeline_f.yaml")
    typical, difficult = pairs[3][1], pairs[0][1]
    out = run_single_image(typical, cfg)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for img, label in [(typical, "typical"), (difficult, "difficult (faint, small)")]:
        axes[0].plot(np.bincount(img.ravel(), minlength=256), label=label)
    axes[0].set_title("Gray-level histograms")
    axes[0].set_xlabel("gray level")
    axes[0].legend(fontsize=7)
    axes[1].imshow(typical, cmap="gray")
    axes[1].set_title("Typical development image")
    for ax, img, title in [(axes[2], typical, "Centred log |F| before notch"),
                           (axes[3], out["stages"]["03_frequency"], "After busbar notch")]:
        ax.imshow(compute_fft_spectrum(img)[1], cmap="magma")
        ax.set_title(title)
    for ax in axes[1:]:
        ax.axis("off")
    save(fig, "fig_analysis")


def fig_resolution(pairs: list) -> None:
    """Same crop at reduced spatial resolution and gray levels."""
    img, gt = pairs[5][1], pairs[5][2]
    ys, xs = np.nonzero(gt)
    cy, cx = int(ys.mean()), int(xs.mean())
    crop = img[max(cy - 60, 0):cy + 60, max(cx - 60, 0):cx + 60]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, f in zip(axes[0], (1, 2, 4, 8)):
        small = cv2.resize(crop, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.resize(small, crop.shape[::-1], interpolation=cv2.INTER_NEAREST),
                  cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"1/{f} resolution")
        ax.axis("off")
    for ax, bits in zip(axes[1], (8, 4, 3, 2)):
        step = 256 // (2 ** bits)
        ax.imshow((crop // step) * step, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{2 ** bits} gray levels")
        ax.axis("off")
    save(fig, "fig_resolution")


def fig_stages(data_root: str) -> None:
    """All Pipeline F stages on one development-validation image."""
    frame = pd.read_csv(ROOT / "experiments/v2/development_validation_manifest.csv")
    row, img, gt = next(read_pairs(frame.iloc[[10]], data_root))
    out = run_single_image(img, load_config(ROOT / "configs/pipeline_f.yaml"))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (key, stage) in zip(axes.flat, out["stages"].items()):
        ax.imshow(stage, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{key}  ({stage.dtype})", fontsize=8)
        ax.axis("off")
    axes.flat[-1].imshow(img, cmap="gray")
    axes.flat[-1].contour(gt, levels=[.5], colors=["lime"], linewidths=.8)
    axes.flat[-1].contour(out["mask"], levels=[.5], colors=["red"], linewidths=.8)
    axes.flat[-1].set_title("GT (green) vs F (red)", fontsize=8)
    save(fig, "fig_stages_f")


def fig_results() -> None:
    """Bar chart of mean IoU with bootstrap 95% CIs, validation and test."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (protocol, files) in zip(axes, [
            ("development_validation (276)", ["experiments/v2/verify_val_base",
             "experiments/v2/verify_val_cd", "experiments/m04_improve/validation_e",
             "experiments/m04_improve/validation_f"]),
            ("official test (503)", ["experiments/m04_improve/official_test_rest",
             "experiments/m04_improve/official_test_ce",
             "experiments/m04_improve/official_test_f"])]):
        frame = pd.concat([pd.read_csv(ROOT / f / "all_per_image.csv") for f in files])
        names = [k for k in LABELS if k in set(frame.pipeline)]
        means, err = [], []
        for name in names:
            x = frame[frame.pipeline == name].iou.to_numpy()
            boots = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
            means.append(x.mean())
            err.append([x.mean() - np.quantile(boots, .025),
                        np.quantile(boots, .975) - x.mean()])
        bars = ax.bar([LABELS[n] for n in names], means, yerr=np.array(err).T,
                      color=["#9aa5b1"] * (len(names) - 1) + ["#1f6f8b"], capsize=3)
        ax.bar_label(bars, labels=[f"{m:.1%}" for m in means], fontsize=7, padding=6)
        ax.set_title(protocol)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    axes[0].set_ylabel("mean per-image IoU")
    save(fig, "fig_results")


def fig_size() -> None:
    """Mean IoU by defect size bin on the test split."""
    table = pd.read_csv(RES / "by_defect_size_official_test.csv", index_col=0)
    cols = [c for c in table.columns if c.endswith("_mean")]
    ax = table[cols].rename(columns=lambda c: LABELS[c[:-5]]).plot.bar(figsize=(8, 3.6))
    ax.set_ylabel("mean IoU")
    ax.set_xlabel("ground-truth defect area")
    ax.tick_params(axis="x", rotation=0)
    save(ax.figure, "fig_size")


def fig_robustness() -> None:
    """Mean +/- SD over three seeds per noise level for D and F."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for pipe, color in [("pipeline_d", "#9aa5b1"), ("pipeline_f", "#1f6f8b")]:
        path = RES / f"robustness/{pipe}_summary.csv"
        if not path.exists():
            continue
        s = pd.read_csv(path)
        clean = float(s[s.noise == "clean"]["mean"].iloc[0])
        for ax, noise in zip(axes, ("gaussian", "salt_pepper")):
            sub = s[s.noise == noise]
            ax.errorbar([0, *sub.level], [clean, *sub["mean"]], yerr=[0, *sub["std"]],
                        marker="o", capsize=3, color=color, label=LABELS[pipe])
            ax.set_title(f"{noise} noise")
            ax.set_xlabel("sigma" if noise == "gaussian" else "density")
    axes[0].set_ylabel("mean IoU (276 validation images)")
    axes[0].legend()
    save(fig, "fig_robustness")


def main() -> None:
    """Build every figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = dev_images(args.data_root, 8)
    fig_samples(pairs)
    fig_analysis(pairs)
    fig_resolution(pairs)
    fig_stages(args.data_root)
    fig_results()
    fig_size()
    fig_robustness()
    print(json.dumps(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
