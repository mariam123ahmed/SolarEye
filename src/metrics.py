"""Metrics module: MSE, PSNR, IoU and count error.

All functions are written so that they accept integer or float arrays of
matching shape.  They are tested on small hand-worked examples in
``tests/test_metrics.py`` so that the formulas used throughout the project are
verified once, here, instead of in every notebook.

Standard formulas used everywhere:
    MSE  = mean((a - b)^2)
    PSNR = 10 * log10(255^2 / MSE)        (for 8-bit images)
    IoU  = |A ∩ B| / |A ∪ B|
"""
from __future__ import annotations

import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error between two equally shaped arrays."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in decibels for 8-bit images.

    Returns ``inf`` when the images are identical (MSE == 0).
    """
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return 10.0 * np.log10((data_range ** 2) / m)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-Union of two binary masks.

    Both inputs are interpreted as boolean (any non-zero value is True).  When
    the union is empty (both masks are blank) we return 1.0, which is the
    standard convention for a correctly predicted empty mask.
    """
    if a.shape != b.shape:
        raise ValueError("Mask shapes must match")
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def count_error(pred_count: int, true_count: int) -> int:
    """Absolute count error for counting tasks."""
    return int(abs(pred_count - true_count))


def precision_recall_f1(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """Per-image precision, recall and F1 for binary masks.

    Useful for the failure analysis where IoU alone hides the kind of error
    (false positives vs false negatives).
    """
    if pred.shape != gt.shape:
        raise ValueError("Mask shapes must match")
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() and not gt.any():
        return 1.0, 1.0, 1.0
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(f1)


def summarise(values: list[float]) -> dict:
    """Return mean, std, min, max for a list of per-image scores."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }
