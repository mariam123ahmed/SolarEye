"""Restoration: noise models and order-statistic / mean-type filters.

The noise generators live in :mod:`src.data`; this module owns the filters used
to remove them.  Mean-type filters (arithmetic mean, geometric mean) and
order-statistic filters (median, max, min, midpoint, alpha-trimmed) are all
implemented in NumPy and checked against their OpenCV / scikit-image
counterparts where one exists.  PSNR is the metric used everywhere here and is
imported from :mod:`src.metrics`.
"""
from __future__ import annotations

import numpy as np

from .enhancement import _pad_replicate
from .metrics import psnr


# --------------------------------------------------------------------------- #
#  Mean-type filters
# --------------------------------------------------------------------------- #
def arithmetic_mean_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Arithmetic mean filter: average of the neighbourhood."""
    pad = ksize // 2
    padded = _pad_replicate(img, pad)
    h, w = img.shape
    acc = np.zeros((h, w), dtype=np.float64)
    for i in range(ksize):
        for j in range(ksize):
            acc += padded[i:i + h, j:j + w]
    acc /= (ksize * ksize)
    return np.clip(acc, 0, 255).astype(np.uint8)


def geometric_mean_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Geometric mean filter: ``prod(neighbour) ** (1/n)``."""
    pad = ksize // 2
    padded = _pad_replicate(img.astype(np.float64) + 1.0, pad)   # +1 to avoid log(0)
    h, w = img.shape
    log_acc = np.zeros((h, w), dtype=np.float64)
    for i in range(ksize):
        for j in range(ksize):
            log_acc += np.log(padded[i:i + h, j:j + w])
    out = np.exp(log_acc / (ksize * ksize)) - 1.0
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  Order-statistic filters
# --------------------------------------------------------------------------- #
def _windows(img: np.ndarray, ksize: int) -> np.ndarray:
    """Return a ``(ksize*ksize, H, W)`` stack of shifted neighbourhoods."""
    pad = ksize // 2
    padded = _pad_replicate(img, pad)
    h, w = img.shape
    stack = np.empty((ksize * ksize, h, w), dtype=img.dtype)
    idx = 0
    for i in range(ksize):
        for j in range(ksize):
            stack[idx] = padded[i:i + h, j:j + w]
            idx += 1
    return stack


def median_filter_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return np.median(_windows(img, ksize), axis=0).astype(img.dtype)


def max_filter_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return np.max(_windows(img, ksize), axis=0).astype(img.dtype)


def min_filter_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return np.min(_windows(img, ksize), axis=0).astype(img.dtype)


def midpoint_filter_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Midpoint filter: ``(max + min) / 2``."""
    s = _windows(img, ksize)
    out = (s.max(axis=0).astype(np.float32) + s.min(axis=0).astype(np.float32)) / 2.0
    return np.clip(out, 0, 255).astype(np.uint8)


def alpha_trimmed_mean_np(img: np.ndarray, ksize: int = 3, d: int = 2) -> np.ndarray:
    """Alpha-trimmed mean: drop ``d/2`` smallest and largest, then average.

    ``d`` must be even and ``0 <= d < ksize*ksize``.
    """
    s = _windows(img.astype(np.float32), ksize)
    s_sorted = np.sort(s, axis=0)
    drop = d // 2
    keep = slice(drop, s_sorted.shape[0] - drop)
    out = s_sorted[keep].mean(axis=0)
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  Convenience: PSNR of a restoration against a clean reference
# --------------------------------------------------------------------------- #
def restoration_psnr(clean: np.ndarray, restored: np.ndarray) -> float:
    """PSNR of ``restored`` against the clean reference ``clean``."""
    return psnr(clean, restored)


# --------------------------------------------------------------------------- #
#  Filter selection helper
# --------------------------------------------------------------------------- #
RESTORATION_FILTERS = {
    "mean": arithmetic_mean_np,
    "geomean": geometric_mean_np,
    "median": median_filter_np,
    "max": max_filter_np,
    "min": min_filter_np,
    "midpoint": midpoint_filter_np,
    "alpha": alpha_trimmed_mean_np,
}


def apply_filter(name: str, img: np.ndarray, ksize: int = 3, d: int = 2) -> np.ndarray:
    """Dispatch by filter name."""
    if name == "alpha":
        return RESTORATION_FILTERS[name](img, ksize, d)
    return RESTORATION_FILTERS[name](img, ksize)
