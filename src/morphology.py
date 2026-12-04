"""Morphological operations and measurement.

Erosion, dilation, opening and closing are written in NumPy using a sliding
neighbourhood min/max and checked against ``cv2.erode``/``dilate``.  Hole
filling and small-object removal use the standard flood-fill / connected-
component recipes.  The measurement stage labels connected objects and
returns the count, per-object area, bounding boxes and a binary decision
(defect present / pass) based on a minimum defect-area ratio.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .enhancement import _pad_replicate


# --------------------------------------------------------------------------- #
#  Structuring elements
# --------------------------------------------------------------------------- #
def selem(shape: str, size: int) -> np.ndarray:
    """A flat structuring element: 'rect', 'cross', 'ellipse' or 'disk'."""
    if size < 1 or size % 2 == 0:
        raise ValueError("Structuring-element size must be positive and odd")
    if shape == "rect":
        return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    if shape == "cross":
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (size, size))
    if shape == "ellipse":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    if shape == "disk":
        # Circular (disk) SE of given diameter.
        r = size // 2
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        return (x ** 2 + y ** 2 <= r ** 2).astype(np.uint8)
    raise ValueError(f"unknown SE shape {shape!r}")


# --------------------------------------------------------------------------- #
#  Erosion / dilation / opening / closing (NumPy)
# --------------------------------------------------------------------------- #
def _morph_np(mask: np.ndarray, kernel: np.ndarray, op: str) -> np.ndarray:
    """Sliding-window min (erode) or max (dilate) in NumPy.

    The structuring element must be a binary array.  Only the ``True``
    offsets of the kernel are used. Constant neutral borders are 1 for
    erosion and 0 for dilation, matching the OpenCV reference.
    """
    mask = (mask != 0).astype(np.uint8)
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0 or not kernel.any():
        raise ValueError("Expected a nonempty odd-sized structuring element")
    pad_y, pad_x = kh // 2, kw // 2
    pad = ((pad_y, pad_y), (pad_x, pad_x))
    if op == "erode":
        padded = np.pad(mask, pad, mode="constant", constant_values=1)
    else:  # dilate
        padded = np.pad(mask, pad, mode="constant", constant_values=0)
    h, w = mask.shape
    kx, ky = np.where(kernel > 0)
    kx = kx - pad_y
    ky = ky - pad_x
    out = np.full((h, w), 1 if op == "erode" else 0, dtype=np.uint8)
    for dx, dy in zip(kx, ky):
        region = padded[pad_y + dx:pad_y + dx + h, pad_x + dy:pad_x + dy + w]
        if op == "erode":
            out = np.minimum(out, region)
        else:
            out = np.maximum(out, region)
    return out


def erode_np(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return _morph_np(mask, kernel, "erode")


def dilate_np(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return _morph_np(mask, kernel, "dilate")


def opening_np(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Opening = erode then dilate (removes small bright objects)."""
    return dilate_np(erode_np(mask, kernel), kernel)


def closing_np(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Closing = dilate then erode (fills small dark holes)."""
    return erode_np(dilate_np(mask, kernel), kernel)


# --------------------------------------------------------------------------- #
#  OpenCV references
# --------------------------------------------------------------------------- #
def erode_cv(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.erode((mask != 0).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=1)


def dilate_cv(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.dilate((mask != 0).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0)


def opening_cv(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """OpenCV reference composed from erode+dilate so border handling matches."""
    er = cv2.erode((mask != 0).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
    return cv2.dilate(er, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def closing_cv(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """OpenCV reference composed from dilate+erode so border handling matches."""
    dl = cv2.dilate((mask != 0).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.erode(dl, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)


# --------------------------------------------------------------------------- #
#  Hole filling (morphological reconstruction-lite)
# --------------------------------------------------------------------------- #
def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes inside the foreground by flood-filling from the borders."""
    binary = (mask != 0).astype(np.uint8)
    # A one-pixel exterior frame connects every exposed background region.
    exterior = np.pad(1 - binary, 1, constant_values=1)
    cv2.floodFill(exterior, None, (0, 0), 0, flags=4)
    return binary | exterior[1:-1, 1:-1]


def fill_holes_cv(mask: np.ndarray) -> np.ndarray:
    """OpenCV / scipy reference for hole filling (connected-components)."""
    filled = ndi.binary_fill_holes(mask).astype(np.uint8)
    return filled


# --------------------------------------------------------------------------- #
#  Small-object removal
# --------------------------------------------------------------------------- #
def remove_small_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop connected components whose area is below ``min_area`` pixels."""
    mask = (mask != 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8)



# --------------------------------------------------------------------------- #
#  Measurement and the final decision rule
# --------------------------------------------------------------------------- #
def measure(mask: np.ndarray) -> dict:
    """Label connected objects and return their per-object stats.

    Returns a dict with the total count, a list of areas, a list of bounding
    boxes ``(x, y, w, h)`` and the defect-area ratio ``R`` (defect pixels over
    total pixels), expressed as a percentage.
    """
    mask = (mask != 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].tolist()
    boxes = stats[1:, cv2.CC_STAT_LEFT:cv2.CC_STAT_LEFT + 4].tolist()
    total_pix = mask.size
    defect_pix = int(mask.sum())
    R = 100.0 * defect_pix / total_pix
    return {
        "count": int(n - 1),
        "areas": areas,
        "boxes": boxes,
        "defect_ratio_pct": R,
    }


def grade_decision(mask: np.ndarray,
                   grade_a: float = 0.01,
                   grade_b: float = 0.10) -> tuple[str, float]:
    """Apply the manufacturer's A/B/C grading rule from the MSPS paper.

    A: R <= 0.01 %  | B: 0.01 % < R <= 0.10 % | C: R > 0.10 %.  Returns the
    grade letter and the defect-area ratio in percent.
    """
    R = measure(mask)["defect_ratio_pct"]
    if R <= grade_a:
        return "A", R
    if R <= grade_b:
        return "B", R
    return "C", R
