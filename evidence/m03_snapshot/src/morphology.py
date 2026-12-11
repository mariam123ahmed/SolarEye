"""Binary morphological refinement & defect quantification (M2/M3).

Owner: Habiba (Member 4 — Segmentation, Morphology & Measurement).
All mask inputs and outputs are strictly 2D `np.uint8` in `{0, 1}`.
Implements pure NumPy binary erosion/dilation (`sliding_window_view`),
opening, closing, hole filling, small-component pruning, boundary
extraction, connected-component statistics (including centroids & geometry),
and experimental image-based inspection triage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage


def _validate_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validate 2D binary mask with values strictly in `{0, 1}`."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D mask, got {arr.shape}.")
    vals = set(np.unique(arr).tolist())
    if not vals.issubset({0, 1}):
        raise ValueError(f"Mask values must be in {{0, 1}}, got {vals}.")
    return arr.astype(np.uint8)


def build_structuring_element(
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Construct a binary structuring element (`rect`/`cross`/`ellipse`)."""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"ksize must be an odd integer >= 3, got {ksize}.")
    if shape == "rect":
        return np.ones((ksize, ksize), dtype=bool)
    r = ksize // 2
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    if shape == "cross":
        return (yy == 0) | (xx == 0)
    if shape == "ellipse":
        return ((xx / float(r)) ** 2 + (yy / float(r)) ** 2) <= 1.0
    raise ValueError(
        f"Unsupported structuring element shape '{shape}'. "
        "Choose from 'rect', 'cross', or 'ellipse'."
    )


def _rect_window_sum(padded: np.ndarray, ksize: int) -> np.ndarray:
    """O(HW) pure NumPy 2D box sum over `ksize x ksize` windows."""
    s = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.int32)
    s[1:, 1:] = np.cumsum(
        np.cumsum(padded.astype(np.int32), axis=0), axis=1
    )
    h_out = padded.shape[0] - ksize + 1
    w_out = padded.shape[1] - ksize + 1
    r0 = np.arange(h_out)[:, None]
    c0 = np.arange(w_out)[None, :]
    return (
        s[r0 + ksize, c0 + ksize]
        - s[r0, c0 + ksize]
        - s[r0 + ksize, c0]
        + s[r0, c0]
    )


def binary_erosion_numpy(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Pure NumPy binary erosion on `uint8` `{0, 1}` mask."""
    arr = _validate_binary_mask(mask)
    se = build_structuring_element(ksize=ksize, shape=shape)
    pad = ksize // 2
    padded = np.pad(arr, pad_width=pad, mode="constant", constant_values=1)
    if shape == "rect":
        return (_rect_window_sum(padded, ksize) == (ksize * ksize)).astype(
            np.uint8
        )
    windows = sliding_window_view(padded, (ksize, ksize))
    eroded = np.all(windows[:, :, se] == 1, axis=2)
    return eroded.astype(np.uint8)


def binary_dilation_numpy(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Pure NumPy binary dilation on `uint8` `{0, 1}` mask."""
    arr = _validate_binary_mask(mask)
    se = build_structuring_element(ksize=ksize, shape=shape)
    pad = ksize // 2
    padded = np.pad(arr, pad_width=pad, mode="constant", constant_values=0)
    if shape == "rect":
        return (_rect_window_sum(padded, ksize) > 0).astype(np.uint8)
    windows = sliding_window_view(padded, (ksize, ksize))
    dilated = np.any(windows[:, :, se] == 1, axis=2)
    return dilated.astype(np.uint8)


def erode_binary_numpy(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Contract alias for `binary_erosion_numpy(mask, ksize=ksize)`."""
    return binary_erosion_numpy(mask, ksize=ksize, shape="rect")


def dilate_binary_numpy(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Contract alias for `binary_dilation_numpy(mask, ksize=ksize)`."""
    return binary_dilation_numpy(mask, ksize=ksize, shape="rect")


def morph_opening(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Morphological opening (erosion followed by dilation) -> `uint8 {0, 1}`."""
    eroded = binary_erosion_numpy(mask, ksize=ksize, shape=shape)
    return binary_dilation_numpy(eroded, ksize=ksize, shape=shape)


def morph_closing(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Morphological closing (dilation followed by erosion) -> `uint8 {0, 1}`."""
    dilated = binary_dilation_numpy(mask, ksize=ksize, shape=shape)
    return binary_erosion_numpy(dilated, ksize=ksize, shape=shape)


def morphological_open_close(
    mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Sequential opening (noise removal) + closing (crack bridging)."""
    opened = morph_opening(mask, ksize=open_ksize, shape=shape)
    return morph_closing(opened, ksize=close_ksize, shape=shape)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior background holes enclosed inside foreground regions."""
    arr = _validate_binary_mask(mask)
    return ndimage.binary_fill_holes(arr > 0).astype(np.uint8)


def remove_small_components(
    mask: np.ndarray,
    min_area_px: int = 15,
    connectivity: int = 8,
) -> np.ndarray:
    """Remove connected defect components smaller than `min_area_px`."""
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}.")
    arr = _validate_binary_mask(mask)
    if min_area_px <= 1:
        return arr.copy()
    struct = (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        if connectivity == 4
        else np.ones((3, 3), dtype=np.uint8)
    )
    labeled, n_comp = ndimage.label(arr > 0, structure=struct)
    if n_comp == 0:
        return arr.copy()
    counts = np.bincount(labeled.ravel())
    keep = np.zeros(n_comp + 1, dtype=bool)
    keep[1:] = counts[1:] >= int(min_area_px)
    return keep[labeled].astype(np.uint8)


def connect_broken_cracks(
    mask: np.ndarray,
    ksize: int = 5,
    shape: str = "ellipse",
) -> np.ndarray:
    """Bridge fragmented micro-crack segments via closing."""
    return morph_closing(mask, ksize=ksize, shape=shape)


def boundary_extraction(
    mask: np.ndarray,
    ksize: int = 3,
    shape: str = "rect",
) -> np.ndarray:
    """Morphological boundary extraction `beta(A) = A - (A erode B)`."""
    arr = _validate_binary_mask(mask)
    eroded = binary_erosion_numpy(arr, ksize=ksize, shape=shape)
    return (arr - eroded).astype(np.uint8)


def connected_component_stats(
    mask: np.ndarray,
    connectivity: int = 8,
    cell_area_px: int | None = None,
) -> dict[str, Any]:
    """Compute defect count, areas, bboxes, centroids, and extent ratios."""
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}.")
    arr = _validate_binary_mask(mask)
    struct = (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        if connectivity == 4
        else np.ones((3, 3), dtype=np.uint8)
    )
    labeled, n_comp = ndimage.label(arr > 0, structure=struct)
    total_area_px = int(arr.sum())
    denom = float(cell_area_px) if (cell_area_px and cell_area_px > 0) else float(arr.size)
    area_pct = 100.0 * float(total_area_px) / denom

    components: list[dict[str, Any]] = []
    for comp_id, slc in enumerate(ndimage.find_objects(labeled), start=1):
        if slc is None:
            continue
        r_slc, c_slc = slc
        sub = labeled[slc] == comp_id
        rr, cc = np.nonzero(sub)
        area_px = int(rr.size)
        cy = float(r_slc.start + float(np.mean(rr)))
        cx = float(c_slc.start + float(np.mean(cc)))
        h_box = int(r_slc.stop - r_slc.start)
        w_box = int(c_slc.stop - c_slc.start)
        aspect = float(max(h_box, w_box) / max(1, min(h_box, w_box)))
        extent = float(area_px) / float(max(1, h_box * w_box))
        components.append(
            {
                "id": comp_id,
                "area_px": area_px,
                "bbox_xywh": [
                    int(c_slc.start),
                    int(r_slc.start),
                    w_box,
                    h_box,
                ],
                "centroid_xy": [round(cx, 2), round(cy, 2)],
                "aspect_ratio": round(aspect, 3),
                "extent": round(extent, 3),
            }
        )

    return {
        "defect_count": int(n_comp),
        "total_area_px": total_area_px,
        "denominator_px": int(denom),
        "area_pct": float(area_pct),
        "components": components,
    }


def quantify_defects(
    mask: np.ndarray,
    cell_area_px: int | None = None,
    connectivity: int = 8,
) -> dict[str, Any]:
    """Return `defect_count`, `total_area_px`, `area_pct`, centroids, boxes."""
    return connected_component_stats(
        mask, connectivity=connectivity, cell_area_px=cell_area_px
    )


def classify_cell_status(
    quantification: dict[str, Any],
    area_grade_a_max_pct: float = 0.01,
    area_grade_b_max_pct: float = 0.10,
    count_warning: int = 3,
) -> str:
    """Experimental image-based morphological defect severity triage label.

    Aligned with MSPS image-area thresholds (`R <= 0.01%`, `0.01% < R <= 0.10%`,
    `R > 0.10%`). Reflects image-level defect morphology ONLY and is NOT a
    substitute for electrical I-V power measurement or PV safety certification.
    """
    area_pct = float(quantification.get("area_pct", 0.0))
    count = int(quantification.get("defect_count", 0))
    if count == 0 or area_pct <= float(area_grade_a_max_pct):
        return "EXP_GRADE_A_LOW_DEFECT"
    if area_pct <= float(area_grade_b_max_pct) and count < int(count_warning):
        return "EXP_GRADE_B_MODERATE_DEFECT"
    return "EXP_GRADE_C_HIGH_DEFECT"
