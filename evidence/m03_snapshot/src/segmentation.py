"""Classical segmentation, edge detection, and line analysis (M2/M3).

Owner: Habiba (Member 4 — Segmentation, Morphology & Measurement).
Contract: Binary output masks MUST be `np.uint8` with values `{0, 1}`
where `1 = dark defect foreground` and `0 = healthy silicon background`.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from src.enhancement import convolve2d_numpy
from src.morphology import binary_erosion_numpy, fill_holes, morph_opening


def _validate_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Validate that `image` is a non-empty 2D `np.uint8` grayscale array."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Input grayscale image must not be empty.")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected np.uint8 image, got {arr.dtype}.")
    return arr


def global_threshold(
    image: np.ndarray,
    threshold: int = 127,
    dark_defects: bool = True,
) -> np.ndarray:
    """Apply fixed global thresholding (`uint8` `{0, 1}`)."""
    arr = _validate_gray_uint8(image)
    if not (0 <= int(threshold) <= 255):
        raise ValueError(f"threshold must be in [0, 255], got {threshold}.")
    if dark_defects:
        return (arr < int(threshold)).astype(np.uint8)
    return (arr > int(threshold)).astype(np.uint8)


def baseline0_fixed_threshold(
    image: np.ndarray,
    thresh: int = 127,
    dark_defects: bool = True,
) -> np.ndarray:
    """Strictly pure Baseline 0: fixed threshold of 127 on raw grayscale."""
    return global_threshold(image, threshold=thresh, dark_defects=dark_defects)


def otsu_threshold_numpy(
    image: np.ndarray,
    dark_defects: bool = True,
) -> tuple[int, np.ndarray]:
    """Pure NumPy Otsu optimal thresholding maximizing between-class variance."""
    arr = _validate_gray_uint8(image)
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = float(arr.size)
    probs = hist / total

    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(probs * bins)
    global_mean = cum_mean[-1]

    valid = (w0[:-1] > 0.0) & (w1[:-1] > 0.0)
    if not np.any(valid):
        thresh = int(arr.flat[0])
        return thresh, np.zeros_like(arr, dtype=np.uint8)

    mu0 = np.zeros(255, dtype=np.float64)
    mu1 = np.zeros(255, dtype=np.float64)
    mu0[valid] = cum_mean[:-1][valid] / w0[:-1][valid]
    mu1[valid] = (global_mean - cum_mean[:-1][valid]) / w1[:-1][valid]
    between_var = np.zeros(255, dtype=np.float64)
    between_var[valid] = (
        w0[:-1][valid] * w1[:-1][valid] * ((mu0[valid] - mu1[valid]) ** 2)
    )
    max_var = float(np.max(between_var))
    best_indices = np.flatnonzero(
        np.isclose(between_var, max_var, rtol=1e-12, atol=1e-12)
    )
    thresh = int(np.mean(best_indices))
    # A mean of disjoint optimum plateaus need not itself be an optimum.
    if not np.isclose(between_var[thresh],max_var,rtol=1e-12,atol=1e-12):
        thresh=int(best_indices[0])
    mask = (arr <= thresh) if dark_defects else (arr > thresh)
    return thresh, mask.astype(np.uint8)


def baseline1_otsu_opening(
    image: np.ndarray,
    opening_size: int = 3,
    opening_shape: str = "rect",
    dark_defects: bool = True,
) -> tuple[int, np.ndarray]:
    """Baseline 1: Otsu threshold followed by exactly one `3x3` opening."""
    thresh, raw_mask = otsu_threshold_numpy(image, dark_defects=dark_defects)
    opened = morph_opening(raw_mask, ksize=opening_size, shape=opening_shape)
    return thresh, opened


def roberts_edges(image: np.ndarray) -> np.ndarray:
    """Compute 2x2 Roberts cross-gradient edge magnitude (`float64`)."""
    arr = _validate_gray_uint8(image).astype(np.float64)
    padded = np.pad(arr, ((0, 1), (0, 1)), mode="reflect")
    gx = padded[:-1, :-1] - padded[1:, 1:]
    gy = padded[:-1, 1:] - padded[1:, :-1]
    return np.hypot(gx, gy)


def prewitt_edges(image: np.ndarray) -> np.ndarray:
    """Compute 3x3 Prewitt gradient magnitude (`float64`) with reflect pad."""
    arr = _validate_gray_uint8(image)
    kx = np.array(
        [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ky = kx.T
    gx = convolve2d_numpy(arr, kx[::-1, ::-1], border_mode="reflect")
    gy = convolve2d_numpy(arr, ky[::-1, ::-1], border_mode="reflect")
    return np.hypot(gx, gy)


def sobel_gradients_numpy(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy Sobel gradients returning `(gx, gy, magnitude)` in `float64`.

    Matches `cv2.Sobel(..., ddepth=cv2.CV_64F, borderType=cv2.BORDER_REFLECT_101)`.
    """
    arr = _validate_gray_uint8(image)
    # Flip kernels before convolve2d_numpy so cross-correlation matches cv2.Sobel
    kx = np.array(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ky = kx.T
    gx = convolve2d_numpy(arr, kx[::-1, ::-1], border_mode="reflect")
    gy = convolve2d_numpy(arr, ky[::-1, ::-1], border_mode="reflect")
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def laplacian_edges(image: np.ndarray) -> np.ndarray:
    """Compute 2nd-order 8-neighbor Laplacian edge magnitude (`float64`)."""
    arr = _validate_gray_uint8(image)
    ker = np.array(
        [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    return np.abs(convolve2d_numpy(arr, ker, border_mode="reflect"))


def log_edges(
    image: np.ndarray,
    sigma: float = 1.4,
) -> np.ndarray:
    """Compute Laplacian-of-Gaussian (LoG) magnitude map (`float64`)."""
    arr = _validate_gray_uint8(image).astype(np.float64)
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}.")
    smoothed = cv2.GaussianBlur(
        arr, (0, 0), sigmaX=float(sigma), borderType=cv2.BORDER_REFLECT_101
    )
    ker = np.array(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    return np.abs(convolve2d_numpy(smoothed, ker, border_mode="reflect"))


def adaptive_threshold_dark(
    image: np.ndarray,
    block_size: int = 31,
    c_offset: float = 8.0,
    method: str = "gaussian",
) -> np.ndarray:
    """Local adaptive thresholding targeting dark EL defects (`uint8 {0,1}`)."""
    arr = _validate_gray_uint8(image)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be odd >= 3, got {block_size}.")
    if method == "gaussian":
        cv_m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    elif method == "mean":
        cv_m = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        raise ValueError("method must be 'gaussian' or 'mean'.")
    mask = cv2.adaptiveThreshold(
        arr,
        maxValue=1,
        adaptiveMethod=cv_m,
        thresholdType=cv2.THRESH_BINARY_INV,
        blockSize=int(block_size),
        C=float(c_offset),
    )
    return mask.astype(np.uint8)


def sauvola_threshold_numpy(
    image: np.ndarray,
    window_size: int = 25,
    k: float = 0.2,
    r_dyn: float = 128.0,
) -> np.ndarray:
    """Pure NumPy vectorized Sauvola local threshold using integral images.

    Formula: `T(r, c) = mu(r, c) * (1 + k * (sigma(r, c) / r_dyn - 1))`.
    Defect foreground (`1`) where `I(r, c) < T(r, c)`.
    """
    arr = _validate_gray_uint8(image).astype(np.float64)
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"window_size must be odd >= 3, got {window_size}.")
    pad = window_size // 2
    padded = np.pad(arr, pad_width=pad, mode="reflect")

    # 2D integral images with zero top/left border for O(1) window sums
    s1 = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    s2 = np.zeros_like(s1)
    s1[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    s2[1:, 1:] = np.cumsum(np.cumsum(padded * padded, axis=0), axis=1)

    win_sum = (
        s1[window_size:, window_size:]
        - s1[:-window_size, window_size:]
        - s1[window_size:, :-window_size]
        + s1[:-window_size, :-window_size]
    )
    win_sq = (
        s2[window_size:, window_size:]
        - s2[:-window_size, window_size:]
        - s2[window_size:, :-window_size]
        + s2[:-window_size, :-window_size]
    )

    area = float(window_size * window_size)
    mu = win_sum / area
    var = np.maximum((win_sq / area) - (mu * mu), 0.0)
    sigma = np.sqrt(var)
    thresh = mu * (1.0 + float(k) * ((sigma / float(r_dyn)) - 1.0))
    return (arr < thresh).astype(np.uint8)


def line_point_response(
    image: np.ndarray,
    orientation: str = "horizontal",
) -> np.ndarray:
    """Apply classical 3x3 point or oriented line detection masks (`float64`)."""
    arr = _validate_gray_uint8(image)
    kernels = {
        "point": np.array(
            [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]
        ),
        "horizontal": np.array(
            [[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]]
        ),
        "vertical": np.array(
            [[-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0]]
        ),
        "diag_45": np.array(
            [[-1.0, -1.0, 2.0], [-1.0, 2.0, -1.0], [2.0, -1.0, -1.0]]
        ),
        "diag_135": np.array(
            [[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]]
        ),
    }
    if orientation not in kernels:
        raise ValueError(
            f"Unsupported orientation '{orientation}'. "
            f"Choose from {tuple(kernels.keys())}."
        )
    return np.abs(convolve2d_numpy(arr, kernels[orientation], "reflect"))


def detect_lines_hough(
    edge_map: np.ndarray,
    threshold: int = 80,
    min_line_length: int = 40,
    max_line_gap: int = 5,
) -> list[tuple[int, int, int, int]]:
    """Detect straight conductive busbars/fingers via Probabilistic Hough."""
    arr = np.asarray(edge_map)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("edge_map must be non-empty 2D array.")
    binary_u8 = ((arr > 0).astype(np.uint8)) * 255
    lines = cv2.HoughLinesP(
        binary_u8,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=int(threshold),
        minLineLength=int(min_line_length),
        maxLineGap=int(max_line_gap),
    )
    if lines is None:
        return []
    return [
        (int(x1), int(y1), int(x2), int(y2))
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4)
    ]


def extract_active_cell_roi(
    image: np.ndarray,
    border_margin: int = 13,
    keep_top_k: int = 2,
) -> np.ndarray:
    """Segment bright active PV cell interiors and exclude dark outer borders.

    Uses bright-foreground Otsu -> morphological closing/hole filling ->
    retaining top `keep_top_k` largest silicon regions -> inward erosion
    by `border_margin` pixels so dark module borders and inter-cell gap
    transitions never inflate defect predictions.
    """
    arr = _validate_gray_uint8(image)
    _, bright_mask = otsu_threshold_numpy(arr, dark_defects=False)
    filled = fill_holes(bright_mask)
    labeled, n_comp = ndimage.label(filled > 0)
    if n_comp == 0:
        return np.ones_like(arr, dtype=np.uint8)
    counts = np.bincount(labeled.ravel())[1:]
    top_ids = np.argsort(counts)[::-1][: int(keep_top_k)] + 1
    roi = np.isin(labeled, top_ids).astype(np.uint8)
    if border_margin >= 3:
        k = int(border_margin)
        if k % 2 == 0:
            k += 1
        roi = binary_erosion_numpy(roi, ksize=k, shape="rect")
    if int(roi.sum()) == 0:
        return filled.astype(np.uint8)
    return roi.astype(np.uint8)


def suppress_horizontal_busbars(
    mask: np.ndarray,
    min_aspect: float = 8.0,
    max_height_px: int = 6,
    min_length_px: int = 40,
) -> np.ndarray:
    """Suppress straight horizontal conductive busbar artifacts in `{0, 1}` mask.

    Retains irregular cracks, thick cracks, and compact black spots while
    filtering thin, purely horizontal busbar segments whose bounding box has
    `width >= min_length_px`, `height <= max_height_px`, and `w / h >= min_aspect`.
    """
    arr = np.asarray(mask, dtype=np.uint8)
    struct = np.ones((3, 3), dtype=np.uint8)
    labeled, _ = ndimage.label(arr > 0, structure=struct)
    cleaned = arr.copy()
    for cid, slc in enumerate(ndimage.find_objects(labeled), start=1):
        if slc is None:
            continue
        r_slc, c_slc = slc
        h_box = int(r_slc.stop - r_slc.start)
        w_box = int(c_slc.stop - c_slc.start)
        aspect = float(w_box) / float(max(1, h_box))
        if (
            w_box >= int(min_length_px)
            and h_box <= int(max_height_px)
            and aspect >= float(min_aspect)
        ):
            cleaned[labeled == cid] = 0
    return cleaned
