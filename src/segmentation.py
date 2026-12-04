"""Segmentation: gradient detectors, thresholding and the Hough transform.

The gradient operators (Roberts, Prewitt, Sobel, Laplacian, LoG) are
implemented in NumPy (via :func:`src.enhancement.convolve2d`) and the magnitude
is returned.  Thresholding (global, Otsu and adaptive) is implemented in
NumPy too; Otsu's between-class variance is computed from a histogram so the
algorithm matches the textbook derivation.  The Hough transform for lines is
used only for completeness because MSPS defects are blob-like; the project
still implements it and reports the comparison.
"""
from __future__ import annotations

import cv2
import numpy as np

from .enhancement import convolve2d


# --------------------------------------------------------------------------- #
#  Gradient operators (NumPy)
# --------------------------------------------------------------------------- #
def _magnitude(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    return np.sqrt(gx ** 2 + gy ** 2)


def roberts_np(img: np.ndarray) -> np.ndarray:
    """Roberts cross-gradient magnitude (NumPy)."""
    kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
    ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    gx = convolve2d(img, kx)
    gy = convolve2d(img, ky)
    return _magnitude(gx, gy)


def prewitt_np(img: np.ndarray) -> np.ndarray:
    """Prewitt gradient magnitude (NumPy)."""
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    gx = convolve2d(img, kx)
    gy = convolve2d(img, ky)
    return _magnitude(gx, gy)


def sobel_np(img: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude (NumPy)."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    gx = convolve2d(img, kx)
    gy = convolve2d(img, ky)
    return _magnitude(gx, gy)


def sobel_cv(img: np.ndarray) -> np.ndarray:
    """OpenCV reference for ``sobel_np``."""
    sx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REPLICATE)
    sy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REPLICATE)
    return cv2.magnitude(sx, sy)


def laplacian_np(img: np.ndarray) -> np.ndarray:
    """Laplacian with the 4-neighbour kernel (NumPy)."""
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    return np.abs(convolve2d(img, k))


def log_np(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Laplacian-of-Gaussian (NumPy).

    First Gaussian-blur with a small kernel then apply the Laplacian.
    """
    from .enhancement import gaussian_kernel
    g = gaussian_kernel(5, sigma)
    blurred = convolve2d(img, g)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    return np.abs(convolve2d(blurred, k))


def log_cv(img: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """OpenCV reference for ``log_np``."""
    blurred = cv2.GaussianBlur(img.astype(np.float32), (ksize, ksize), sigma,
                               borderType=cv2.BORDER_REPLICATE)
    return np.abs(cv2.Laplacian(blurred, cv2.CV_32F, ksize=1,
                                borderType=cv2.BORDER_REPLICATE))


GRADIENT_DETECTORS = {
    "roberts": roberts_np,
    "prewitt": prewitt_np,
    "sobel": sobel_np,
    "laplacian": laplacian_np,
    "log": log_np,
}


# --------------------------------------------------------------------------- #
#  Thresholding (NumPy)
# --------------------------------------------------------------------------- #
def _gray_u8(img: np.ndarray) -> None:
    """Require a nonempty grayscale image; avoid silent histogram truncation."""
    if img.ndim != 2 or img.dtype != np.uint8 or img.size == 0:
        raise ValueError("Expected a nonempty uint8 grayscale image")


def global_threshold(img: np.ndarray, t: int = 127) -> np.ndarray:
    """Fixed global threshold, returning a 0/1 mask."""
    return (img > t).astype(np.uint8)


def otsu_threshold_np(img: np.ndarray) -> int:
    """Otsu's threshold by maximising the between-class variance (NumPy).

    Computed from the 256-bin histogram; matches the textbook algorithm and
    OpenCV's ``cv2.threshold(..., cv2.THRESH_OTSU)``.
    """
    _gray_u8(img)
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    count = np.cumsum(hist)
    total = count[-1]
    moments = np.cumsum(hist * np.arange(256))
    # Class counts are exact; exclude thresholds with an empty class.
    denom = count * (total - count)
    numer = (moments[-1] * count - moments * total) ** 2
    variance = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
    return int(np.argmax(variance))


def otsu_threshold_np_mask(img: np.ndarray) -> np.ndarray:
    """Binary mask from Otsu's threshold."""
    t = otsu_threshold_np(img)
    return (img > t).astype(np.uint8)


def otsu_cv(img: np.ndarray) -> np.ndarray:
    """OpenCV reference for Otsu."""
    t, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (mask > 0).astype(np.uint8)


def adaptive_threshold_np(img: np.ndarray, block: int = 31, C: float = 5.0) -> np.ndarray:
    """Adaptive mean threshold in NumPy.

    For every pixel, threshold = local mean - C; pixels above it are foreground.
    Matches ``cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_MEAN_C, ...)``
    with the same block size and C.
    """
    _gray_u8(img)
    if block < 3 or block % 2 == 0:
        raise ValueError("block must be odd and at least 3")
    pad = block // 2
    padded = np.pad(img.astype(np.int64), pad, mode="edge")
    # Summed-area table: exact integer sums, O(H*W) instead of O(H*W*block²).
    sat = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = sat[block:, block:] - sat[:-block, block:] - sat[block:, :-block] + sat[:-block, :-block]
    mean = np.rint(sums / (block * block))
    return (img.astype(np.float64) > mean - np.ceil(C)).astype(np.uint8)


def adaptive_threshold_cv(img: np.ndarray, block: int = 31, C: float = 5.0) -> np.ndarray:
    """OpenCV reference for the adaptive mean threshold."""
    _gray_u8(img)
    if block < 3 or block % 2 == 0:
        raise ValueError("block must be odd and at least 3")
    m = cv2.adaptiveThreshold(img, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY, block, C)
    return m.astype(np.uint8)


def local_contrast_mask(response: np.ndarray, block: int = 31,
                        margin: float = 5.0, floor: int = 0) -> np.ndarray:
    """Bright response must exceed local mean by a positive margin and floor."""
    if margin <= 0 or not 0 <= floor <= 255:
        raise ValueError("Require positive margin and floor in [0,255]")
    local = adaptive_threshold_cv(response, block=block, C=-margin)
    return local & global_threshold(response, floor)


THRESHOLDERS = {
    "global127": lambda im: global_threshold(im, 127),
    "otsu": otsu_threshold_np_mask,
    "adaptive": adaptive_threshold_np,
}


# --------------------------------------------------------------------------- #
#  Hough transform (lines) - implemented via OpenCV for the report's
#  comparison; the experiment table notes that it is not useful here.
# --------------------------------------------------------------------------- #
def hough_lines(img: np.ndarray, t: int = 100, min_len: int = 30,
                max_gap: int = 10) -> np.ndarray:
    """Detect line segments and draw them on a blank canvas.

    The Probabilistic Hough Transform is used because we want segments, not
    infinite lines.  Returns a binary image with the detected segments.
    """
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=t,
                            minLineLength=min_len, maxLineGap=max_gap)
    canvas = np.zeros_like(img, dtype=np.uint8)
    if lines is not None:
        for seg in lines[:, 0, :]:
            x1, y1, x2, y2 = seg
            cv2.line(canvas, (x1, y1), (x2, y2), 1, 1)
    return canvas


# --------------------------------------------------------------------------- #
#  Convenience: edge-threshold pipeline used by Pipelines A/B/C
# --------------------------------------------------------------------------- #
def gradient_mask(img: np.ndarray, detector: str = "sobel",
                  thresh: str = "otsu") -> np.ndarray:
    """Compute the gradient magnitude, normalise it and threshold it."""
    g = GRADIENT_DETECTORS[detector](img)
    g_norm = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return THRESHOLDERS[thresh](g_norm)
