"""Spatial enhancement: point operations, histogram methods and spatial filters.

Every public function has a NumPy implementation (written by the team) that is
checked against the OpenCV / scikit-image reference in
``tests/test_enhancement.py``.  The point operations are pure NumPy by nature;
the filters (Gaussian, median, Laplacian, gradient sharpening) are implemented
from scratch with explicit convolution / neighbourhood logic and compared
against the library.

Border handling is ``replicate`` (a.k.a. ``BORDER_REPLICATE`` / ``edge``)
everywhere, both in NumPy and in the library calls, so the two agree exactly.
"""
from __future__ import annotations

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
#  Point operations (pure NumPy, no library equivalent needed)
# --------------------------------------------------------------------------- #
def negative(img: np.ndarray) -> np.ndarray:
    """Image negative: ``255 - img``."""
    return (255 - img).astype(np.uint8)


def log_transform(img: np.ndarray, c: float = 45.0) -> np.ndarray:
    """Log transform ``s = c * log(1 + r)`` with gain ``c`` chosen for 8-bit."""
    r = img.astype(np.float32)
    out = c * np.log1p(r)
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma_transform(img: np.ndarray, gamma: float) -> np.ndarray:
    """Power-law (gamma) transform ``s = 255 * (r/255)^gamma``."""
    r = img.astype(np.float32) / 255.0
    out = 255.0 * np.power(r, gamma)
    return np.clip(out, 0, 255).astype(np.uint8)


def contrast_stretch(img: np.ndarray, plow: float = 0.02, phigh: float = 0.98) -> np.ndarray:
    """Linear contrast stretch using the low/high intensity percentiles."""
    lo = np.percentile(img, plow * 100)
    hi = np.percentile(img, phigh * 100)
    if hi - lo < 1e-6:
        return img.copy()
    out = (img.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  Histogram methods
# --------------------------------------------------------------------------- #
def histogram_equalize(img: np.ndarray) -> np.ndarray:
    """Histogram equalization in NumPy (verified against cv2.equalizeHist).

    Uses OpenCV's exact formula: ``round((cdf - cdf_min) / (MN - cdf_min) * 255)``
    where ``cdf_min`` is the smallest non-zero CDF value and ``MN`` is the
    number of pixels.  Pixels whose gray level is below the first non-zero
    CDF entry are mapped to 0.
    """
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    cdf = hist.cumsum()
    # Smallest non-zero CDF value.
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0:
        return img.copy()
    cdf_min = nonzero[0]
    mn = img.size
    denom = mn - cdf_min
    if denom == 0:
        return img.copy()
    lut = np.round((cdf - cdf_min) / denom * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    # Gray levels with zero histogram before the first non-zero CDF map to 0.
    lut[:np.searchsorted(cdf, cdf_min + 1)] = 0
    return lut[img]


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE wrapper around OpenCV (no NumPy re-implementation needed)."""
    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe_obj.apply(img)


# --------------------------------------------------------------------------- #
#  Convolution primitive (NumPy), used by all spatial filters
# --------------------------------------------------------------------------- #
def _pad_replicate(img: np.ndarray, k: int) -> np.ndarray:
    """Replicate (edge) padding by ``k`` pixels on every side."""
    return np.pad(img, k, mode="edge")


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D spatial convolution in NumPy with replicate padding.

    ``kernel`` may be any odd-sized square.  The output has the same shape as
    the input.  ``replicate`` padding matches ``cv2.filter2D`` with
    ``BORDER_REPLICATE``.
    """
    kh = kernel.shape[0]
    pad = kh // 2
    padded = _pad_replicate(img.astype(np.float32), pad)
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float32)
    # Flip the kernel for true convolution (correlation would not flip).
    kflip = kernel[::-1, ::-1].astype(np.float32)
    for i in range(kh):
        for j in range(kh):
            out += padded[i:i + h, j:j + w] * kflip[i, j]
    return out


# --------------------------------------------------------------------------- #
#  Smoothing filters
# --------------------------------------------------------------------------- #
def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """A 2-D Gaussian kernel normalised to sum 1."""
    ax = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def gaussian_blur_np(img: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Gaussian blur in NumPy, equivalent to ``cv2.GaussianBlur`` (replicate pad)."""
    k = gaussian_kernel(ksize, sigma)
    out = convolve2d(img, k)
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur_cv(img: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """OpenCV reference for ``gaussian_blur_np``."""
    return cv2.GaussianBlur(img, (ksize, ksize), sigma, borderType=cv2.BORDER_REPLICATE)


def mean_blur_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Mean (box) filter in NumPy, with round-to-nearest matching OpenCV."""
    k = np.full((ksize, ksize), 1.0 / (ksize * ksize), dtype=np.float32)
    out = convolve2d(img, k)
    # Round half-up (like OpenCV's saturate_cast) and clip to 8-bit.
    out = np.floor(out + 0.5)
    return np.clip(out, 0, 255).astype(np.uint8)


def mean_blur_cv(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """OpenCV reference for ``mean_blur_np``."""
    k = np.full((ksize, ksize), 1.0 / (ksize * ksize), dtype=np.float32)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)


def median_blur_np(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter in NumPy using a sliding window view.

    For odd ``ksize`` only.  Border handling is replicate, matching
    ``cv2.medianBlur``.
    """
    pad = ksize // 2
    padded = _pad_replicate(img, pad)
    h, w = img.shape
    # Build (ksize*ksize, h, w) stack of shifted neighbourhoods.
    windows = np.empty((ksize * ksize, h, w), dtype=img.dtype)
    idx = 0
    for i in range(ksize):
        for j in range(ksize):
            windows[idx] = padded[i:i + h, j:j + w]
            idx += 1
    median = np.median(windows, axis=0)
    return median.astype(img.dtype)


def median_blur_cv(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """OpenCV reference for ``median_blur_np``."""
    return cv2.medianBlur(img, ksize)


# --------------------------------------------------------------------------- #
#  Sharpening
# --------------------------------------------------------------------------- #
def laplacian_sharpen_np(img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Laplacian sharpening in NumPy.

    Uses the isotropic 4-neighbour Laplacian kernel
    ``[[0,1,0],[1,-4,1],[0,1,0]]`` and adds ``alpha * laplacian`` back.
    """
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    lap = convolve2d(img, k)
    out = img.astype(np.float32) + alpha * lap
    return np.clip(out, 0, 255).astype(np.uint8)


def laplacian_sharpen_cv(img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """OpenCV reference for ``laplacian_sharpen_np``."""
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    lap = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    out = img.astype(np.float32) + alpha * lap.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def gradient_sharpen_np(img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Gradient sharpening using a Sobel magnitude (NumPy)."""
    sx = convolve2d(img, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32))
    sy = convolve2d(img, np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32))
    mag = np.sqrt(sx ** 2 + sy ** 2)
    out = img.astype(np.float32) + alpha * mag
    return np.clip(out, 0, 255).astype(np.uint8)


def gradient_sharpen_cv(img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """OpenCV reference for ``gradient_sharpen_np``."""
    sx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    sy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    mag = cv2.magnitude(sx, sy)
    out = img.astype(np.float32) + alpha * mag
    return np.clip(out, 0, 255).astype(np.uint8)
