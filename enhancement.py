"""Spatial-domain enhancement operators for PV EL images (Milestone 3).

Owner: Fatima (Member 3 — Image Analysis & Spatial Enhancement).
Implements pure NumPy `convolve2d_numpy` (with `BORDER_REFLECT_101` parity)
and `histogram_equalization_numpy` (with `cv2.equalizeHist` parity), plus all
mandatory point transformations, spatial smoothing, and sharpening filters.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.restoration import median_filter_numpy

def quantize_gray_levels(image: np.ndarray,levels: int) -> np.ndarray:
    """Uniform nearest-level quantization, retaining the uint8 display range."""
    arr=np.asarray(image)
    if arr.ndim!=2 or arr.dtype!=np.uint8 or not arr.size:
        raise ValueError("Expected a nonempty uint8 grayscale image.")
    if not isinstance(levels,(int,np.integer)) or not 2<=levels<=256:
        raise ValueError("Gray levels must be an integer in [2,256].")
    indices=np.rint(arr.astype(np.float64)*(levels-1)/255.)
    return np.rint(indices*255./(levels-1)).astype(np.uint8)

def downsample_and_restore(image: np.ndarray,scale: float) -> np.ndarray:
    """Area downsample and bilinear reconstruct without changing GT alignment."""
    arr=np.asarray(image)
    if arr.ndim!=2 or arr.dtype!=np.uint8 or not arr.size:
        raise ValueError("Expected a nonempty uint8 grayscale image.")
    if not np.isfinite(scale) or not 0<float(scale)<=1:
        raise ValueError("Scale must be finite and in (0,1].")
    h,w=arr.shape;size=(max(1,round(w*scale)),max(1,round(h*scale)))
    small=cv2.resize(arr,size,interpolation=cv2.INTER_AREA)
    return cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)


def _pad_mode(border_mode: str) -> dict[str, str | int]:
    """Map canonical border_mode name to `np.pad` keyword arguments."""
    if border_mode == "reflect":
        return {"mode": "reflect"}
    if border_mode == "replicate":
        return {"mode": "edge"}
    if border_mode == "zero":
        return {"mode": "constant", "constant_values": 0}
    raise ValueError(
        f"Unsupported border_mode '{border_mode}'. "
        "Choose 'reflect', 'replicate', or 'zero'."
    )


def convolve2d_numpy(
    image: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Pure NumPy 2D spatial convolution with explicit border parity.

    Verifies `(N - F + 2P) / S + 1 == N` with `S = 1`, `P = F // 2`, flips
    `kernel` by 180 degrees (`kernel[::-1, ::-1]`) for true convolution, and
    returns `np.float64` unclipped response matching `cv2.filter2D` parity.
    """
    arr = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    if ker.ndim != 2 or ker.shape[0] != ker.shape[1] or ker.shape[0] % 2 == 0:
        raise ValueError(
            f"kernel must be odd square (F, F), got {ker.shape}."
        )
    ksize = ker.shape[0]
    pad = ksize // 2
    h_out = (arr.shape[0] - ksize + 2 * pad) // 1 + 1
    w_out = (arr.shape[1] - ksize + 2 * pad) // 1 + 1
    if (h_out, w_out) != arr.shape:
        raise ValueError("Output shape mismatch under convolution formula.")

    padded = np.pad(arr, pad_width=pad, **_pad_mode(border_mode))
    windows = sliding_window_view(padded, (ksize, ksize))
    flipped = ker[::-1, ::-1]
    return np.einsum("hwij,ij->hw", windows, flipped, optimize=True)


def histogram_equalization_numpy(image: np.ndarray) -> np.ndarray:
    """Pure NumPy global histogram equalization (`uint8` -> `uint8`).

    Uses OpenCV-exact CDF min-normalization LUT:
    `LUT[k] = round(255 * (cdf[k] - cdf_nz_min) / (N - cdf_nz_min))`.
    """
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0 or arr.dtype != np.uint8:
        raise ValueError("Expected non-empty 2D np.uint8 image.")
    hist = np.bincount(arr.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    nz = cdf[cdf > 0]
    if nz.size == 0:
        return arr.copy()
    cdf_min = int(nz[0])
    denom = arr.size - cdf_min
    if denom <= 0:
        return arr.copy()
    lut = np.zeros(256, dtype=np.uint8)
    valid = cdf > 0
    scaled = np.rint(255.0 * (cdf[valid] - cdf_min) / float(denom))
    lut[valid] = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
    return lut[arr]


def apply_negative(image: np.ndarray) -> np.ndarray:
    """Compute intensity negative `255 - image` (`uint8` -> `uint8`)."""
    arr = np.asarray(image, dtype=np.uint8)
    return (255 - arr).astype(np.uint8)


def apply_log_transform(
    image: np.ndarray,
    c: float | None = None,
) -> np.ndarray:
    """Apply logarithmic compression `c * log(1 + r)` scaled to `uint8`."""
    arr = np.asarray(image, dtype=np.float64)
    scale = (255.0 / np.log(256.0)) if c is None else float(c)
    out = scale * np.log1p(arr)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def apply_gamma_correction(
    image: np.ndarray,
    gamma: float = 1.0,
) -> np.ndarray:
    """Apply power-law intensity transform `255 * (r / 255) ** gamma`."""
    if gamma <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma}.")
    arr = np.asarray(image, dtype=np.uint8)
    levels = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.rint(255.0 * (levels ** float(gamma))), 0.0, 255.0)
    return lut.astype(np.uint8)[arr]


def apply_contrast_stretching(
    image: np.ndarray,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
) -> np.ndarray:
    """Linearly stretch `[p_low, p_high]` intensities to `[0, 255]`."""
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError("Require 0 <= low_pct < high_pct <= 100.")
    arr = np.asarray(image, dtype=np.float64)
    p_low, p_high = np.percentile(arr, [low_pct, high_pct])
    if p_high <= p_low:
        return np.asarray(image, dtype=np.uint8).copy()
    stretched = 255.0 * (arr - p_low) / (p_high - p_low)
    return np.clip(np.rint(stretched), 0.0, 255.0).astype(np.uint8)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (`uint8`)."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size)
    )
    return clahe.apply(arr)


def apply_mean_smoothing(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Apply `ksize x ksize` box mean smoothing via `convolve2d_numpy`."""
    kernel = np.ones((ksize, ksize), dtype=np.float64) / float(ksize * ksize)
    resp = convolve2d_numpy(image, kernel, border_mode=border_mode)
    return np.clip(np.rint(resp), 0.0, 255.0).astype(np.uint8)


def _gaussian_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    """Build normalized 2D Gaussian convolution kernel."""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"ksize must be odd >= 3, got {ksize}.")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}.")
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    ker = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (float(sigma) ** 2)))
    return ker / np.sum(ker)


def apply_gaussian_smoothing(
    image: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Apply 2D Gaussian spatial smoothing (`uint8` -> `uint8`)."""
    kernel = _gaussian_kernel_2d(ksize=ksize, sigma=sigma)
    resp = convolve2d_numpy(image, kernel, border_mode=border_mode)
    return np.clip(np.rint(resp), 0.0, 255.0).astype(np.uint8)


def apply_median_smoothing(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Apply `ksize x ksize` spatial median smoothing (`uint8` -> `uint8`)."""
    return median_filter_numpy(image, ksize=ksize, border_mode=border_mode)


def apply_laplacian_sharpening(
    image: np.ndarray,
    alpha: float = 1.0,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Sharpen edges via `I_sharp = clip(I - alpha * Laplacian(I))`."""
    lap_kernel = np.array(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    lap = convolve2d_numpy(image, lap_kernel, border_mode=border_mode)
    sharp = np.asarray(image, dtype=np.float64) - float(alpha) * lap
    return np.clip(np.rint(sharp), 0.0, 255.0).astype(np.uint8)


def apply_gradient_sharpening(
    image: np.ndarray,
    alpha: float = 0.5,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Boost crack contrast using Sobel gradient magnitude."""
    kx = np.array(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ky = kx.T
    gx = convolve2d_numpy(image, kx, border_mode=border_mode)
    gy = convolve2d_numpy(image, ky, border_mode=border_mode)
    grad = np.hypot(gx, gy)
    sharp = np.asarray(image, dtype=np.float64) + float(alpha) * grad
    return np.clip(np.rint(sharp), 0.0, 255.0).astype(np.uint8)


def apply_unsharp_mask(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
    amount: float = 1.0,
) -> np.ndarray:
    """Apply unsharp masking: `I + amount * (I - GaussianBlur(I))`."""
    blurred = apply_gaussian_smoothing(image, ksize=kernel_size, sigma=sigma)
    arr = np.asarray(image, dtype=np.float64)
    sharp = arr + float(amount) * (arr - blurred.astype(np.float64))
    return np.clip(np.rint(sharp), 0.0, 255.0).astype(np.uint8)


def flatten_illumination(
    image: np.ndarray,
    sigma: float = 35.0,
    target_mean: float = 180.0,
) -> np.ndarray:
    """Normalize uneven EL silicon background illumination (`uint8`)."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    bg = cv2.GaussianBlur(
        arr, (0, 0), sigmaX=float(sigma), borderType=cv2.BORDER_REFLECT_101
    )
    bg_safe = np.maximum(bg, 1.0)
    normalized = (arr / bg_safe) * float(target_mean)
    return np.clip(np.rint(normalized), 0.0, 255.0).astype(np.uint8)


def histogram_matching(
    source: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Exact CDF histogram specification mapping `source` onto `reference`."""
    src = np.asarray(source, dtype=np.uint8)
    ref = np.asarray(reference, dtype=np.uint8)
    s_hist = np.bincount(src.ravel(), minlength=256).astype(np.float64)
    r_hist = np.bincount(ref.ravel(), minlength=256).astype(np.float64)
    s_cdf = np.cumsum(s_hist) / float(src.size)
    r_cdf = np.cumsum(r_hist) / float(ref.size)
    lut = np.interp(s_cdf, r_cdf, np.arange(256, dtype=np.float64))
    lut_u8 = np.clip(np.rint(lut), 0.0, 255.0).astype(np.uint8)
    return lut_u8[src]
