"""Spatial-domain noise restoration filters for PV EL images (Milestone 3).

Owner: Fatma (Member 2 — Data, Restoration & Frequency Domain).
Implements vectorized pure NumPy order-statistic and mean filters with
explicit `reflect` (`BORDER_REFLECT_101`), `replicate`, and `zero` padding,
plus bilateral and Wiener restoration.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_filter_inputs(
    image: np.ndarray,
    ksize: int,
    border_mode: str,
) -> tuple[np.ndarray, int, dict[str, str | int]]:
    """Validate 2D grayscale array, odd ksize >= 3, and border mode."""
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"ksize must be odd >= 3, got {ksize}.")
    pad = ksize // 2
    if border_mode == "reflect":
        pad_kwargs: dict[str, str | int] = {"mode": "reflect"}
    elif border_mode == "replicate":
        pad_kwargs = {"mode": "edge"}
    elif border_mode == "zero":
        pad_kwargs = {"mode": "constant", "constant_values": 0}
    else:
        raise ValueError(
            f"Unsupported border_mode '{border_mode}'. "
            "Use 'reflect', 'replicate', or 'zero'."
        )
    return arr, pad, pad_kwargs


def _extract_windows(
    image: np.ndarray,
    ksize: int,
    border_mode: str,
    dtype: np.dtype = np.dtype(np.float64),
) -> np.ndarray:
    """Pad `image` and return `(H, W, ksize*ksize)` sliding-window view."""
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    padded = np.pad(arr.astype(dtype), pad_width=pad, **pad_kwargs)
    win = sliding_window_view(padded, (ksize, ksize))
    return win.reshape(arr.shape[0], arr.shape[1], ksize * ksize)


def median_filter_numpy(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Pure NumPy 2D median filter with explicit border handling."""
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    if arr.dtype == np.uint8:
        padded = np.pad(arr, pad_width=pad, **pad_kwargs)
        win = sliding_window_view(padded, (ksize, ksize))
        flat_win = win.reshape(arr.shape[0], arr.shape[1], ksize * ksize)
        mid = (ksize * ksize) // 2
        return np.partition(flat_win, mid, axis=2)[:, :, mid]
    flat_win = _extract_windows(arr, ksize, border_mode, np.dtype(np.float64))
    med = np.median(flat_win, axis=2)
    return np.clip(np.rint(med), 0.0, 255.0).astype(np.uint8)


def alpha_trimmed_mean_filter_numpy(
    image: np.ndarray,
    ksize: int = 3,
    d: int = 2,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Pure NumPy alpha-trimmed mean filter for hybrid Gaussian+impulse noise.

    Sorts the `ksize * ksize` neighborhood values, trims `d // 2` lowest and
    `d // 2` highest values (`0 <= d < ksize * ksize`, even `d`), and averages.
    """
    n_elem = ksize * ksize
    if d < 0 or d >= n_elem or d % 2 != 0:
        raise ValueError(
            f"d must be an even integer in [0, {n_elem - 1}], got {d}."
        )
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    in_dtype = np.uint8 if arr.dtype == np.uint8 else np.float64
    padded = np.pad(arr.astype(in_dtype), pad_width=pad, **pad_kwargs)
    flat_win = sliding_window_view(padded, (ksize, ksize)).reshape(
        arr.shape[0], arr.shape[1], n_elem
    )
    if d == 0:
        out = np.mean(flat_win, axis=2, dtype=np.float64)
    else:
        sorted_win = np.sort(flat_win, axis=2)
        trim = d // 2
        out = np.mean(
            sorted_win[:, :, trim : n_elem - trim], axis=2, dtype=np.float64
        )
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def mean_filter_spatial(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Arithmetic mean restoration filter (`uint8` -> `uint8`)."""
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    padded = np.pad(arr.astype(np.float64), pad_width=pad, **pad_kwargs)
    win = sliding_window_view(padded, (ksize, ksize))
    out = np.mean(win, axis=(-2, -1))
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def max_filter_spatial(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Order-statistic maximum filter (suppresses pepper noise)."""
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    padded = np.pad(arr.astype(np.uint8), pad_width=pad, **pad_kwargs)
    win = sliding_window_view(padded, (ksize, ksize))
    return np.max(win, axis=(-2, -1)).astype(np.uint8)


def min_filter_spatial(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Order-statistic minimum filter (suppresses salt noise)."""
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    padded = np.pad(arr.astype(np.uint8), pad_width=pad, **pad_kwargs)
    win = sliding_window_view(padded, (ksize, ksize))
    return np.min(win, axis=(-2, -1)).astype(np.uint8)


def midpoint_filter_spatial(
    image: np.ndarray,
    ksize: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """Midpoint filter: `0.5 * (max(window) + min(window))`."""
    arr, pad, pad_kwargs = _validate_filter_inputs(image, ksize, border_mode)
    padded = np.pad(arr.astype(np.uint8), pad_width=pad, **pad_kwargs)
    win = sliding_window_view(padded, (ksize, ksize))
    hi = np.max(win, axis=(-2, -1)).astype(np.float64)
    lo = np.min(win, axis=(-2, -1)).astype(np.float64)
    out = 0.5 * (hi + lo)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def gaussian_filter_spatial(
    image: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Gaussian spatial smoothing filter using `BORDER_REFLECT_101`."""
    arr, _, _ = _validate_filter_inputs(image, ksize, "reflect")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}.")
    return cv2.GaussianBlur(
        arr.astype(np.uint8),
        (ksize, ksize),
        sigmaX=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def bilateral_denoise(
    image: np.ndarray,
    d: int = 5,
    sigma_color: float = 25.0,
    sigma_space: float = 5.0,
) -> np.ndarray:
    """Edge-preserving bilateral restoration preserving thin EL cracks."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    return cv2.bilateralFilter(
        arr,
        d=int(d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
        borderType=cv2.BORDER_REFLECT_101,
    )


def wiener_filter_numpy(
    image: np.ndarray,
    psf: np.ndarray,
    k_reg: float = 0.01,
) -> np.ndarray:
    """Pure NumPy frequency-domain Wiener restoration filter.

    Formula: `H_W(u, v) = conj(H) / (|H|^2 + k_reg)`.
    """
    arr = np.asarray(image, dtype=np.float64)
    ker = np.asarray(psf, dtype=np.float64)
    if arr.ndim != 2 or ker.ndim != 2:
        raise ValueError("image and psf must be 2D arrays.")
    if k_reg < 0.0:
        raise ValueError(f"k_reg must be >= 0, got {k_reg}.")
    ker_norm = ker / (np.sum(ker) if np.sum(ker) != 0.0 else 1.0)
    padded_psf = np.zeros_like(arr, dtype=np.float64)
    kh, kw = ker_norm.shape
    padded_psf[:kh, :kw] = ker_norm
    padded_psf = np.roll(padded_psf, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    otf = np.fft.fft2(padded_psf)
    img_fft = np.fft.fft2(arr)
    wiener = np.conj(otf) / ((np.abs(otf) ** 2) + float(k_reg) + 1e-12)
    restored = np.real(np.fft.ifft2(img_fft * wiener))
    return np.clip(np.rint(restored), 0.0, 255.0).astype(np.uint8)
