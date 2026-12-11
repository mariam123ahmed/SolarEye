"""2D Fourier Transform, spectrum visualization, and filtering (Milestone 3).

Owner: Fatma (Member 2 — Data, Restoration & Frequency Domain).
Integrates Mariam's transfer-function masks from `src.frequency_masks` and
includes a pure NumPy matrix 2D DFT/IDFT implementation for mathematical checks.
"""

from __future__ import annotations

import numpy as np

from src.frequency_masks import gaussian_frequency_mask


def dft2_numpy(image: np.ndarray) -> np.ndarray:
    """Pure NumPy separable 2D Discrete Fourier Transform via DFT matrices.

    Formula: `F = W_M @ f @ W_N`, where `W_K[k, n] = exp(-2j * pi * k * n / K)`.
    Intended for small verification patches (`<= 64x64`); use `np.fft.fft2`
    for full-resolution `(590, 640)` EL images.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D array, got {arr.shape}.")
    rows, cols = arr.shape
    u = np.arange(rows, dtype=np.float64)[:, None]
    x = np.arange(rows, dtype=np.float64)[None, :]
    w_m = np.exp(-2j * np.pi * u * x / float(rows))

    v = np.arange(cols, dtype=np.float64)[:, None]
    y = np.arange(cols, dtype=np.float64)[None, :]
    w_n = np.exp(-2j * np.pi * v * y / float(cols))
    return w_m @ arr.astype(np.complex128) @ w_n.T


def idft2_numpy(spectrum: np.ndarray) -> np.ndarray:
    """Pure NumPy separable 2D Inverse Discrete Fourier Transform."""
    spec = np.asarray(spectrum, dtype=np.complex128)
    if spec.ndim != 2 or spec.size == 0:
        raise ValueError(f"Expected non-empty 2D spectrum, got {spec.shape}.")
    rows, cols = spec.shape
    u = np.arange(rows, dtype=np.float64)[:, None]
    x = np.arange(rows, dtype=np.float64)[None, :]
    w_m_inv = np.exp(2j * np.pi * u * x / float(rows)) / float(rows)

    v = np.arange(cols, dtype=np.float64)[:, None]
    y = np.arange(cols, dtype=np.float64)[None, :]
    w_n_inv = np.exp(2j * np.pi * v * y / float(cols)) / float(cols)
    return w_m_inv @ spec @ w_n_inv.T


def compute_fft_spectrum(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered 2D DFT and `uint8` log-magnitude display spectrum."""
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    centered = np.fft.fftshift(np.fft.fft2(arr.astype(np.float64)))
    log_mag = np.log1p(np.abs(centered))
    max_val = float(log_mag.max())
    if max_val <= 0.0:
        disp = np.zeros_like(arr, dtype=np.uint8)
    else:
        disp = np.clip(np.rint(255.0 * log_mag / max_val), 0, 255).astype(
            np.uint8
        )
    return centered, disp


def apply_frequency_mask(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Filter `image` in the frequency domain using centered `mask` `[0, 1]`."""
    arr = np.asarray(image)
    msk = np.asarray(mask, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != msk.shape:
        raise ValueError(
            f"Image shape {arr.shape} must match 2D mask shape {msk.shape}."
        )
    fshift = np.fft.fftshift(np.fft.fft2(arr.astype(np.float64)))
    filtered_shift = fshift * msk
    spatial = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_shift)))
    return np.clip(np.rint(spatial), 0.0, 255.0).astype(np.uint8)


def homomorphic_filter(
    image: np.ndarray,
    gamma_low: float = 0.6,
    gamma_high: float = 1.4,
    cutoff: float = 30.0,
    c: float = 1.0,
) -> np.ndarray:
    """Log-domain frequency illumination normalization & reflectance boost.

    Transfer: `H(u,v) = (g_H - g_L) * (1 - exp(-c * D^2 / D0^2)) + g_L`.
    """
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D image, got {arr.shape}.")
    if cutoff <= 0.0:
        raise ValueError(f"cutoff must be > 0, got {cutoff}.")
    log_img = np.log1p(arr.astype(np.float64))
    fshift = np.fft.fftshift(np.fft.fft2(log_img))
    # Build Gaussian high-pass response via c scaling on cutoff
    eff_cutoff = cutoff / np.sqrt(max(2.0 * c, 1e-6))
    hpf = gaussian_frequency_mask(arr.shape, cutoff=eff_cutoff, highpass=True)
    h_hom = (gamma_high - gamma_low) * hpf + gamma_low
    spatial_log = np.real(np.fft.ifft2(np.fft.ifftshift(fshift * h_hom)))
    restored = np.expm1(np.clip(spatial_log, 0.0, np.log(256.0)))
    return np.clip(np.rint(restored), 0.0, 255.0).astype(np.uint8)
