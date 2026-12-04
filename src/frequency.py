"""Frequency-domain filtering: DFT, centred spectrum and frequency filters.

The DFT itself is computed with NumPy's ``np.fft`` (implementing an FFT by hand
is not a course requirement).  The frequency-domain filters (ideal,
Butterworth, Gaussian low-pass and high-pass) are constructed in NumPy from
their analytic formulas, applied to the centred spectrum, and the result is
inverted.  The Butterworth low-pass is also implemented as a hand-written
function so that it can be checked against a reference formula.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
#  DFT and centred spectrum
# --------------------------------------------------------------------------- #
def dft2(img: np.ndarray) -> np.ndarray:
    """2-D DFT (complex) of a real image, using NumPy's FFT."""
    return np.fft.fft2(img.astype(np.float64))


def idft2(spec: np.ndarray) -> np.ndarray:
    """Inverse 2-D DFT, returning the real part clipped to 8-bit range."""
    out = np.fft.ifft2(spec).real
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def centered_spectrum(img: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum, suitable for display."""
    spec = dft2(img)
    mag = np.abs(np.fft.fftshift(spec))
    return np.log1p(mag)


# --------------------------------------------------------------------------- #
#  Distance map (used by every filter)
# --------------------------------------------------------------------------- #
def distance_grid(shape: tuple[int, int]) -> np.ndarray:
    """Euclidean distance from the centred origin for every pixel."""
    h, w = shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    return np.sqrt((y - cy) ** 2 + (x - cx) ** 2)


# --------------------------------------------------------------------------- #
#  Low-pass filters
# --------------------------------------------------------------------------- #
def ideal_lowpass(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Ideal low-pass: 1 inside radius ``d0``, 0 outside."""
    return (distance_grid(shape) <= d0).astype(np.float64)


def butterworth_lowpass(shape: tuple[int, int], d0: float, n: int = 2) -> np.ndarray:
    """Butterworth low-pass of order ``n`` and cutoff ``d0`` (smoother transition; ringing is still possible)."""
    d = distance_grid(shape)
    return 1.0 / (1.0 + (d / d0) ** (2 * n))


def gaussian_lowpass(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Gaussian low-pass with cutoff (std) ``d0``."""
    d = distance_grid(shape)
    return np.exp(-(d ** 2) / (2.0 * d0 ** 2))


# --------------------------------------------------------------------------- #
#  High-pass filters (1 - low-pass)
# --------------------------------------------------------------------------- #
def ideal_highpass(shape, d0):
    return 1.0 - ideal_lowpass(shape, d0)


def butterworth_highpass(shape, d0, n=2):
    return 1.0 - butterworth_lowpass(shape, d0, n)


def gaussian_highpass(shape, d0):
    return 1.0 - gaussian_lowpass(shape, d0)


# --------------------------------------------------------------------------- #
#  Apply a frequency-domain filter
# --------------------------------------------------------------------------- #
def apply_frequency_filter(img: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Apply a centred filter to ``img`` and return the filtered image.

    ``filt`` must be a centred array (origin at the centre) the same shape as
    the image.  We shift the spectrum, multiply, unshift and invert.
    """
    spec = dft2(img)
    spec_shifted = np.fft.fftshift(spec)
    filtered = spec_shifted * filt
    return idft2(np.fft.ifftshift(filtered))


# Dispatch tables for the experiment harness
LOWPASS = {
    "ideal": ideal_lowpass,
    "butterworth": butterworth_lowpass,
    "gaussian": gaussian_lowpass,
}
HIGHPASS = {
    "ideal": ideal_highpass,
    "butterworth": butterworth_highpass,
    "gaussian": gaussian_highpass,
}
