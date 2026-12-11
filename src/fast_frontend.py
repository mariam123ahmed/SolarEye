"""Runtime-optimised front end for Pipeline E (Bonus 5), opt-in via config.

Three changes to the frequency and enhancement stages, each benchmarked separately:
1. `notch_mask_cached`: the busbar notch mask depends only on image shape and two
   parameters, so it is built once per shape instead of once per image (exact).
2. `notch_filter_rfft`: the notch mask is even-symmetric about the centred origin,
   so filtering a real image only needs the half spectrum (numpy rfft2 / irfft2).
   Results differ from the full complex FFT by float rounding only.
3. `flatten_illumination_f32` (optional): Gaussian background in float32 instead of
   float64. Not bit-exact; kept off unless verification shows identical masks.
Equivalence is verified on real images by experiments/m04_improve/benchmark.py.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from src.frequency_masks import vertical_axis_notch_mask


@lru_cache(maxsize=8)
def notch_mask_cached(shape: tuple[int, int], dc_radius: float,
                      half_width: float) -> np.ndarray:
    """Return a read-only cached centred notch mask for `shape`."""
    mask = vertical_axis_notch_mask(shape, dc_preserve_radius=dc_radius,
                                    half_width=half_width)
    mask.setflags(write=False)
    return mask


@lru_cache(maxsize=8)
def _rfft_mask(shape: tuple[int, int], dc_radius: float, half_width: float) -> np.ndarray:
    """Uncentred half-spectrum version of the cached notch mask (for rfft2 layout)."""
    full = np.fft.ifftshift(notch_mask_cached(shape, dc_radius, half_width))
    half = np.ascontiguousarray(full[:, : shape[1] // 2 + 1])
    half.setflags(write=False)
    return half


def notch_filter_rfft(image: np.ndarray, dc_radius: float = 8.0,
                      half_width: float = 2.5) -> np.ndarray:
    """Apply the busbar notch with a real FFT; uint8 in, uint8 out."""
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected nonempty 2D image.")
    spectrum = np.fft.rfft2(image.astype(np.float64))
    spectrum *= _rfft_mask(image.shape, float(dc_radius), float(half_width))
    spatial = np.fft.irfft2(spectrum, s=image.shape)
    return np.clip(np.rint(spatial), 0.0, 255.0).astype(np.uint8)


def flatten_illumination_f32(image: np.ndarray, sigma: float = 35.0,
                             target_mean: float = 180.0) -> np.ndarray:
    """float32 variant of src.enhancement.flatten_illumination (not bit-exact)."""
    arr = image.astype(np.float32)
    bg = cv2.GaussianBlur(arr, (0, 0), sigmaX=float(sigma),
                          borderType=cv2.BORDER_REFLECT_101)
    normalized = arr / np.maximum(bg, 1.0) * np.float32(target_mean)
    return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)
