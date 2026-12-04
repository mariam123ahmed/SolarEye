"""2D Frequency-domain transfer-function masks (Milestone 3).

Owner: Mariam (Member 1 — Tech Lead, Metrics & Frequency Processing).
Pure NumPy implementations of Ideal, Butterworth, Gaussian, and Notch/
Band-Reject frequency-domain transfer functions centered at `(M // 2, N // 2)`.
"""

from __future__ import annotations

import numpy as np


def _centered_distance_grid(shape: tuple[int, int]) -> np.ndarray:
    """Compute Euclidean distance `D(u, v)` from spectrum center `(M//2, N//2)`."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"Expected positive 2D shape (M, N), got {shape}.")
    rows, cols = int(shape[0]), int(shape[1])
    u = np.arange(rows, dtype=np.float64) - (rows // 2)
    v = np.arange(cols, dtype=np.float64) - (cols // 2)
    return np.hypot(u[:, None], v[None, :])


def ideal_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    highpass: bool = False,
) -> np.ndarray:
    """Generate a centered 2D Ideal LP or HP frequency mask in `[0.0, 1.0]`.

    Formula: `D(u, v) = sqrt((u - M//2)^2 + (v - N//2)^2)`.
    LPF: `1.0` where `D <= cutoff` else `0.0`; HPF: `1.0 - LPF`.
    """
    if cutoff <= 0.0:
        raise ValueError(f"cutoff D0 must be > 0, got {cutoff}.")
    dist = _centered_distance_grid(shape)
    lpf = (dist <= float(cutoff)).astype(np.float64)
    return (1.0 - lpf) if highpass else lpf


def butterworth_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    order: int = 2,
    highpass: bool = False,
) -> np.ndarray:
    """Generate a centered 2D Butterworth LP or HP mask in `[0.0, 1.0]`.

    LPF Formula: `H(u, v) = 1 / (1 + (D(u, v) / D0) ** (2 * n))`.
    HPF Formula: `H(u, v) = 1 / (1 + (D0 / D(u, v)) ** (2 * n))` (`0.0` at DC).
    """
    if cutoff <= 0.0:
        raise ValueError(f"cutoff D0 must be > 0, got {cutoff}.")
    if order < 1:
        raise ValueError(f"Butterworth order n must be >= 1, got {order}.")
    dist = _centered_distance_grid(shape)
    power = 2 * int(order)
    if not highpass:
        return 1.0 / (1.0 + (dist / float(cutoff)) ** power)
    hpf = np.zeros_like(dist, dtype=np.float64)
    nz = dist > 0.0
    hpf[nz] = 1.0 / (1.0 + (float(cutoff) / dist[nz]) ** power)
    return hpf


def gaussian_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    highpass: bool = False,
) -> np.ndarray:
    """Generate a centered 2D Gaussian LP or HP mask in `[0.0, 1.0]`.

    LPF Formula: `H(u, v) = exp(-(D(u, v)^2) / (2 * D0^2))`.
    """
    if cutoff <= 0.0:
        raise ValueError(f"cutoff D0 must be > 0, got {cutoff}.")
    dist = _centered_distance_grid(shape)
    lpf = np.exp(-(dist ** 2) / (2.0 * (float(cutoff) ** 2)))
    return (1.0 - lpf) if highpass else lpf


def ideal_lowpass_mask(
    shape: tuple[int, int],
    cutoff: float,
) -> np.ndarray:
    """Convenience wrapper returning centered 2D Ideal Low-Pass mask."""
    return ideal_frequency_mask(shape, cutoff=cutoff, highpass=False)


def ideal_highpass_mask(
    shape: tuple[int, int],
    cutoff: float,
) -> np.ndarray:
    """Convenience wrapper returning centered 2D Ideal High-Pass mask."""
    return ideal_frequency_mask(shape, cutoff=cutoff, highpass=True)


def butterworth_lowpass_mask(
    shape: tuple[int, int],
    cutoff: float,
    order: int = 2,
) -> np.ndarray:
    """Convenience wrapper returning centered 2D Butterworth LP mask."""
    return butterworth_frequency_mask(
        shape, cutoff=cutoff, order=order, highpass=False
    )


def butterworth_highpass_mask(
    shape: tuple[int, int],
    cutoff: float,
    order: int = 2,
) -> np.ndarray:
    """Convenience wrapper returning centered 2D Butterworth HP mask."""
    return butterworth_frequency_mask(
        shape, cutoff=cutoff, order=order, highpass=True
    )


def gaussian_bandreject_mask(
    shape: tuple[int, int],
    centers: list[tuple[int, int]],
    bandwidth: float = 5.0,
) -> np.ndarray:
    """Symmetric Gaussian notch-reject mask for periodic EL busbar suppression.

    `centers` holds offsets `(du, dv)` from DC center `(M//2, N//2)`. Both
    `(+du, +dv)` and its conjugate mirror `(-du, -dv)` are attenuated.
    """
    if bandwidth <= 0.0:
        raise ValueError(f"bandwidth must be > 0, got {bandwidth}.")
    rows, cols = int(shape[0]), int(shape[1])
    u = np.arange(rows, dtype=np.float64) - (rows // 2)
    v = np.arange(cols, dtype=np.float64) - (cols // 2)
    uu = u[:, None]
    vv = v[None, :]
    mask = np.ones((rows, cols), dtype=np.float64)
    denom = 2.0 * (float(bandwidth) ** 2)
    for du, dv in centers:
        d_pos2 = (uu - du) ** 2 + (vv - dv) ** 2
        d_neg2 = (uu + du) ** 2 + (vv + dv) ** 2
        mask *= (1.0 - np.exp(-d_pos2 / denom)) * (1.0 - np.exp(-d_neg2 / denom))
    return mask


def vertical_axis_notch_mask(
    shape: tuple[int, int],
    dc_preserve_radius: float = 8.0,
    half_width: float = 2.5,
) -> np.ndarray:
    """Attenuate vertical harmonic axis (`v ~ 0`, periodic horizontal busbars).

    Preserves the low-frequency DC circle (`D <= dc_preserve_radius`) so
    global cell illumination is retained while suppressing periodic horizontal
    busbar harmonics along the centered `v = 0` frequency axis.
    """
    rows, cols = int(shape[0]), int(shape[1])
    u = np.arange(rows, dtype=np.float64) - (rows // 2)
    v = np.arange(cols, dtype=np.float64) - (cols // 2)
    dist = np.hypot(u[:, None], v[None, :])
    v_band = np.exp(-((v[None, :]) ** 2) / (2.0 * (float(half_width) ** 2)))
    notch = 1.0 - v_band * (dist > float(dc_preserve_radius))
    return np.clip(notch, 0.0, 1.0)
