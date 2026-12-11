"""Execute all hand-worked numerical examples and NumPy vs library parity checks.

Covers every member's >=2 core NumPy operations (Mariam, Fatma, Fatima, Habiba)
and writes structured verified outputs to `experiments/results/hand_math_verification.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import add_gaussian_noise, add_salt_pepper_noise
from src.enhancement import convolve2d_numpy, histogram_equalization_numpy
from src.frequency import dft2_numpy, idft2_numpy
from src.frequency_masks import (
    butterworth_frequency_mask,
    gaussian_frequency_mask,
    ideal_frequency_mask,
)
from src.metrics import (
    compute_area_error,
    compute_count_error,
    compute_dice,
    compute_iou,
    compute_mse,
    compute_precision_recall,
    compute_psnr,
)
from src.morphology import binary_dilation_numpy, binary_erosion_numpy
from src.restoration import alpha_trimmed_mean_filter_numpy, median_filter_numpy
from src.segmentation import otsu_threshold_numpy, sobel_gradients_numpy


def main() -> None:
    """Run all hand-worked verification checks and save JSON summary."""
    results: dict[str, dict] = {}

    # 1. Mariam (M1): MSE, PSNR, IoU, Dice, P/R, Ideal & Butterworth masks
    a = np.full((4, 4), 100, dtype=np.uint8)
    b = a.copy()
    b[0, :2] = 104  # diff^2 = 16+16 = 32 -> MSE = 32/16 = 2.0
    mse_val = compute_mse(a, b)
    psnr_val = compute_psnr(a, b)
    sk_mse = float(mean_squared_error(a, b))
    sk_psnr = float(peak_signal_noise_ratio(a, b, data_range=255))

    m_gt = np.array(
        [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8
    )
    m_pr = np.array(
        [[1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8
    )
    prec, rec = compute_precision_recall(m_pr, m_gt)
    ideal_5 = ideal_frequency_mask((5, 5), cutoff=1.5, highpass=False)
    butt_5 = butterworth_frequency_mask((5, 5), cutoff=1.5, order=2, highpass=False)
    gauss_5 = gaussian_frequency_mask((5, 5), cutoff=1.5, highpass=False)
    results["Mariam_Metrics_FreqMasks"] = {
        "mse_4x4": mse_val,
        "skimage_mse_diff": abs(mse_val - sk_mse),
        "psnr_4x4": psnr_val,
        "skimage_psnr_diff": abs(psnr_val - sk_psnr),
        "psnr_identical": str(compute_psnr(a, a)),
        "iou_4x4": compute_iou(m_pr, m_gt),
        "dice_4x4": compute_dice(m_pr, m_gt),
        "precision_4x4": prec,
        "recall_4x4": rec,
        "empty_mask_iou": compute_iou(np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)),
        "area_err_pct_4x4": compute_area_error(m_pr, m_gt),
        "count_err_4x4": compute_count_error(m_pr, m_gt),
        "ideal_5x5_d0_1.5": ideal_5.tolist(),
        "butterworth_5x5_d0_1.5_n2": np.round(butt_5, 4).tolist(),
        "gaussian_5x5_d0_1.5": np.round(gauss_5, 4).tolist(),
    }

    # 2. Fatma (M2): Noise, Median, Alpha-Trimmed, 2D DFT/IDFT
    const_64 = np.full((64, 64), 128, dtype=np.uint8)
    g_noisy = add_gaussian_noise(const_64, sigma=15.0, seed=42)
    sp_noisy = add_salt_pepper_noise(const_64, density=0.05, seed=42)

    patch_sp = np.full((5, 5), 100, dtype=np.uint8)
    patch_sp[2, 2] = 255
    med_np = median_filter_numpy(patch_sp, ksize=3)
    med_sp = median_filter(patch_sp, size=3, mode="mirror")

    patch_pair = patch_sp.copy()
    patch_pair[2, 1] = 0
    alpha_np = alpha_trimmed_mean_filter_numpy(patch_pair, ksize=3, d=2)

    dft_in = np.array(
        [[10, 20, 30, 40], [10, 20, 30, 40], [10, 20, 30, 40], [10, 20, 30, 40]],
        dtype=np.float64,
    )
    f_np = dft2_numpy(dft_in)
    f_fft2 = np.fft.fft2(dft_in)
    rec_np = idft2_numpy(f_np)
    results["Fatma_Noise_Restoration_DFT"] = {
        "gauss_s15_emp_mean": round(float(g_noisy.mean()), 4),
        "gauss_s15_emp_std": round(float(g_noisy.std()), 4),
        "sp_0.05_salt_frac": round(float((sp_noisy == 255).mean()), 5),
        "sp_0.05_pepper_frac": round(float((sp_noisy == 0).mean()), 5),
        "median_center_spike_255": int(med_np[2, 2]),
        "median_parity_scipy_mirror": bool(np.array_equal(med_np, med_sp)),
        "alpha_trimmed_center_0_255_d2": int(alpha_np[2, 2]),
        "dft_dc_real": round(float(np.real(f_np[0, 0])), 6),
        "dft_dc_imag": round(float(np.imag(f_np[0, 0])), 6),
        "dft_max_abs_diff_vs_fft2": float(np.max(np.abs(f_np - f_fft2))),
        "idft_roundtrip_max_err": float(np.max(np.abs(rec_np - dft_in))),
    }

    # 3. Fatima (M3): convolve2d_numpy & histogram_equalization_numpy
    conv_in = np.array(
        [[10, 20, 30, 40], [50, 60, 70, 80], [90, 100, 110, 120], [130, 140, 150, 160]],
        dtype=np.float64,
    )
    ker = np.ones((3, 3), dtype=np.float64) / 9.0
    c_np = convolve2d_numpy(conv_in, ker, border_mode="reflect")
    c_cv = cv2.filter2D(
        conv_in, ddepth=cv2.CV_64F, kernel=ker[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101
    )

    he_in = (
        np.array([[0, 0, 1, 1], [1, 1, 2, 2], [2, 3, 3, 4], [4, 5, 6, 7]], dtype=np.uint8)
        * 30
    )
    he_np = histogram_equalization_numpy(he_in)
    he_cv = cv2.equalizeHist(he_in)
    results["Fatima_Conv_HistEq"] = {
        "conv_top_left_corner": round(float(c_np[0, 0]), 6),
        "conv_center_1_1": round(float(c_np[1, 1]), 6),
        "conv_max_diff_vs_cv2_reflect101": float(np.max(np.abs(c_np - c_cv))),
        "he_numpy_4x4": he_np.tolist(),
        "he_cv2_4x4": he_cv.tolist(),
        "he_max_abs_diff_vs_cv2_u8": int(np.max(np.abs(he_np.astype(int) - he_cv.astype(int)))),
    }

    # 4. Habiba (M4): Otsu, Sobel, Binary Erosion & Dilation
    bimodal = np.array(
        [[40, 40, 200, 200], [40, 40, 200, 200], [40, 40, 200, 200], [40, 40, 200, 200]],
        dtype=np.uint8,
    )
    # Use textured uint8 for exact cv2 parity too
    rng = np.random.default_rng(42)
    tex = np.where(rng.random((64, 64)) > 0.35, 190, 50).astype(np.uint8)
    t_np, _ = otsu_threshold_numpy(bimodal, dark_defects=True)
    t_tex_np, m_tex_np = otsu_threshold_numpy(tex, dark_defects=True)
    t_tex_cv, m_tex_cv_inv = cv2.threshold(tex, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    step = np.zeros((5, 5), dtype=np.uint8)
    step[:, 3:] = 100
    gx_np, gy_np, mag_np = sobel_gradients_numpy(step)
    gx_cv = cv2.Sobel(step.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv = cv2.Sobel(step.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)

    m5 = np.zeros((5, 5), dtype=np.uint8)
    m5[0, 0] = 1  # isolated 1-px noise dot
    m5[2, 0:2] = 1
    m5[2, 3:5] = 1  # 1-px crack gap at (2, 2)
    er = binary_erosion_numpy(m5, ksize=3, shape="rect")
    dl = binary_dilation_numpy(m5, ksize=3, shape="rect")
    se = np.ones((3, 3), dtype=np.uint8)
    er_cv = cv2.erode(m5, se, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    dl_cv = cv2.dilate(m5, se, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    results["Habiba_Otsu_Sobel_Morph"] = {
        "otsu_bimodal_threshold": int(t_np),
        "otsu_tex_numpy": int(t_tex_np),
        "otsu_tex_cv2": int(t_tex_cv),
        "otsu_tex_mask_parity": bool(np.array_equal(m_tex_np, m_tex_cv_inv)),
        "sobel_step_gx_row2": gx_np[2].tolist(),
        "sobel_gx_max_diff_vs_cv2": float(np.max(np.abs(gx_np - gx_cv))),
        "sobel_gy_max_diff_vs_cv2": float(np.max(np.abs(gy_np - gy_cv))),
        "erosion_noise_dot_sum": int(er.sum()),
        "dilation_crack_bridge_center": int(dl[2, 2]),
        "erosion_exact_parity_cv2": bool(np.array_equal(er, er_cv)),
        "dilation_exact_parity_cv2": bool(np.array_equal(dl, dl_cv)),
    }

    out_p = ROOT / "experiments" / "results" / "hand_math_verification.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
