"""Supplemental hand-calculated 3x3/5x5 examples with numerical assertions."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_sauvola
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio

from src.enhancement import convolve2d_numpy, histogram_equalization_numpy
from src.frequency import dft2_numpy, idft2_numpy
from src.frequency_masks import (
    ideal_frequency_mask, butterworth_frequency_mask, gaussian_frequency_mask,
)
from src.metrics import compute_iou, compute_mse, compute_psnr
from src.morphology import binary_erosion_numpy, binary_dilation_numpy
from src.restoration import alpha_trimmed_mean_filter_numpy, median_filter_numpy
from src.segmentation import (
    otsu_threshold_numpy, sobel_gradients_numpy, sauvola_threshold_numpy,
)

ROOT = Path(__file__).resolve().parents[1]


def checks() -> dict:
    """Return hand values and full-array reference error; fail on any mismatch."""
    evidence = {}

    def record(name, calculation, actual, expected, reference, tol=1e-9):
        """Assert hand calculation and independent full-array reference."""
        a, b = np.asarray(actual), np.asarray(expected)
        assert np.allclose(a, b, rtol=0, atol=tol), name + ' hand mismatch'
        assert reference <= tol, name + ' reference mismatch'
        evidence[name] = dict(calculation=calculation, hand_expected=b.tolist(),
                              actual=a.tolist(), max_abs_reference_error=float(reference),
                              tolerance=tol)

    def diff(x, y):
        """Max absolute error without unsigned subtraction overflow."""
        return float(np.max(np.abs(np.asarray(x, complex)-np.asarray(y, complex))))

    a = np.full((3, 3), 100, np.uint8)
    b = a.copy()
    b[1, 1] = 103
    record('MSE', 'One squared error 9 / 9 = 1.', compute_mse(a, b), 1,
           diff(compute_mse(a, b), mean_squared_error(a, b)))
    expected = 20*np.log10(255)
    record('PSNR', '10 log10(255^2 / 1).', compute_psnr(a, b), expected,
           diff(compute_psnr(a, b), peak_signal_noise_ratio(a, b, data_range=255)))
    m = np.array([[1, 1, 0], [0, 0, 0], [0, 0, 0]], np.uint8)
    p = np.array([[1, 0, 1], [0, 0, 0], [0, 0, 0]], np.uint8)
    # independent set reference (no ML dependency)
    intersection = len(set(np.flatnonzero(m)) & set(np.flatnonzero(p)))
    union = len(set(np.flatnonzero(m)) | set(np.flatnonzero(p)))
    record('IoU', 'Intersection 1, union 3.', compute_iou(m, p), 1/3,
           diff(compute_iou(m, p), intersection/union))
    patch = np.array([[0, 10, 20], [30, 40, 50], [60, 70, 255]], np.uint8)
    med = median_filter_numpy(patch, 3)
    record('Median', 'Sorted center window median = 40.', med[1, 1], 40,
           diff(med, ndimage.median_filter(patch, 3, mode='mirror')))
    alpha = alpha_trimmed_mean_filter_numpy(patch, 3, 2)
    ref = ndimage.generic_filter(patch.astype(float), lambda x: np.sort(x)[1:-1].mean(),
                                 size=3, mode='mirror')
    record('Alpha-trimmed', 'Remove 0 and 255; sum 10..70 = 280; /7 = 40.',
           alpha[1, 1], 40, diff(alpha, np.rint(ref)))
    kernel = np.ones((3, 3))/9
    conv = convolve2d_numpy(patch, kernel)
    cv = cv2.filter2D(patch.astype(float), -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    record('Convolution', 'Center sum 535 / 9.', conv[1, 1], 535/9, diff(conv, cv))
    he_in = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], np.uint8)
    he = histogram_equalization_numpy(he_in)
    record('Histogram equalization', 'CDF counts 3,6,9; scale (CDF-3)/6*255.',
           he[:, 0], [0, 128, 255], diff(he, cv2.equalizeHist(he_in)))
    constant = np.full((3, 3), 10, np.uint8)
    f = dft2_numpy(constant)
    expected_f = np.zeros((3, 3)); expected_f[0, 0] = 90
    record('DFT', 'DC = 9*10; other bins cancel.', np.abs(f), expected_f,
           diff(f, np.fft.fft2(constant)))
    rec = idft2_numpy(f)
    record('IDFT', 'DC/9 = 10 everywhere.', np.real(rec), constant,
           diff(rec, np.fft.ifft2(f)))
    # SciPy distance transform supplies an independent distance grid.
    center = np.ones((5, 5), bool); center[2, 2] = False
    d = ndimage.distance_transform_edt(center)
    for name, fn, ref_mask, hand in [
        ('Ideal', ideal_frequency_mask, (d <= 1).astype(float), [1, 1, 0]),
        ('Butterworth', butterworth_frequency_mask, 1/(1+d**4), [1, .5, .2]),
        ('Gaussian', gaussian_frequency_mask, np.exp(-d*d/2),
         [1, np.exp(-.5), np.exp(-1)])]:
        out = fn((5, 5), cutoff=1)
        record(name, 'D=0,1,sqrt(2); D0=1; Butterworth order=2.',
               [out[2, 2], out[2, 3], out[3, 3]], hand, diff(out, ref_mask))
    bimodal = np.array([[40, 40, 40], [40, 200, 200], [200, 200, 200]], np.uint8)
    t, mask = otsu_threshold_numpy(bimodal)
    cv_t, cv_mask = cv2.threshold(bimodal, 0, 1, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    record('Otsu', 'All 40..199 maximize variance; mean truncates to 119. OpenCV selects 40.',
           t, 119, diff(mask, cv_mask))
    step = np.tile(np.array([0, 0, 100], np.uint8), (3, 1))
    gx, gy, _ = sobel_gradients_numpy(step)
    cvx = cv2.Sobel(step, cv2.CV_64F, 1, 0, borderType=cv2.BORDER_REFLECT_101)
    cvy = cv2.Sobel(step, cv2.CV_64F, 0, 1, borderType=cv2.BORDER_REFLECT_101)
    record('Sobel', 'Center horizontal response = (1+2+1)*100=400; vertical=0.',
           [gx[1, 1], gy[1, 1]], [400, 0], max(diff(gx, cvx), diff(gy, cvy)))
    dark = np.full((3, 3), 100, np.uint8); dark[1, 1] = 0
    sauvola = sauvola_threshold_numpy(dark, 3, .2, 128)
    # mu=800/9, sigma=sqrt(8*10000/9-mu^2); threshold ~75, center 0 < threshold.
    ref_s = dark < threshold_sauvola(dark, window_size=3, k=.2, r=128)
    record('Sauvola', 'Center mean 800/9, std sqrt(80000/9-mean^2); 0<T.',
           sauvola[1, 1], 1, diff(sauvola, ref_s))
    dot = np.zeros((5, 5), np.uint8); dot[2, 2] = 1
    se = np.ones((3, 3), np.uint8)
    dil = binary_dilation_numpy(dot); ero = binary_erosion_numpy(dot)
    record('Dilation', 'One central dot expands to 3x3 = 9 pixels.', dil.sum(), 9,
           diff(dil, cv2.dilate(dot, se, borderType=cv2.BORDER_CONSTANT, borderValue=0)))
    record('Erosion', 'No complete 3x3 foreground window; zero pixels.', ero.sum(), 0,
           diff(ero, cv2.erode(dot, se, borderType=cv2.BORDER_CONSTANT, borderValue=1)))
    return evidence


def main():
    """Persist real numerical evidence only if every check passes."""
    evidence = checks()
    out = ROOT / 'experiments/results/supplementary'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'patch_verification.json').write_text(json.dumps(evidence, indent=2))
    print(f'{len(evidence)} hand calculations and reference checks passed.')


if __name__ == '__main__':
    main()
