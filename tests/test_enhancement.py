"""Unit tests for `src/enhancement.py` (Owner: Fatima — Member 3)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.enhancement import (
    apply_clahe,
    apply_contrast_stretching,
    apply_gamma_correction,
    apply_gradient_sharpening,
    apply_laplacian_sharpening,
    apply_log_transform,
    apply_mean_smoothing,
    apply_negative,
    apply_unsharp_mask,
    convolve2d_numpy,
    flatten_illumination,
    histogram_equalization_numpy,
    histogram_matching,
)


class TestEnhancement(unittest.TestCase):
    """Verify NumPy convolution, border parity, and histogram equalization."""

    def test_convolve2d_matches_opencv_reflect101(self) -> None:
        """NumPy 2D convolution must match cv2.filter2D BORDER_REFLECT_101."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
        kernel = np.array(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=np.float64,
        ) / 16.0
        np_out = convolve2d_numpy(img, kernel, border_mode="reflect")
        cv_out = cv2.filter2D(
            img.astype(np.float64),
            ddepth=cv2.CV_64F,
            kernel=kernel,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertLess(float(np.max(np.abs(np_out - cv_out))), 1e-10)

    def test_convolve2d_identity_kernel_reflect(self) -> None:
        """3x3 delta kernel must reproduce input array identically."""
        img = np.arange(25, dtype=np.uint8).reshape(5, 5)
        kernel = np.zeros((3, 3), dtype=np.float64)
        kernel[1, 1] = 1.0
        out = convolve2d_numpy(img, kernel, border_mode="reflect")
        self.assertTrue(np.allclose(out, img.astype(np.float64)))

    def test_histogram_equalization_matches_opencv(self) -> None:
        """NumPy histogram equalization must match cv2.equalizeHist."""
        rng = np.random.default_rng(42)
        patch = rng.integers(60, 180, size=(32, 32), dtype=np.uint8)
        eq_np = histogram_equalization_numpy(patch)
        eq_cv = cv2.equalizeHist(patch)
        self.assertTrue(np.array_equal(eq_np, eq_cv))

    def test_point_and_spatial_ops_on_constant_and_small_images(self) -> None:
        """Point transforms, smoothing, and sharpening handle edge images."""
        const = np.full((5, 5), 100, dtype=np.uint8)
        self.assertEqual(int(apply_negative(const)[0, 0]), 155)
        self.assertEqual(apply_log_transform(const).dtype, np.uint8)
        self.assertGreater(int(apply_gamma_correction(const, 0.5)[0, 0]), 100)
        self.assertTrue(np.array_equal(apply_contrast_stretching(const), const))
        self.assertEqual(apply_clahe(const).shape, (5, 5))
        self.assertEqual(apply_mean_smoothing(const, 3).shape, (5, 5))
        self.assertEqual(apply_laplacian_sharpening(const).shape, (5, 5))
        self.assertEqual(apply_gradient_sharpening(const).shape, (5, 5))
        self.assertEqual(apply_unsharp_mask(const).shape, (5, 5))
        self.assertEqual(flatten_illumination(const).shape, (5, 5))
        matched = histogram_matching(const, np.full((5, 5), 180, dtype=np.uint8))
        self.assertEqual(matched.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
