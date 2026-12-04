"""Unit tests for `src/restoration.py` (Owner: Fatma — Member 2)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np
from scipy import ndimage

from src.restoration import (
    alpha_trimmed_mean_filter_numpy,
    bilateral_denoise,
    gaussian_filter_spatial,
    max_filter_spatial,
    mean_filter_spatial,
    median_filter_numpy,
    midpoint_filter_spatial,
    min_filter_spatial,
    wiener_filter_numpy,
)


class TestRestoration(unittest.TestCase):
    """Verify median, alpha-trimmed, order-stat, and Wiener restoration."""

    def test_median_filter_removes_spike_and_matches_scipy(self) -> None:
        """NumPy 3x3 median must remove 255 spike and match scipy reflect."""
        patch = np.full((5, 5), 100, dtype=np.uint8)
        patch[2, 2] = 255
        denoised = median_filter_numpy(patch, ksize=3, border_mode="reflect")
        self.assertEqual(int(denoised[2, 2]), 100)

        rng = np.random.default_rng(42)
        noisy = rng.integers(0, 256, size=(24, 24), dtype=np.uint8)
        med_np = median_filter_numpy(noisy, ksize=3, border_mode="reflect")
        # scipy 'mirror' (dcb|abcd|cba) matches np.pad(mode='reflect') / BORDER_REFLECT_101
        med_sp = ndimage.median_filter(noisy, size=3, mode="mirror")
        self.assertTrue(np.array_equal(med_np, med_sp))

        # Interior matches cv2.medianBlur exactly (cv2 uses BORDER_REPLICATE)
        med_rep = median_filter_numpy(noisy, ksize=3, border_mode="replicate")
        med_cv = cv2.medianBlur(noisy, 3)
        self.assertTrue(np.array_equal(med_rep, med_cv))

    def test_alpha_trimmed_mean_rejects_salt_and_pepper_pair(self) -> None:
        """With d=2 on 3x3 window, discarding min(0) & max(255) recovers 100."""
        patch = np.full((5, 5), 100, dtype=np.uint8)
        patch[1, 1] = 0
        patch[3, 3] = 255
        denoised = alpha_trimmed_mean_filter_numpy(patch, ksize=3, d=2)
        self.assertEqual(int(denoised[2, 2]), 100)

    def test_order_stat_gaussian_bilateral_and_wiener(self) -> None:
        """Mean, min, max, midpoint, Gaussian, bilateral, Wiener run cleanly."""
        img = np.full((16, 16), 120, dtype=np.uint8)
        img[8, 8] = 255
        self.assertEqual(int(min_filter_spatial(img, 3)[8, 8]), 120)
        self.assertEqual(int(max_filter_spatial(img, 3)[7, 7]), 255)
        self.assertEqual(mean_filter_spatial(img, 3).shape, (16, 16))
        self.assertEqual(midpoint_filter_spatial(img, 3).shape, (16, 16))
        self.assertEqual(gaussian_filter_spatial(img, 5, 1.0).shape, (16, 16))
        self.assertEqual(bilateral_denoise(img, 5, 25.0, 5.0).shape, (16, 16))
        psf = np.ones((3, 3), dtype=np.float64) / 9.0
        self.assertEqual(wiener_filter_numpy(img, psf, 0.01).shape, (16, 16))


if __name__ == "__main__":
    unittest.main()
