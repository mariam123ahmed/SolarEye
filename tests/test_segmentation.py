"""Unit tests for `src/segmentation.py` (Owner: Habiba — Member 4)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.segmentation import (
    adaptive_threshold_dark,
    detect_lines_hough,
    extract_active_cell_roi,
    laplacian_edges,
    line_point_response,
    log_edges,
    otsu_threshold_numpy,
    prewitt_edges,
    roberts_edges,
    sauvola_threshold_numpy,
    sobel_gradients_numpy,
    suppress_horizontal_busbars,
)


class TestSegmentation(unittest.TestCase):
    """Verify Otsu, Sobel, Sauvola, ROI extraction, and edge detectors."""

    def test_otsu_separates_bimodal_dark_defect_patch(self) -> None:
        """Otsu must cleanly isolate dark 40-intensity block from 210 silicon."""
        img = np.full((16, 16), 210, dtype=np.uint8)
        img[4:12, 4:12] = 40
        thresh, mask = otsu_threshold_numpy(img, dark_defects=True)
        self.assertGreater(thresh, 40)
        self.assertLess(thresh, 210)
        self.assertEqual(int(mask[6, 6]), 1)
        self.assertEqual(int(mask[0, 0]), 0)

    def test_otsu_matches_opencv_on_textured_array(self) -> None:
        """Pure NumPy Otsu mask must match OpenCV THRESH_OTSU exactly."""
        rng = np.random.default_rng(42)
        bg = rng.normal(200, 18, (64, 64))
        bg[20:36, 16:48] = rng.normal(75, 12, (16, 32))
        img = np.clip(np.rint(bg), 0, 255).astype(np.uint8)

        t_np, mask_np = otsu_threshold_numpy(img, dark_defects=True)
        t_cv, mask_inv = cv2.threshold(
            img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        self.assertLessEqual(abs(t_np - int(t_cv)), 6)
        self.assertTrue(np.array_equal(mask_np, mask_inv))

    def test_sobel_matches_opencv_and_highlights_vertical_edge(self) -> None:
        """NumPy Sobel gradients must match cv2.Sobel(CV_64F, BORDER_REFLECT_101)."""
        img = np.zeros((16, 16), dtype=np.uint8)
        img[:, 8:] = 200
        gx, gy, mag = sobel_gradients_numpy(img)
        cv_gx = cv2.Sobel(
            img, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101
        )
        cv_gy = cv2.Sobel(
            img, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101
        )
        self.assertLess(float(np.max(np.abs(gx - cv_gx))), 1e-10)
        self.assertLess(float(np.max(np.abs(gy - cv_gy))), 1e-10)
        self.assertGreater(float(np.abs(gx[:, 7:9]).max()), 0.0)
        self.assertEqual(mag.shape, img.shape)

    def test_sauvola_and_adaptive_recover_crack_under_gradient(self) -> None:
        """Sauvola and adaptive thresholding detect dark defect under shading."""
        grad = np.tile(np.linspace(80, 220, 32, dtype=np.uint8), (32, 1))
        grad[12:16, 8:24] = 30
        mask_s = sauvola_threshold_numpy(grad, window_size=15, k=0.2)
        mask_a = adaptive_threshold_dark(grad, block_size=15, c_offset=10.0)
        self.assertEqual(int(mask_s[14, 16]), 1)
        self.assertEqual(int(mask_a[14, 16]), 1)

    def test_edges_hough_roi_and_busbar_suppression(self) -> None:
        """Verify Roberts/Prewitt/Laplacian/LoG/Hough/ROI and busbar filter."""
        img = np.full((64, 64), 210, dtype=np.uint8)
        img[:5, :] = 10
        img[-5:, :] = 10
        img[:, :5] = 10
        img[:, -5:] = 10
        img[30:32, 10:54] = 120  # Thin horizontal line
        self.assertEqual(roberts_edges(img).shape, (64, 64))
        self.assertEqual(prewitt_edges(img).shape, (64, 64))
        self.assertEqual(laplacian_edges(img).shape, (64, 64))
        self.assertEqual(log_edges(img, sigma=1.0).shape, (64, 64))
        self.assertEqual(line_point_response(img, "horizontal").shape, (64, 64))

        roi = extract_active_cell_roi(img, border_margin=5, keep_top_k=1)
        self.assertEqual(int(roi[0, 0]), 0)
        self.assertEqual(int(roi[32, 32]), 1)

        mask_bus = np.zeros((64, 64), dtype=np.uint8)
        mask_bus[30:32, 10:56] = 1  # Horizontal busbar: w=46, h=2
        mask_bus[15:25, 15:25] = 1  # Compact spot
        cleaned = suppress_horizontal_busbars(mask_bus, min_aspect=8.0, min_length_px=30)
        self.assertEqual(int(cleaned[31, 30]), 0)
        self.assertEqual(int(cleaned[20, 20]), 1)

        edge_bin = np.zeros((64, 64), dtype=np.uint8)
        edge_bin[30, 8:56] = 1
        lines = detect_lines_hough(edge_bin, threshold=15, min_line_length=20)
        self.assertGreaterEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
