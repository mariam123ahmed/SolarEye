"""Unit tests for `src/morphology.py` (Owner: Habiba — Member 4)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.morphology import (
    binary_dilation_numpy,
    binary_erosion_numpy,
    boundary_extraction,
    classify_cell_status,
    connect_broken_cracks,
    fill_holes,
    morph_closing,
    morph_opening,
    morphological_open_close,
    quantify_defects,
    remove_small_components,
)


class TestMorphology(unittest.TestCase):
    """Verify M2 & M3 NumPy morphology, OpenCV parity, and quantification."""

    def test_erosion_and_dilation_hand_worked_5x5(self) -> None:
        """3x3 erosion clears isolated pixel; 3x3 dilation bridges 1px gap."""
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[2, 2] = 1
        self.assertEqual(int(binary_erosion_numpy(mask, 3, "rect").sum()), 0)

        gapped = np.zeros((5, 5), dtype=np.uint8)
        gapped[2, 1] = 1
        gapped[2, 3] = 1
        self.assertEqual(int(binary_dilation_numpy(gapped, 3, "rect")[2, 2]), 1)

    def test_numpy_erosion_dilation_opening_closing_match_opencv(self) -> None:
        """Pure NumPy erosion/dilation/opening/closing match OpenCV."""
        rng = np.random.default_rng(42)
        mask = (rng.random((24, 24)) > 0.72).astype(np.uint8)
        for shape_str, cv_shape in (
            ("rect", cv2.MORPH_RECT),
            ("cross", cv2.MORPH_CROSS),
            ("ellipse", cv2.MORPH_ELLIPSE),
        ):
            kernel = cv2.getStructuringElement(cv_shape, (3, 3))
            self.assertTrue(
                np.array_equal(
                    binary_erosion_numpy(mask, 3, shape_str),
                    cv2.erode(mask, kernel),
                )
            )
            self.assertTrue(
                np.array_equal(
                    binary_dilation_numpy(mask, 3, shape_str),
                    cv2.dilate(mask, kernel),
                )
            )
            self.assertTrue(
                np.array_equal(
                    morph_opening(mask, 3, shape_str),
                    cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel),
                )
            )
            self.assertTrue(
                np.array_equal(
                    morph_closing(mask, 3, shape_str),
                    cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel),
                )
            )

    def test_hole_fill_pruning_boundary_and_quantification(self) -> None:
        """Verify hole filling, pruning, boundary, centroids, and triage."""
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[1, 1] = 1
        mask[6:14, 6:14] = 1
        mask[9:11, 9:11] = 0  # interior hole
        filled = fill_holes(mask)
        self.assertEqual(int(filled[10, 10]), 1)

        pruned = remove_small_components(filled, min_area_px=10)
        self.assertEqual(int(pruned[1, 1]), 0)
        self.assertEqual(int(pruned[10, 10]), 1)

        oc = morphological_open_close(mask, 3, 3, "rect")
        self.assertEqual(oc.shape, mask.shape)
        self.assertEqual(connect_broken_cracks(mask, 3, "ellipse").shape, (20, 20))
        bnd = boundary_extraction(pruned, 3, "rect")
        self.assertGreater(int(bnd.sum()), 0)

        q = quantify_defects(pruned, cell_area_px=300)
        self.assertEqual(q["defect_count"], 1)
        self.assertEqual(q["total_area_px"], 64)
        self.assertIn("centroid_xy", q["components"][0])
        self.assertEqual(classify_cell_status(q), "EXP_GRADE_C_HIGH_DEFECT")


if __name__ == "__main__":
    unittest.main()
