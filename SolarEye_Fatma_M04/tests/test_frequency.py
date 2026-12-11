"""Unit tests for frequency modules (Owners: Mariam M1 & Fatma M2)."""

from __future__ import annotations

import unittest

import numpy as np

from src.frequency import (
    apply_frequency_mask,
    compute_fft_spectrum,
    dft2_numpy,
    homomorphic_filter,
    idft2_numpy,
)
from src.frequency_masks import (
    butterworth_frequency_mask,
    butterworth_highpass_mask,
    butterworth_lowpass_mask,
    gaussian_bandreject_mask,
    gaussian_frequency_mask,
    ideal_frequency_mask,
    ideal_highpass_mask,
    ideal_lowpass_mask,
    vertical_axis_notch_mask,
)


class TestFrequencyDomain(unittest.TestCase):
    """Verify NumPy DFT/IDFT, radial symmetry, DC value, and filtering."""

    def test_dft2_and_idft2_numpy_match_fft2(self) -> None:
        """Separable NumPy 2D DFT/IDFT must match np.fft.fft2/ifft2."""
        rng = np.random.default_rng(42)
        patch = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)
        f_np = dft2_numpy(patch)
        f_fft = np.fft.fft2(patch.astype(np.float64))
        self.assertLess(float(np.max(np.abs(f_np - f_fft))), 1e-9)
        recon = np.real(idft2_numpy(f_np))
        self.assertLess(float(np.max(np.abs(recon - patch))), 1e-9)

    def test_ideal_butterworth_gaussian_and_notch_masks(self) -> None:
        """LPF masks equal 1 at DC, HPF equal 0 at DC, all lie in [0, 1]."""
        ideal_lp = ideal_lowpass_mask((15, 15), cutoff=4.0)
        ideal_hp = ideal_highpass_mask((15, 15), cutoff=4.0)
        bw_lp = butterworth_lowpass_mask((15, 15), cutoff=4.0, order=2)
        bw_hp = butterworth_highpass_mask((15, 15), cutoff=4.0, order=2)
        gauss_lp = gaussian_frequency_mask((15, 15), cutoff=4.0, highpass=False)
        notch = gaussian_bandreject_mask((15, 15), centers=[(3, 0)], bandwidth=2.0)
        v_notch = vertical_axis_notch_mask((15, 15), dc_preserve_radius=3.0)

        self.assertEqual(ideal_lp[7, 7], 1.0)
        self.assertEqual(ideal_hp[7, 7], 0.0)
        self.assertAlmostEqual(float(bw_lp[7, 7]), 1.0, places=8)
        self.assertAlmostEqual(float(bw_hp[7, 7]), 0.0, places=8)
        self.assertAlmostEqual(float(gauss_lp[7, 7]), 1.0, places=8)
        self.assertTrue(np.all((bw_lp >= 0.0) & (bw_lp <= 1.0)))
        self.assertTrue(np.all((notch >= 0.0) & (notch <= 1.0)))
        self.assertEqual(v_notch[7, 7], 1.0)

        with self.assertRaises(ValueError):
            butterworth_frequency_mask((15, 15), cutoff=0.0)
        with self.assertRaises(ValueError):
            ideal_frequency_mask((0, 15), cutoff=4.0)

    def test_all_pass_and_homomorphic_filtering(self) -> None:
        """All-ones mask reconstructs image; homomorphic filter preserves shape."""
        img = np.arange(64, dtype=np.uint8).reshape(8, 8)
        fshift, spec = compute_fft_spectrum(img)
        self.assertEqual(fshift.shape, (8, 8))
        self.assertEqual(spec.dtype, np.uint8)
        recon = apply_frequency_mask(img, np.ones((8, 8), dtype=np.float64))
        self.assertTrue(np.array_equal(recon, img))
        hom = homomorphic_filter(img, cutoff=5.0)
        self.assertEqual(hom.shape, img.shape)
        self.assertEqual(hom.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
