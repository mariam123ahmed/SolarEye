"""Unit tests for lossless binary mask compression (Bonus: RLE & Huffman)."""

from __future__ import annotations

import unittest

import numpy as np

from src.compression import (
    decode_huffman_rle,
    decode_rle,
    encode_huffman_rle,
    encode_rle,
    measure_mask_compression,
)


class TestCompression(unittest.TestCase):
    """Verify lossless round-trip RLE and Huffman-RLE mask compression."""

    def test_rle_and_huffman_round_trip_and_ratio(self) -> None:
        """Decoded masks must match original sparse EL mask bit-for-bit."""
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[30:34, 40:80] = 1
        mask[90:98, 20:25] = 1

        rle = encode_rle(mask)
        self.assertTrue(np.array_equal(decode_rle(rle), mask))

        huff = encode_huffman_rle(mask)
        self.assertTrue(np.array_equal(decode_huffman_rle(huff), mask))

        stats = measure_mask_compression(mask)
        self.assertGreater(stats["rle_ratio_vs_uint8"], 10.0)
        self.assertGreater(stats["huffman_ratio_vs_uint8"], 10.0)


if __name__ == "__main__":
    unittest.main()
