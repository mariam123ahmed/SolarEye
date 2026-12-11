"""Lossless binary mask compression (Bonus: RLE & Huffman coding).

Owners: Mariam (Member 1) & Fatma (Member 2).
Provides pure-Python/NumPy lossless Run-Length Encoding (RLE) and Huffman
coding on `{0, 1}` binary defect masks with round-trip verification and
compression-ratio benchmarking.
"""

from __future__ import annotations

from collections import Counter
import heapq
from typing import Any

import numpy as np


def encode_rle(mask: np.ndarray) -> dict[str, Any]:
    """Losslessly encode a 2D `{0, 1}` mask via Run-Length Encoding."""
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D mask, got {arr.shape}.")
    flat = arr.ravel()
    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [flat.size]))
    lengths = (ends - starts).tolist()
    values = flat[starts].astype(int).tolist()
    return {
        "shape": (int(arr.shape[0]), int(arr.shape[1])),
        "first_val": int(values[0]),
        "runs": lengths,
    }


def decode_rle(encoded: dict[str, Any]) -> np.ndarray:
    """Reconstruct exact 2D `uint8 {0, 1}` mask from RLE dictionary."""
    shape = tuple(encoded["shape"])
    runs = encoded["runs"]
    val = int(encoded["first_val"])
    chunks = []
    for length in runs:
        chunks.append(np.full(int(length), val, dtype=np.uint8))
        val = 1 - val
    flat = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint8)
    return flat.reshape(shape)


def _build_huffman_codes(symbols: list[int]) -> dict[int, str]:
    """Build canonical Huffman prefix codes for an integer symbol stream."""
    freq = Counter(symbols)
    if len(freq) == 1:
        only = next(iter(freq))
        return {only: "0"}
    heap: list[tuple[int, int, Any]] = []
    uid = 0
    for sym, cnt in sorted(freq.items()):
        heapq.heappush(heap, (cnt, uid, sym))
        uid += 1
    while len(heap) > 1:
        c1, _, n1 = heapq.heappop(heap)
        c2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, uid, (n1, n2)))
        uid += 1
    root = heap[0][2]
    codes: dict[int, str] = {}

    def _walk(node: Any, prefix: str) -> None:
        """Recursively assign prefix-free codes down the Huffman tree."""
        if isinstance(node, tuple):
            _walk(node[0], prefix + "0")
            _walk(node[1], prefix + "1")
        else:
            codes[int(node)] = prefix

    _walk(root, "")
    return codes


def encode_huffman_rle(mask: np.ndarray) -> dict[str, Any]:
    """Encode RLE run lengths with Huffman prefix coding for compact storage."""
    rle = encode_rle(mask)
    runs = [int(r) for r in rle["runs"]]
    codes = _build_huffman_codes(runs)
    bitstring = "".join(codes[r] for r in runs)
    return {
        "shape": rle["shape"],
        "first_val": rle["first_val"],
        "codes": codes,
        "n_runs": len(runs),
        "bitstring": bitstring,
    }


def decode_huffman_rle(encoded: dict[str, Any]) -> np.ndarray:
    """Decode Huffman-compressed RLE bitstring back into exact `{0, 1}` mask."""
    rev = {code: sym for sym, code in encoded["codes"].items()}
    runs: list[int] = []
    buf = ""
    for bit in encoded["bitstring"]:
        buf += bit
        if buf in rev:
            runs.append(rev[buf])
            buf = ""
    if buf:
        raise ValueError("Corrupt Huffman bitstring: trailing bits.")
    return decode_rle(
        {
            "shape": encoded["shape"],
            "first_val": encoded["first_val"],
            "runs": runs,
        }
    )


def measure_mask_compression(mask: np.ndarray) -> dict[str, float]:
    """Benchmark RLE and Huffman-RLE lossless compression on a `{0, 1}` mask."""
    arr = np.asarray(mask, dtype=np.uint8)
    raw_bytes = int(arr.nbytes)
    raw_bitpacked_bytes = int(np.ceil(arr.size / 8.0))
    rle = encode_rle(arr)
    # 4 bytes per run length (uint32) + 8-byte header
    rle_bytes = len(rle["runs"]) * 4 + 8
    huff = encode_huffman_rle(arr)
    huff_payload_bytes = int(np.ceil(len(huff["bitstring"]) / 8.0))
    # Table overhead (~4 bytes per unique run symbol)
    huff_total_bytes = huff_payload_bytes + len(huff["codes"]) * 6 + 8
    return {
        "raw_uint8_bytes": float(raw_bytes),
        "bitpacked_bytes": float(raw_bitpacked_bytes),
        "rle_bytes": float(rle_bytes),
        "huffman_rle_bytes": float(huff_total_bytes),
        "rle_ratio_vs_uint8": float(raw_bytes / max(1, rle_bytes)),
        "huffman_ratio_vs_uint8": float(raw_bytes / max(1, huff_total_bytes)),
        "num_runs": float(len(rle["runs"])),
    }
