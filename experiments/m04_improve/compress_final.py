"""Bonus 4: lossless compression of the final Pipeline F masks (276 validation images).

Every mask is serialised to real files in four formats and decoded back:
uint8 raw (header + 1 byte/pixel), bit-packed (header + 1 bit/pixel), PNG (OpenCV,
default level) and the project's RLE and Huffman-RLE containers (src/packed_masks.py).
Ratios are reported against both uint8 raw and bit-packed sizes, per mask and pooled.
"""
from __future__ import annotations

import argparse
import json
import struct

import cv2
import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT, read_pairs
from src.config import load_config
from src.packed_masks import pack_mask, unpack_mask
from src.pipeline import run_single_image

HEADER = struct.Struct(">4sII")


def encode_all(mask: np.ndarray) -> dict[str, bytes]:
    """Return the serialised bytes for each format."""
    h, w = mask.shape
    ok, png = cv2.imencode(".png", mask)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return {"uint8": HEADER.pack(b"SEU1", h, w) + mask.tobytes(),
            "bitpacked": HEADER.pack(b"SEB1", h, w) + np.packbits(mask.ravel()).tobytes(),
            "png": png.tobytes(), "rle": pack_mask(mask, "rle"),
            "huffman": pack_mask(mask, "huffman")}


def decode(fmt: str, blob: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decode bytes written by encode_all."""
    if fmt == "uint8":
        return np.frombuffer(blob[HEADER.size:], np.uint8).reshape(shape)
    if fmt == "bitpacked":
        bits = np.unpackbits(np.frombuffer(blob[HEADER.size:], np.uint8))
        return bits[: shape[0] * shape[1]].reshape(shape)
    if fmt == "png":
        return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
    return unpack_mask(blob)


def main() -> None:
    """Write files, verify decoding, and summarise sizes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default="experiments/m04_improve/compression")
    args = parser.parse_args()
    out = ROOT / args.out
    (out / "files").mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs/pipeline_f.yaml")
    frame = pd.read_csv(ROOT / "experiments/v2/development_validation_manifest.csv")
    rows = []
    for row, image, _ in read_pairs(frame, args.data_root):
        mask = run_single_image(image, cfg)["mask"].astype(np.uint8)
        stem = row["image_id"].split("/")[-1]
        record = {"image_id": row["image_id"], "foreground_px": int(mask.sum())}
        for fmt, blob in encode_all(mask).items():
            path = out / "files" / f"{stem}.{fmt}"
            path.write_bytes(blob)
            back = decode(fmt, path.read_bytes(), mask.shape)
            if not np.array_equal(back, mask):
                raise AssertionError(f"{fmt} not lossless for {stem}")
            record[f"{fmt}_bytes"] = path.stat().st_size
        rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(out / "per_mask_sizes.csv", index=False)
    totals = {f: int(table[f"{f}_bytes"].sum())
              for f in ("uint8", "bitpacked", "png", "rle", "huffman")}
    summary = {"masks": len(table), "all_bit_exact": True, "total_bytes": totals,
               "pooled_ratio_vs_uint8": {f: totals["uint8"] / v for f, v in totals.items()},
               "pooled_ratio_vs_bitpacked": {f: totals["bitpacked"] / v
                                             for f, v in totals.items()},
               "median_ratio_vs_uint8": {f: float((table.uint8_bytes / table[f"{f}_bytes"])
                                                  .median()) for f in totals},
               "empty_masks": int((table.foreground_px == 0).sum()),
               "note": "Sizes are on-disk file sizes including all headers and tables."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for f in (out / "files").iterdir():
        f.unlink()
    (out / "files").rmdir()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
