"""Lossless run-length encoding for binary masks (bonus experiment)."""
import numpy as np


def encode(mask):
    """Encode row-major binary pixels as first bit and uint32 run lengths."""
    pixels = (np.asarray(mask).ravel() != 0).astype(np.uint8)
    if not pixels.size:
        raise ValueError('Empty mask')
    edges = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    lengths = np.diff(np.r_[0, edges, pixels.size]).astype(np.uint32)
    return int(pixels[0]), lengths


def decode(first, lengths, shape):
    """Reconstruct the mask and reject invalid metadata."""
    lengths = np.asarray(lengths)
    if (first not in (0, 1) or lengths.ndim != 1 or not lengths.size
            or not np.issubdtype(lengths.dtype, np.integer)
            or np.any(lengths <= 0) or int(lengths.sum()) != int(np.prod(shape))):
        raise ValueError('Invalid RLE payload')
    values = ((np.arange(len(lengths)) + first) % 2).astype(np.uint8)
    return np.repeat(values, lengths.astype(np.int64)).reshape(shape)


def compression_stats(mask):
    """Compare raw uint8 and packed 1-bit sizes with RLE including 9-byte header."""
    first, lengths = encode(mask)
    if not np.array_equal(decode(first, lengths, mask.shape), mask != 0):
        raise AssertionError('RLE must be lossless')
    size = 9 + lengths.nbytes  # two uint32 dimensions and first uint8 bit
    return {'rle_bytes': int(size), 'raw_bytes': int(mask.size),
            'packed_bytes': (mask.size + 7)//8,
            'raw_to_rle': mask.size/size, 'packed_to_rle': ((mask.size+7)//8)/size}
