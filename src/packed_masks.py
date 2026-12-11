"""Actual binary-file codecs for lossless {0,1} masks; independent of inference."""
from __future__ import annotations

import struct
import numpy as np
from src.compression import encode_rle, decode_rle, encode_huffman_rle

_HEADER = struct.Struct('>4sIIBI')  # magic, rows, columns, first value, run count
_ENTRY = struct.Struct('>IH')


def _binary(mask: np.ndarray) -> np.ndarray:
    """Reject nonbinary or empty arrays before encoding."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or not arr.size or not np.isin(arr, (0, 1)).all():
        raise ValueError('Expected nonempty binary 2D mask')
    return arr.astype(np.uint8)


def _pack_bits(bits: str) -> bytes:
    """Pack a bit sequence into bytes, zero-padding the last byte."""
    return np.packbits(np.fromiter((c == '1' for c in bits), dtype=np.uint8)).tobytes()


def _unpack_bits(data: bytes, n: int) -> str:
    """Unpack exactly n bits, rejecting incorrect payload size and padding."""
    if len(data) != (n + 7) // 8:
        raise ValueError('Invalid packed bit length')
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    if bits[n:].any():
        raise ValueError('Nonzero padding')
    return ''.join(str(x) for x in bits[:n])


def pack_mask(mask: np.ndarray, codec: str) -> bytes:
    """Serialize actual RLE or Huffman-RLE bytes, including full decoding metadata."""
    arr = _binary(mask)
    rle = encode_rle(arr)
    h, w = arr.shape
    n = len(rle['runs'])
    first = rle['first_val']
    if codec == 'rle':
        return (_HEADER.pack(b'SER1', h, w, first, n)
                + np.asarray(rle['runs'], dtype='>u4').tobytes())
    if codec != 'huffman':
        raise ValueError('Unknown codec')
    enc = encode_huffman_rle(arr)
    bits = enc['bitstring']
    table = b''.join(_ENTRY.pack(sym, len(code)) + _pack_bits(code)
                     for sym, code in sorted(enc['codes'].items()))
    return (_HEADER.pack(b'SEH1', h, w, first, n)
            + struct.pack('>II', len(enc['codes']), len(bits)) + table + _pack_bits(bits))


def unpack_mask(blob: bytes) -> np.ndarray:
    """Deserialize and validate a mask with exact byte and run-length checks."""
    if len(blob) < _HEADER.size:
        raise ValueError('Truncated header')
    magic, h, w, first, n = _HEADER.unpack_from(blob)
    if not h or not w or first not in (0, 1) or not 1 <= n <= h * w:
        raise ValueError('Invalid header')
    pos = _HEADER.size
    if magic == b'SER1':
        if len(blob) - pos != 4 * n:
            raise ValueError('Invalid RLE size')
        runs = np.frombuffer(blob[pos:], dtype='>u4').tolist()
    elif magic == b'SEH1':
        if len(blob) < pos + 8:
            raise ValueError('Truncated Huffman metadata')
        count, nbits = struct.unpack_from('>II', blob, pos)
        pos += 8
        if not 1 <= count <= n:
            raise ValueError('Invalid code count')
        codes = {}
        for _ in range(count):
            if pos + _ENTRY.size > len(blob):
                raise ValueError('Truncated code table')
            sym, length = _ENTRY.unpack_from(blob, pos)
            pos += _ENTRY.size
            size = (length + 7) // 8
            if not sym or sym in codes or not length or pos + size > len(blob):
                raise ValueError('Invalid code entry')
            codes[sym] = _unpack_bits(blob[pos:pos + size], length)
            pos += size
        words = sorted(codes.values())
        if any(b.startswith(a) for a, b in zip(words, words[1:])):
            raise ValueError('Code table is not prefix-free')
        bits = _unpack_bits(blob[pos:], nbits)
        reverse = {code: sym for sym, code in codes.items()}
        runs, buf = [], ''
        for bit in bits:
            buf += bit
            if buf in reverse:
                runs.append(reverse[buf])
                buf = ''
        if buf:
            raise ValueError('Incomplete Huffman code')
    else:
        raise ValueError('Unknown mask format')
    if len(runs) != n or any(r <= 0 for r in runs) or sum(runs) != h * w:
        raise ValueError('Invalid run stream')
    return decode_rle({'shape': (h, w), 'first_val': first, 'runs': runs})
