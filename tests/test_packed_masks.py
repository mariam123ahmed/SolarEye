"""Round-trip and corruption checks for actual compressed binary files."""
import numpy as np
import pytest
from src.packed_masks import pack_mask, unpack_mask


@pytest.mark.parametrize('codec', ['rle', 'huffman'])
@pytest.mark.parametrize('mask', [np.zeros((3, 5), np.uint8),
                                 np.ones((5, 3), np.uint8),
                                 np.indices((9, 7)).sum(axis=0) % 2,
                                 np.random.default_rng(42).integers(0, 2, (11, 13))])
def test_roundtrip(codec, mask):
    """Every pixel and shape are preserved including single-symbol alphabets."""
    data = pack_mask(mask, codec)
    assert isinstance(data, bytes)
    assert np.array_equal(unpack_mask(data), mask)
    with pytest.raises(ValueError):
        unpack_mask(data[:-1])


def test_reject_nonbinary():
    """Invalid inputs must not be silently converted."""
    with pytest.raises(ValueError):
        pack_mask(np.array([[2]]), 'huffman')
