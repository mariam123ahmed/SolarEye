"""Exact byte round-trips, corruption rejection, ROC ranks and backend parity."""
import numpy as np,pytest
from src.packed_masks import pack_mask,unpack_mask
from src.classical_v2 import sauvola_response_library,sauvola_response_numpy
from experiments.v2_bonus import auc

@pytest.mark.parametrize("shape",[(1,1),(1,17),(17,23),(590,640)])
@pytest.mark.parametrize("kind",["empty","full","sparse","checkerboard"])
@pytest.mark.parametrize("codec",["rle","huffman"])
def test_actual_codec_roundtrip(shape,kind,codec):
    rng=np.random.default_rng(2026)
    mask=(rng.random(shape)>.99).astype(np.uint8)
    if kind=="empty":mask[:]=0
    if kind=="full":mask[:]=1
    if kind=="checkerboard":mask=(np.indices(shape).sum(0)%2).astype(np.uint8)
    encoded=pack_mask(mask,codec)
    np.testing.assert_array_equal(mask,unpack_mask(encoded))
    with pytest.raises(ValueError):unpack_mask(encoded[:-1])

def test_roc_auc_rank_ties():
    assert auc([0,1],[.1,.9])==1
    assert auc([0,1],[.9,.1])==0
    assert auc([0,1],[.5,.5])==.5
    assert auc([0,0,1,1],[.1,.4,.35,.8])==.75

@pytest.mark.parametrize("shape",[(17,23),(590,640)])
def test_local_statistic_response_equivalence(shape):
    image=np.random.default_rng(11).integers(20,220,shape,dtype=np.uint8)
    np.testing.assert_allclose(sauvola_response_numpy(image),sauvola_response_library(image),
                               rtol=1e-6,atol=1e-6)

