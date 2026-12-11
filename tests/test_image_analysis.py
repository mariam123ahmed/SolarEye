"""Hand-checkable sampling/quantization regressions. Review owner: Fatima."""
import cv2,numpy as np,pytest
from src.enhancement import quantize_gray_levels,downsample_and_restore

@pytest.mark.parametrize("levels",[2,4,8,16,32,64,128,256])
def test_quantization_lattice_and_fixed_endpoints(levels):
    """Uniform mapping preserves endpoints and never exceeds the requested levels."""
    a=np.arange(256,dtype=np.uint8).reshape(16,16)
    q=quantize_gray_levels(a,levels)
    assert q.min()==0 and q.max()==255 and len(np.unique(q))<=levels
    if levels==4:
        np.testing.assert_array_equal(quantize_gray_levels(np.array([[0,42,43,128,255]],
            np.uint8),4),[[0,0,85,170,255]])

def test_sampling_hand_example_and_alignment():
    """A 2x2 mean block becomes the rounded constant 128 after half-scale sampling."""
    a=np.array([[0,255],[255,0]],np.uint8)
    np.testing.assert_array_equal(downsample_and_restore(a,.5),np.full((2,2),128))
    np.testing.assert_array_equal(downsample_and_restore(a,1.),a)

@pytest.mark.parametrize("levels",[1,257,4.5])
def test_invalid_quantization_rejected(levels):
    with pytest.raises(ValueError):quantize_gray_levels(np.zeros((2,2),np.uint8),levels)

@pytest.mark.parametrize("scale",[0,-.5,1.1,float("nan")])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError):downsample_and_restore(np.zeros((2,2),np.uint8),scale)
