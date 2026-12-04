"""New operator parity, thin-defect preservation, and inference contract checks."""
import cv2,numpy as np,pytest
from scipy import ndimage
from src.classical_v2 import (
    median_reflect_library,reconstruction_numpy,hysteresis_components,
    convex_cell_roi,dark_response,run_pipeline_d)
from src.restoration import median_filter_numpy

@pytest.mark.parametrize("shape",[(5,5),(1,7),(23,31)])
@pytest.mark.parametrize("size",[3,5,7])
def test_reflect_median(shape,size):
    a=np.random.default_rng(11).integers(0,256,shape,dtype=np.uint8)
    np.testing.assert_array_equal(median_filter_numpy(a,size),median_reflect_library(a,size))

@pytest.mark.parametrize("seed",range(8))
def test_reconstruction_library(seed):
    rng=np.random.default_rng(seed)
    support=rng.random((17,23))>.38
    marker=support&(rng.random(support.shape)>.96)
    expected=ndimage.binary_propagation(marker,mask=support,structure=np.ones((3,3)))
    np.testing.assert_array_equal(reconstruction_numpy(marker,support),expected)

@pytest.mark.parametrize("seed",range(5))
def test_hysteresis_backends(seed):
    response=np.random.default_rng(seed).random((29,37)).astype(np.float32)
    roi=np.ones(response.shape,np.uint8)
    outputs=[hysteresis_components(response,roi,high=.8,low_ratio=.6,
                                   min_area=3,backend=b) for b in ["opencv","numpy","scipy"]]
    np.testing.assert_array_equal(outputs[0],outputs[1])
    np.testing.assert_array_equal(outputs[0],outputs[2])

def test_thin_crack_survives_reconstruction():
    response=np.zeros((15,15),np.float32)
    response[2:12,7]=.06;response[7,7]=.2
    result=hysteresis_components(response,np.ones((15,15),np.uint8),
                                 high=.1,low_ratio=.5,min_area=3)
    assert result.sum()==10

@pytest.mark.parametrize("method",["directional","blackhat","combined","gaussian","tophat"])
def test_constant_residual_and_no_defect(method):
    image=np.full((48,48),180,np.uint8)
    response,_=dark_response(image,method=method)
    assert np.max(response)<1e-5
    result=run_pipeline_d(image,{"v2":{"method":method}})
    assert result["mask"].sum()==0
    assert result["mask"].shape==image.shape
    assert result["runtime_s"]>=0

def test_dark_spot_directional_response():
    image=np.full((55,55),180,np.uint8);image[23:28,25:30]=70
    response,_=dark_response(image,size=17,sigma=0)
    assert response[25,27]>.5
    assert response[10,10]==0

def test_invalid_marker():
    with pytest.raises(ValueError):
        reconstruction_numpy(np.ones((3,3)),np.zeros((3,3)))

