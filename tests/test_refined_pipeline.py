"""Refined C-family statistics, CPU backends and end-to-end output checks."""
import io,zipfile,json
import cv2,numpy as np,pytest
from src.classical_v2 import sauvola_response_library,run_refined_c
from src.segmentation import sauvola_threshold_numpy
from src.demo_io import decode_upload,png_bytes,output_archive,overlay
from experiments.v2_tune_refined import BASE

@pytest.mark.parametrize("shape",[(5,7),(63,67),(590,640)])
@pytest.mark.parametrize("window",[3,15,25])
def test_sauvola_integral_and_box_filter(shape,window):
    image=np.random.default_rng(12).integers(0,256,shape,dtype=np.uint8)
    response=sauvola_response_library(image,window)
    for k in [.15,.2,.35]:
        reference=sauvola_threshold_numpy(image,window,k)
        np.testing.assert_array_equal(reference,response>k)

def test_refined_c_no_gt_and_export():
    image=np.full((96,96),210,np.uint8)
    image[:5]=10;image[-5:]=10;image[:,45:49]=10
    image[35:44,20:24]=30
    cfg={"v2":{**BASE,"roi_method":"convex","open_size":0,"min_area":3}}
    output=run_refined_c(image,cfg)
    assert output["mask"].shape==image.shape
    assert output["mask"].dtype==np.uint8
    assert all(t>=0 for t in output["stage_timings_s"].values())
    assert {"restoration","frequency","enhancement","roi","local_statistics"}<=set(
        output["stage_timings_s"])
    raw=png_bytes(image)
    np.testing.assert_array_equal(image,decode_upload(raw))
    with zipfile.ZipFile(io.BytesIO(output_archive(image,output))) as z:
        assert z.testzip() is None
        assert "final_mask.png" in z.namelist()
        assert json.loads(z.read("measurements.json"))["stats"]==output["stats"]

def test_invalid_upload():
    with pytest.raises(ValueError):decode_upload(b"not a valid image")

