"""Final integration regressions; synthetic fixtures are never research evidence."""
import hashlib
from pathlib import Path
import numpy as np,pytest
from src.config import load_config
from src.pipeline import run_single_image
from src.demo_io import compression_preview,experimental_decision
from src.packed_masks import unpack_mask
from src.classical_v2 import median_reflect_library
from src.restoration import median_filter_numpy

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize("name",["baseline_0","baseline_1","pipeline_a","pipeline_b",
                                 "pipeline_c","pipeline_d"])
def test_canonical_all_pipeline_contracts(name):
    """Frozen configurations share one public interface."""
    image=np.full((96,112),190,np.uint8)
    image[:4]=12;image[:,54:59]=8;image[20:60,25:28]=15
    result=run_single_image(image,load_config(ROOT/f"configs/{name}.yaml"))
    assert result["mask"].shape==image.shape
    assert result["mask"].dtype==np.uint8
    assert set(np.unique(result["mask"]))<={0,1}
    assert result["runtime_s"]>=0
    assert "components" in result["stats"]

@pytest.mark.parametrize("shape",[(1,1),(3,5),(64,71)])
def test_library_median_border_extremes(shape):
    """Reflect101 borders agree even when an image dimension is one."""
    a=np.random.default_rng(14).integers(0,256,shape,dtype=np.uint8)
    np.testing.assert_array_equal(median_reflect_library(a),median_filter_numpy(a))

@pytest.mark.parametrize("foreground",[False,True])
def test_ui_actual_compression(foreground):
    """Actual byte totals include full decoding metadata for uniform masks."""
    a=np.full((9,11),int(foreground),np.uint8)
    records,blobs=compression_preview(a)
    assert len(records)==2
    for row in records:
        assert row["Encoded bytes incl. metadata"]==len(blobs[row["Codec"]])
        np.testing.assert_array_equal(a,unpack_mask(blobs[row["Codec"]]))

@pytest.mark.parametrize("pixels,area,text",[(0,0,"No region"),(5,.2,"Localized"),
                                            (30,1.,"Extended")])
def test_experimental_decision(pixels,area,text):
    """Declared boundaries describe regions rather than electrical diagnosis."""
    assert experimental_decision({"total_area_px":pixels,"area_pct":area}).startswith(text)

def test_byte_freeze_identity():
    """The receipt identifies exact config bytes including line endings."""
    import json
    receipt=ROOT/"experiments/v2/pipeline_d_freeze.json"
    if not receipt.exists():pytest.skip("Source-only package without experiment receipt")
    record=json.loads(receipt.read_text())
    if record.get("hash_encoding"):
        assert hashlib.sha256((ROOT/"configs/pipeline_d.yaml").read_bytes()).hexdigest()==(
            record["config_sha256"])
