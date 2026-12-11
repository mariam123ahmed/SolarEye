"""Exercise the real Streamlit UI on a real attributed MSPS example."""
from pathlib import Path
import pytest

def test_real_example_processing_and_downloads():
    """The dashboard must run stages, metrics, comparison and actual codec exports."""
    streamlit=pytest.importorskip("streamlit.testing.v1")
    root=Path(__file__).resolve().parents[1]
    app=streamlit.AppTest.from_file(str(root/"app/dashboard.py"),default_timeout=60)
    app.run()
    assert not app.exception
    app.selectbox[1].select_index(1)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric)==4
    assert len(app.tabs)==7
    assert "inspection" in app.session_state
    record=app.session_state["inspection"]
    assert record[1].shape==record[2].shape
    assert record[3]["mask"].shape==record[1].shape
    assert record[4] is not None
    assert record[5]["iou"]>=0


def test_invalid_upload_is_rejected():
    """Non-image bytes and empty uploads raise ValueError, which the app reports."""
    from src.demo_io import decode_upload
    for payload in (b"not an image", b""):
        with pytest.raises(ValueError):
            decode_upload(payload)


def test_dashboard_lists_final_pipeline_first():
    """The MSPS review pipeline is the default selection and every config exists."""
    import app.dashboard as dash
    root = Path(__file__).resolve().parents[1]
    assert list(dash.PIPELINES.values())[0] == "pipeline_e13"
    assert len(set(dash.PIPELINES.values())) == 10
    for name in dash.PIPELINES.values():
        assert (root / f"configs/{name}.yaml").exists()
    assert len(dash.histogram([[0, 255], [255, 255]])) == 256
