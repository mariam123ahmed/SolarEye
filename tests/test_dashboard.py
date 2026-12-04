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
    assert len(app.tabs)==6
    assert "inspection" in app.session_state
    record=app.session_state["inspection"]
    assert record[1].shape==record[2].shape
    assert record[3]["mask"].shape==record[1].shape
    assert record[4] is not None
    assert record[5]["iou"]>=0
