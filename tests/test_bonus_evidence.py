"""Verify rank AUC, reference morphology and the app's inference hook."""
import numpy as np
from app.streamlit_app import run_ui_pipeline_hook, build_inspection_report_md
from experiments.run_bonus_evidence import auc, naive
from src.morphology import binary_dilation_numpy, binary_erosion_numpy


def test_rank_auc():
    """Perfect, reversed and tied ranks have their known values."""
    assert auc([0, 1], [0, 1]) == 1
    assert auc([1, 0], [0, 1]) == 0
    assert auc([0, 0], [0, 1]) == .5


def test_speed_reference():
    """The naive and optimized paths are exactly equal for both border conventions."""
    mask = np.random.default_rng(42).integers(0, 2, (21, 19), dtype=np.uint8)
    for k in (3, 7, 13):
        assert np.array_equal(naive(mask, k, True), binary_erosion_numpy(mask, k))
        assert np.array_equal(naive(mask, k, False), binary_dilation_numpy(mask, k))


def test_demo_inference_hook():
    """App integration smoke test on synthetic image, not public deployment evidence."""
    image = np.full((96, 96), 150, dtype=np.uint8)
    image[20:35, 30:40] = 20
    res = run_ui_pipeline_hook(image, 'pipeline_c')
    assert res['mask'].shape == image.shape
    assert set(np.unique(res['mask'])).issubset({0, 1})
    assert 'Disclaimer' in build_inspection_report_md('synthetic', 'pipeline_c', res, None)
