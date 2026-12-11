"""Tests for supplemental evidence; synthetic inputs are never research results."""
import json
import cv2
import numpy as np
import pandas as pd

from experiments import complete_spec_evidence as e
from experiments.verify_patch_examples import checks
from src.config import load_config
from src.metrics import compute_iou
from src.pipeline import run_single_image


def test_patch_verification():
    """All hand values and independent references must agree."""
    assert len(checks()) == 17


def test_one_factor_variants():
    """No frozen config changes; each variant differs by precisely one leaf."""
    cfg = load_config(e.ROOT / 'configs/pipeline_c.yaml')
    e.verify_frozen()
    for name, v in e.variants(cfg).items():
        count = sum(sum(cfg[k][j] != v[k][j] for j in cfg[k])
                    if isinstance(cfg[k], dict) else int(cfg[k] != v[k]) for k in cfg)
        assert count == (0 if name == 'frozen_reference' else 1)


def test_export_and_dev_smoke(tmp_path, monkeypatch):
    """Exercise all supplementary paths on a tiny temporary synthetic fixture."""
    original = e.ROOT
    cfg = load_config(original / 'configs/pipeline_c.yaml')
    rng = np.random.default_rng(42)
    image = rng.integers(70, 200, (64, 64), dtype=np.uint8)
    gt = np.zeros_like(image); gt[28:36, 28:36] = 1
    image[28:36, 28:36] = 10
    cv2.imwrite(str(tmp_path / 'image.png'), image)
    cv2.imwrite(str(tmp_path / 'mask.png'), gt*255)
    out = tmp_path / 'experiments/results/supplementary'
    fig = tmp_path / 'figures'
    out.mkdir(parents=True); fig.mkdir()
    splits = tmp_path / 'data/splits'; splits.mkdir(parents=True)
    for split, official in [('dev', 'train'), ('test', 'test')]:
        pd.DataFrame([dict(image_id='synthetic', image_path='image.png',
                          mask_path='mask.png', official_split=official)]).to_csv(
                              splits / f'{split}_manifest.csv', index=False)
    ref = run_single_image(image, cfg)
    pd.DataFrame([dict(image_id='synthetic', iou=compute_iou(gt, ref['mask']))]).to_csv(
        out.parent / 'pipeline_c_test_per_image.csv', index=False)
    failure = out.parent / 'failure_analysis'; failure.mkdir()
    pd.DataFrame([dict(image_id='synthetic', rank=1)]).to_csv(
        failure / 'failure_analysis_top20.csv', index=False)
    monkeypatch.setattr(e, 'ROOT', tmp_path)
    monkeypatch.setattr(e, 'OUT', out)
    monkeypatch.setattr(e, 'FIG', fig)
    e.dev_studies(cfg, 1)
    e.test_measurements(cfg)
    measurements = pd.read_csv(out / 'test_measurements.csv')
    assert len(measurements) == 1
    assert measurements.iloc[0].area_px == ref['stats']['total_area_px']
    assert len(json.loads(measurements.iloc[0].boxes_json)) == ref['stats']['defect_count']
    assert len(pd.read_csv(out / 'ablations_summary.csv')) == 9
    assert (fig / 'failure_rank_01.png').is_file()
