"""Tests for component ranking and Pipeline E (M04 improvement)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.component_ranking import component_table, rank_components, run_pipeline_e
from src.config import load_config
from src.pipeline import run_single_image

ROOT = Path(__file__).resolve().parents[1]


def _two_blobs() -> tuple[np.ndarray, np.ndarray]:
    """Mask with a strong 2x2 blob and a weak 3x3 blob, worked by hand."""
    mask = np.zeros((10, 10), np.uint8)
    mask[1:3, 1:3] = 1
    mask[6:9, 6:9] = 1
    response = np.zeros((10, 10), np.float32)
    response[1:3, 1:3] = 0.5
    response[6:9, 6:9] = 0.2
    response[7, 7] = 0.3
    return mask, response


def test_component_table_hand_values() -> None:
    """Areas 4 and 9; weak blob mean = (8*0.2 + 0.3)/9; max = 0.3."""
    rows = component_table(*_two_blobs())
    by_area = {r["area"]: r for r in rows}
    assert set(by_area) == {4, 9}
    assert by_area[4]["max"] == pytest.approx(0.5)
    assert by_area[9]["mean"] == pytest.approx((8 * 0.2 + 0.3) / 9, rel=1e-6)
    assert by_area[9]["max"] == pytest.approx(0.3)
    assert by_area[9]["mass"] == pytest.approx(1.9, rel=1e-6)


def test_keep_top_one_keeps_strongest() -> None:
    """keep_top=1 retains only the 4-pixel blob (max 0.5 > 0.3)."""
    out = rank_components(*_two_blobs(), score="max", keep_top=1)
    assert out.sum() == 4 and out[1, 1] == 1 and out[7, 7] == 0


def test_relative_cut_removes_weak() -> None:
    """0.3 < 0.85 * 0.5, so a relative cut of 0.85 removes the weak blob."""
    out = rank_components(*_two_blobs(), score="max", keep_top=0, rel_cut=0.85)
    assert out.sum() == 4
    out = rank_components(*_two_blobs(), score="max", keep_top=0, rel_cut=0.5)
    assert out.sum() == 13


def test_ranking_is_subset_and_binary() -> None:
    """Output is 0/1 and never adds pixels to the candidate mask."""
    rng = np.random.default_rng(0)
    mask = (rng.random((40, 40)) > 0.8).astype(np.uint8)
    response = rng.random((40, 40)).astype(np.float32)
    out = rank_components(mask, response, "p90", 2, 0.7)
    assert set(np.unique(out)) <= {0, 1}
    assert np.all(out <= mask)


def test_empty_mask_and_bad_arguments() -> None:
    """Empty input gives empty output; invalid scores and cuts raise."""
    empty = np.zeros((5, 5), np.uint8)
    assert rank_components(empty, np.zeros((5, 5), np.float32)).sum() == 0
    with pytest.raises(ValueError):
        rank_components(empty, np.zeros((5, 5), np.float32), score="area")
    with pytest.raises(ValueError):
        rank_components(empty, np.zeros((5, 5), np.float32), rel_cut=1.5)
    with pytest.raises(ValueError):
        component_table(empty, np.zeros((4, 5), np.float32))


def test_pipeline_e_contract_and_dispatch() -> None:
    """Dispatcher routes pipeline_e and the result follows the shared contract."""
    cfg = load_config(ROOT / "configs/pipeline_e.yaml")
    rng = np.random.default_rng(1)
    image = np.full((120, 120), 180, np.uint8)
    image[20:100, 20:100] = 200
    image[50:53, 40:80] = 90
    image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
    out = run_single_image(image, cfg)
    assert out["metadata"]["pipeline"] == "pipeline_e"
    assert out["mask"].shape == image.shape and out["mask"].dtype == np.uint8
    assert set(np.unique(out["mask"])) <= {0, 1}
    assert np.all(out["mask"] <= out["stages"]["07_candidates"] // 255)
    assert out["stats"]["defect_count"] <= 2
    assert "component_ranking" in out["stage_timings_s"]
    with pytest.raises(ValueError):
        run_pipeline_e(image.astype(np.float32), cfg)


def test_pipeline_e_deterministic() -> None:
    """Same input and config give bit-identical masks."""
    cfg = load_config(ROOT / "configs/pipeline_e.yaml")
    image = (np.indices((64, 64)).sum(0) % 256).astype(np.uint8)
    a = run_single_image(image, cfg)["mask"]
    b = run_single_image(image, cfg)["mask"]
    assert np.array_equal(a, b)


def test_frozen_config_hash_matches_record() -> None:
    """The committed Pipeline E config is byte-identical to the frozen record."""
    import hashlib

    record = json.loads((ROOT / "experiments/m04_improve/pipeline_e_freeze.json")
                        .read_text())
    digest = hashlib.sha256((ROOT / record["config"]).read_bytes()).hexdigest()
    assert digest == record["config_sha256"]


def test_seam_suppression_hand_case() -> None:
    """A 30x3 vertical bar in a 40x40 mask is a seam (30 >= 0.2*40, width 3 <= 40)."""
    from src.component_ranking import suppress_vertical_seams

    mask = np.zeros((40, 40), np.uint8)
    mask[5:35, 10:13] = 1      # tall thin seam -> removed
    mask[20:23, 25:28] = 1     # 3x3 defect -> kept
    out = suppress_vertical_seams(mask, 0.2, 40)
    assert out[:, 10:13].sum() == 0 and out[20:23, 25:28].sum() == 9
    # Width limit: a 30x50 tall wide blob is not a seam.
    wide = np.zeros((40, 60), np.uint8)
    wide[5:35, 5:55] = 1
    assert suppress_vertical_seams(wide, 0.2, 40).sum() == wide.sum()
    with pytest.raises(ValueError):
        suppress_vertical_seams(mask, 0.0, 40)


def test_pipeline_f_frozen_and_dispatched() -> None:
    """F config hash matches its freeze record and F dispatches with seam enabled."""
    import hashlib

    record = json.loads((ROOT / "experiments/m04_improve/pipeline_f_freeze.json")
                        .read_text())
    digest = hashlib.sha256((ROOT / record["config"]).read_bytes()).hexdigest()
    assert digest == record["config_sha256"]
    cfg = load_config(ROOT / "configs/pipeline_f.yaml")
    assert cfg["seam"]["enabled"] is True
    image = np.full((100, 100), 190, np.uint8)
    image[10:90, 48:52] = 60   # dark full-height seam
    image[30:34, 20:24] = 120  # small darker defect
    out = run_single_image(image, cfg)
    assert out["metadata"]["pipeline"] == "pipeline_f"
    assert out["mask"][:, 48:52].sum() == 0


def test_fast_frontend_matches_reference_notch() -> None:
    """rfft notch equals the full complex-FFT notch on a random uint8 image."""
    from src.fast_frontend import notch_filter_rfft
    from src.frequency import apply_frequency_mask
    from src.frequency_masks import vertical_axis_notch_mask

    rng = np.random.default_rng(3)
    for shape in [(64, 80), (59, 64), (65, 33)]:
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        ref = apply_frequency_mask(image, vertical_axis_notch_mask(shape, 8.0, 2.5))
        fast = notch_filter_rfft(image, 8.0, 2.5)
        assert np.abs(ref.astype(int) - fast.astype(int)).max() <= 1
        assert (ref != fast).mean() < 1e-3


def test_fast_frontend_mode_validation() -> None:
    """Unknown fast_frontend modes raise instead of silently falling back."""
    cfg = load_config(ROOT / "configs/pipeline_f.yaml")
    cfg["v2"]["fast_frontend"] = "turbo"
    with pytest.raises(ValueError):
        run_single_image(np.full((32, 32), 100, np.uint8), cfg)


def test_fast_config_differs_only_in_frontend_mode() -> None:
    """pipeline_f_fast equals the frozen F config except fast_frontend and labels."""
    frozen = load_config(ROOT / "configs/pipeline_f.yaml")
    fast = load_config(ROOT / "configs/pipeline_f_fast.yaml")
    assert fast["v2"].pop("fast_frontend") == "exact"
    assert fast["v2"] == frozen["v2"]
    assert fast["ranking"] == frozen["ranking"] and fast["seam"] == frozen["seam"]
    rng = np.random.default_rng(5)
    image = rng.integers(120, 220, (90, 110), dtype=np.uint8)
    a = run_single_image(image, frozen)["mask"]
    b = run_single_image(image, fast)["mask"]
    assert np.array_equal(a, b)
