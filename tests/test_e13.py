from pathlib import Path
import sys, json, hashlib

ROOT = Path(__file__).resolve().parent.parent / "experiments/m04"

sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pytest
from candidate import refine, run, candidates, long_dark_lines
from src.config import load_config

BASE = load_config(ROOT.parents[1] / "configs/pipeline_d.yaml")["v2"]
C = {"mode": "confidence", "confidence": 0.27, "seam_shape": True}


def test_candidate_grid_budget():
    cs = candidates()
    assert len(cs) == 18 and len({x["candidate"] for x in cs}) == 18


def test_low_confidence_component_rejected():
    a = np.full((100, 100), 150, np.uint8)
    r = np.zeros_like(a, dtype=np.float32)
    r[40:50, 40:50] = 0.24
    m, _ = refine(a, np.ones_like(a), r, BASE, C)
    assert m.sum() == 0


def test_small_confident_defect_retained():
    a = np.full((100, 100), 150, np.uint8)
    r = np.zeros_like(a, dtype=np.float32)
    r[40:50, 40:50] = 0.4
    m, _ = refine(a, np.ones_like(a), r, BASE, C)
    assert m[43, 43] and m.sum() == 100


def test_long_vertical_seam_removed_but_short_defect_retained():
    a = np.full((100, 100), 150, np.uint8)
    r = np.zeros_like(a, dtype=np.float32)
    r[15:85, 20:25] = 0.5
    r[40:50, 60:70] = 0.5
    m, _ = refine(a, np.ones_like(a), r, BASE, C)
    assert m[:, 20:25].sum() == 0 and m[45, 65]


def test_cannot_predict_outside_image_only_roi():
    a = np.full((100, 100), 150, np.uint8)
    roi = np.ones_like(a)
    roi[:50] = 0
    r = np.full_like(a, 0.5, dtype=np.float32)
    m, _ = refine(a, roi, r, BASE, C)
    assert not m[:50].any()


def test_determinism_and_input_immutability():
    a = np.random.default_rng(42).integers(100, 200, (70, 80), dtype=np.uint8)
    b = a.copy()
    x = run(a, BASE, C)["mask"]
    y = run(a, BASE, C)["mask"]
    assert np.array_equal(a, b) and np.array_equal(x, y)
    assert x.shape == a.shape and x.dtype == np.uint8 and set(np.unique(x)) <= {0, 1}


@pytest.mark.parametrize("value", [0, 150, 255])
def test_uniform_image_no_crash(value):
    a = np.full((80, 90), value, np.uint8)
    out = run(a, BASE, C)
    assert out["mask"].shape == a.shape and np.isfinite(out["runtime_s"])


def test_freeze_and_canonical_config_hashes():
    f = json.loads((ROOT / "candidate_freeze.json").read_text())
    assert (
        f["source_sha256"]
        == hashlib.sha256((ROOT / "candidate.py").read_bytes()).hexdigest()
    )
    raw = (ROOT.parents[1] / "configs/pipeline_d.yaml").read_bytes()
    assert f["canonical_D_sha256"] == hashlib.sha256(raw).hexdigest()


def test_jpeg_mask_decoding_rule():
    assert np.array_equal(
        np.array([0, 7, 127, 128, 248, 255], np.uint8) >= 128, [0, 0, 0, 1, 1, 1]
    )


@pytest.mark.parametrize("idx", range(1, 5))
def test_frozen_dispatch(idx):
    from src.pipeline import run_single_image

    repo = ROOT.parents[1]
    image = cv2.imread(str(repo / f"app/examples/example_{idx}_image.png"), 0)
    cfg = load_config(repo / "configs/pipeline_e13.yaml")
    frozen = json.loads((ROOT / "candidate_freeze.json").read_text())["study_candidate"]
    assert cfg["candidate"] == frozen and cfg["v2"] == BASE
    actual = run_single_image(image, cfg)
    ref = run(image, BASE, frozen)
    for k in ("mask", "cell_roi", "response"):
        np.testing.assert_array_equal(actual[k], ref[k])
    assert actual["stats"] == ref["stats"]
