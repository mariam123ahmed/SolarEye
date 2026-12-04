"""Pipelines: trivial and simple baselines plus Pipelines A, B, C.

Three pipelines of increasing sophistication for the segmentation track.
Each returns a 0/1 defect mask.  The intermediate-stage images are kept so the
notebook can display every stage.

MSPS defects are DARK spots on a BRIGHT cell, occupying only ~0.05 % of the
pixels.  Classical pipelines cannot match the deep-learning DACN reference
(mIoU 89 %) on this dataset; the goal of this project is to build the full
engineering lifecycle, to compare baselines against increasingly sophisticated
classical pipelines, and to honestly report where the classical approach
breaks down (see the report's failure analysis).

Pipeline A  : spatial enhancement  -> Otsu threshold            (binary)
Pipeline B  : enhancement          -> denoise    -> adaptive thresholding
Pipeline C  : invert -> CLAHE -> denoise -> white top-hat -> threshold ->
             morphological closing -> hole fill -> small-object removal

The default parameters are loaded from JSON config files in ``configs/``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from . import frequency as F
from typing import Optional

import cv2
import numpy as np

from . import enhancement as E
from . import morphology as M
from . import segmentation as S


# --------------------------------------------------------------------------- #
#  Stage intermediate container
# --------------------------------------------------------------------------- #
@dataclass
class StageRecord:
    name: str
    image: np.ndarray
    dtype: str
    range: str
    elapsed_ms: float = 0.0


# --------------------------------------------------------------------------- #
#  Trivial and simple baselines
# --------------------------------------------------------------------------- #
def baseline_trivial(img: np.ndarray) -> np.ndarray:
    """Trivial baseline: fixed global threshold of 127 on the raw grayscale.

    MSPS defects are DARK spots on a bright cell, so foreground = pixels below
    the threshold (``img < 127``).
    """
    return (img < 127).astype(np.uint8)


def baseline_simple(img: np.ndarray) -> np.ndarray:
    """Simple baseline: Otsu threshold + one 3x3 opening.

    The Otsu threshold is computed on the INVERTED image (defects become the
    bright class) so the standard ``> threshold`` rule returns the defects.
    """
    inv = (255 - img).astype(np.uint8)
    mask = S.otsu_threshold_np_mask(inv)
    se = M.selem("rect", 3)
    return M.opening_cv(mask, se)


# --------------------------------------------------------------------------- #
#  Pipeline A
# --------------------------------------------------------------------------- #
def pipeline_a(img: np.ndarray,
               enhance: str = "clahe",
               clahe_clip: float = 2.0) -> tuple[np.ndarray, list[StageRecord]]:
    """Pipeline A: spatial enhancement then Otsu threshold on the inverse.

    MSPS defects are dark spots on a bright cell, so we invert the image first;
    the dark defects become the bright class and the standard Otsu ``> t``
    rule picks them up.

    Stage flow (dtype, range):
        input   -> uint8 [0,255] (grayscale)
        invert  -> uint8 [0,255]
        enhance -> uint8 [0,255] (CLAHE on the inverted image)
        otsu    -> uint8 {0,1}   (binary mask of defect pixels)
    """
    stages: list[StageRecord] = []
    stages.append(StageRecord("input", img, "uint8", "[0,255]"))

    t = perf_counter()
    inv = (255 - img).astype(np.uint8)
    stages.append(StageRecord("invert", inv, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if enhance == "clahe":
        e = E.clahe(inv, clip_limit=clahe_clip)
    elif enhance == "histeq":
        e = E.histogram_equalize(inv)
    elif enhance == "gamma":
        e = E.gamma_transform(inv, 0.5)
    else:
        e = inv.copy()
    stages.append(StageRecord("enhance", e, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    mask = (S.otsu_threshold_np_mask(e) if np.ptp(img) else np.zeros_like(img))
    stages.append(StageRecord("otsu", mask, "uint8", "{0,1}", (perf_counter() - t)*1000))
    t = perf_counter()
    return mask, stages


# --------------------------------------------------------------------------- #
#  Pipeline B
# --------------------------------------------------------------------------- #
def pipeline_b(img: np.ndarray,
                enhance: str = "clahe",
                denoise: str = "median",
                ksize: int = 3,
                thresh: str = "adaptive",
                block: int = 31,
                C: float = -5.0) -> tuple[np.ndarray, list[StageRecord]]:
    """Pipeline B: enhancement -> denoise -> adaptive or Otsu threshold.

    Works on the inverted image so dark defects become bright.

    Stage flow:
        input   -> uint8 [0,255]
        invert  -> uint8 [0,255]
        enhance -> uint8 [0,255]
        denoise -> uint8 [0,255]
        thresh  -> uint8 {0,1}
    """
    stages: list[StageRecord] = []
    stages.append(StageRecord("input", img, "uint8", "[0,255]"))

    t = perf_counter()
    inv = (255 - img).astype(np.uint8)
    stages.append(StageRecord("invert", inv, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if enhance == "clahe":
        e = E.clahe(inv)
    elif enhance == "histeq":
        e = E.histogram_equalize(inv)
    elif enhance == "gamma":
        e = E.gamma_transform(inv, 0.5)
    else:
        e = inv.copy()
    stages.append(StageRecord("enhance", e, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if denoise == "median":
        d = E.median_blur_cv(e, ksize)
    elif denoise == "gaussian":
        d = E.gaussian_blur_cv(e, ksize)
    elif denoise == "mean":
        d = E.mean_blur_cv(e, ksize)
    else:
        d = e.copy()
    stages.append(StageRecord("denoise", d, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if thresh == "adaptive":
        mask = S.adaptive_threshold_cv(d, block=block, C=C)
    elif thresh == "otsu":
        mask = S.otsu_threshold_np_mask(d)
    elif thresh == "global":
        mask = S.global_threshold(d, 127)
    else:
        raise ValueError(f"Unknown threshold method: {thresh}")
    if not np.ptp(img):
        mask = np.zeros_like(img)
    stages.append(StageRecord("thresh", mask, "uint8", "{0,1}", (perf_counter() - t)*1000))
    t = perf_counter()
    return mask, stages


# --------------------------------------------------------------------------- #
#  Pipeline C (final)
# --------------------------------------------------------------------------- #
@dataclass
class PipelineCConfig:
    """Default final configuration - mirrored in configs/pipeline_c.json.

    Historical starting parameters; tune on the development set before
    selecting a final configuration.
    """
    enhance: str = "clahe"
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    denoise: str = "median"
    ksize: int = 3
    response_method: str = "tophat"
    tophat_se_size: int = 15
    tophat_se_shape: str = "ellipse"
    tophat_thresh: int = 25
    threshold_method: str = "fixed"
    local_k: float = 2.5
    local_window: int = 31
    adaptive_margin: float = 5.0
    frequency_filter: str = "gaussian"
    d0: float = 80
    morph_order: str = "close"
    fill: bool = True
    border_margin: int = 0
    line_length: int = 0
    closing_se_shape: str = "ellipse"
    closing_se_size: int = 3
    min_area: int = 3
    grade_a_pct: float = 0.01
    grade_b_pct: float = 0.10


def pipeline_c(img: np.ndarray,
               cfg: Optional[PipelineCConfig] = None
               ) -> tuple[np.ndarray, list[StageRecord]]:
    """Pipeline C: inversion + enhancement + denoise + white top-hat + morphology.

    The white top-hat (image minus opening) detects small bright features
    after inversion. Busbar leakage must be evaluated on development images.

    Stage flow:
        input    -> uint8 [0,255]
        invert   -> uint8 [0,255]
        enhance  -> uint8 [0,255]  (CLAHE, configurable clip)
        denoise  -> uint8 [0,255]  (median 3x3)
        white_tophat -> uint8 [0,255]  (small bright features of the inverted img)
        threshold-> uint8 {0,1}    (fixed threshold on the top-hat response)
        close    -> uint8 {0,1}    (connect nearby defect pixels)
        fill     -> uint8 {0,1}    (fill holes inside defect regions)
        remove   -> uint8 {0,1}    (drop components < min_area)
    """
    if cfg is None:
        cfg = selected_c_config()
    stages: list[StageRecord] = []
    stages.append(StageRecord("input", img, "uint8", "[0,255]"))

    t = perf_counter()
    inv = (255 - img).astype(np.uint8)
    stages.append(StageRecord("invert", inv, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if cfg.enhance == "clahe":
        e = E.clahe(inv, clip_limit=cfg.clahe_clip, tile=cfg.clahe_tile)
    elif cfg.enhance == "histeq":
        e = E.histogram_equalize(inv)
    else:
        e = inv.copy()
    stages.append(StageRecord("enhance", e, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if cfg.denoise == "median":
        d = E.median_blur_cv(e, cfg.ksize)
    elif cfg.denoise == "gaussian":
        d = E.gaussian_blur_cv(e, cfg.ksize)
    elif cfg.denoise == "mean":
        d = E.mean_blur_cv(e, cfg.ksize)
    elif cfg.denoise == "frequency":
        d = F.apply_frequency_filter(e, F.LOWPASS[cfg.frequency_filter](e.shape, cfg.d0))
    else:
        d = e.copy()
    stages.append(StageRecord("denoise", d, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    # Black top-hat = closing(image) - image -> highlights small dark blobs.
    # On the INVERTED image, dark defects are bright, so we use the WHITE
    # top-hat (opening subtracted from image) which finds small bright blobs.
    se_top = M.selem(cfg.tophat_se_shape, cfg.tophat_se_size)
    white_tophat = cv2.morphologyEx(d, cv2.MORPH_TOPHAT, se_top,
                                   borderType=cv2.BORDER_REPLICATE)
    if cfg.response_method == "multiscale":
        # Small structures may disappear at a single scale; blend fine and coarse responses.
        sizes = sorted({max(3, (cfg.tophat_se_size // 2) | 1), cfg.tophat_se_size})
        responses = [cv2.morphologyEx(d, cv2.MORPH_TOPHAT, M.selem("ellipse", k),
                                    borderType=cv2.BORDER_REPLICATE) for k in sizes]
        white_tophat = cv2.addWeighted(responses[0], 0.5, responses[-1], 0.5, 0)
    elif cfg.response_method == "multiscale_max":
        # Preserve strong responses at either fine or coarse scales; dev candidate only.
        sizes = sorted({max(3, (cfg.tophat_se_size // 2) | 1), cfg.tophat_se_size})
        responses = [cv2.morphologyEx(d, cv2.MORPH_TOPHAT, M.selem("ellipse", k),
                                    borderType=cv2.BORDER_REPLICATE) for k in sizes]
        white_tophat = np.maximum.reduce(responses)
    elif cfg.response_method == "directional":
        # A dark line spanning a long axis often belongs to the regular grid.
        # Subtract its directional opening in grayscale, before thresholding.
        length = max(31, cfg.tophat_se_size * 3)
        line = np.maximum(
            cv2.morphologyEx(white_tophat, cv2.MORPH_OPEN,
                             np.ones((1, length), np.uint8),
                             borderType=cv2.BORDER_REPLICATE),
            cv2.morphologyEx(white_tophat, cv2.MORPH_OPEN,
                             np.ones((length, 1), np.uint8),
                             borderType=cv2.BORDER_REPLICATE))
        white_tophat = cv2.subtract(white_tophat, line)
    elif cfg.response_method != "tophat":
        raise ValueError(f"Unknown response method: {cfg.response_method}")
    stages.append(StageRecord("white_tophat", white_tophat, "uint8", "[0,255]", (perf_counter() - t)*1000))
    t = perf_counter()

    if cfg.threshold_method == "local_std":
        x = white_tophat.astype(np.float32)
        w = (cfg.local_window, cfg.local_window)
        mean = cv2.boxFilter(x, -1, w, borderType=cv2.BORDER_REPLICATE)
        mean2 = cv2.boxFilter(x*x, -1, w, borderType=cv2.BORDER_REPLICATE)
        local = mean + cfg.local_k * np.sqrt(np.maximum(mean2 - mean*mean, 0))
        mask = (x > np.maximum(local, cfg.tophat_thresh)).astype(np.uint8)
    elif cfg.threshold_method == "otsu":
        mask = S.otsu_threshold_np_mask(white_tophat)
    elif cfg.threshold_method == "adaptive":
        mask = S.local_contrast_mask(white_tophat, block=cfg.local_window,
                                     margin=cfg.adaptive_margin, floor=cfg.tophat_thresh)
    elif cfg.threshold_method == "fixed":
        mask = S.global_threshold(white_tophat, cfg.tophat_thresh)
    else:
        raise ValueError(f"Unknown threshold method: {cfg.threshold_method}")
    if cfg.line_length:
        # Suppress long directional responses, not all pixels near a busbar.
        l = cfg.line_length
        horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1,l), np.uint8))
        vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((l,1), np.uint8))
        mask &= 1 - (horizontal | vertical)
    if cfg.border_margin:
        m = cfg.border_margin
        mask[:m,:] = mask[-m:,:] = mask[:,:m] = mask[:,-m:] = 0
    stages.append(StageRecord("threshold", mask.copy(), "uint8", "{0,1}", (perf_counter() - t)*1000))
    t = perf_counter()

    se = M.selem(cfg.closing_se_shape, cfg.closing_se_size)
    if cfg.morph_order == "none":
        closed = mask.copy()
    elif cfg.morph_order == "open_close":
        closed = M.closing_cv(M.opening_cv(mask, se), se)
    elif cfg.morph_order == "close_open":
        closed = M.opening_cv(M.closing_cv(mask, se), se)
    else:
        closed = M.closing_cv(mask, se)
    stages.append(StageRecord("close", closed, "uint8", "{0,1}", (perf_counter() - t)*1000))
    t = perf_counter()

    filled = M.fill_holes(closed) if cfg.fill else closed.copy()
    stages.append(StageRecord("fill", filled, "uint8", "{0,1}", (perf_counter() - t)*1000))
    t = perf_counter()

    final = M.remove_small_objects(filled, cfg.min_area)
    stages.append(StageRecord("remove_small", final, "uint8", "{0,1}", (perf_counter() - t)*1000))
    t = perf_counter()
    return final, stages


# --------------------------------------------------------------------------- #
#  Dispatch
# --------------------------------------------------------------------------- #
PIPELINES = {
    "trivial": baseline_trivial,
    "simple": baseline_simple,
    "A": lambda im: pipeline_a(im),
    "B": lambda im: pipeline_b(im),
    "C": lambda im: pipeline_c(im),
}


def run_pipeline(img: np.ndarray, name: str) -> np.ndarray:
    """Run a named pipeline and return only the final mask."""
    result = PIPELINES[name](img)
    return result[0] if isinstance(result, tuple) else result


def load_c_config(path=None):
    """Load the actual executable configuration (defaults until tuned)."""
    if path is None:
        path = Path(__file__).resolve().parents[1] / "configs" / "pipeline_c.json"
    with open(path) as f:
        payload = json.load(f)
    return PipelineCConfig(**payload["parameters"])


def selected_pipeline():
    """Return frozen selection if available; C is an untuned candidate otherwise."""
    path = Path(__file__).resolve().parents[1] / "configs" / "final_config.json"
    if path.exists():
        with path.open() as f:
            return json.load(f)["selected_pipeline"]
    return "C"


def selected_c_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "final_config.json"
    if path.exists():
        with path.open() as f:
            return PipelineCConfig(**json.load(f)["pipeline_c"])
    return load_c_config()
