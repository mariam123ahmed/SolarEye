"""Data loading, splitting and controlled degradation.

This module is the single entry point for every image in the project.  No
other module reads a PNG file directly; everything goes through
:func:`load_image` and :func:`load_mask`, which guarantees consistent BGR->RGB
conversion, dtype and value range.  Controlled degradation (Gaussian, salt &
pepper, speckle, Poisson noise) is implemented here with a fixed seed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from .config import (
    IMG_HEIGHT, IMG_WIDTH, SEED,
    TEST_IMG_DIR, TEST_MASK_DIR,
    TRAIN_IMG_DIR, TRAIN_MASK_DIR,
)


# --------------------------------------------------------------------------- #
#  Consistent loading
# --------------------------------------------------------------------------- #
def _read_rgb(path: str) -> np.ndarray:
    """Read an image file and return an ``RGB`` ``uint8`` array.

    OpenCV reads BGR; we swap to RGB exactly once, here, so that no later stage
    has to remember.  ``-1`` keeps the alpha channel out of the array.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"image not found: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def load_image(path: str, as_gray: bool = True, resize: bool = True) -> np.ndarray:
    """Load an RGB image and (by default) return a ``uint8`` grayscale array.

    Parameters
    ----------
    path : str
        Path to a PNG/JPG file.
    as_gray : bool
        If ``True`` the image is converted to grayscale with
        ``0.299 R + 0.587 G + 0.114 B`` (the ITU-R BT.601 luma) and returned as
        ``uint8`` in ``[0, 255]``.  If ``False`` the RGB image is returned.
    resize : bool
        If ``True`` the image is resized to the canonical ``640 x 590`` so that
        every stage works on the same geometry.
    """
    rgb = _read_rgb(path)
    return prepare_rgb(rgb, as_gray, resize)


def prepare_rgb(rgb: np.ndarray, as_gray: bool = True, resize: bool = True) -> np.ndarray:
    """Normalize an RGB upload or file using the same preprocessing path."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a uint8 RGB image with three channels")
    if resize and rgb.shape[:2] != (IMG_HEIGHT, IMG_WIDTH):
        rgb = cv2.resize(rgb, (IMG_WIDTH, IMG_HEIGHT),
                         interpolation=cv2.INTER_AREA)
    if not as_gray:
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray.astype(np.uint8)


def load_mask(path: str, resize: bool = True) -> np.ndarray:
    """Load a binary ground-truth mask and return it as ``uint8`` in ``{0,1}``.

    The MSPS ``labels01`` folder already contains 0/1 masks; we still call
    ``> 0`` so that the same function works for the ``labels`` folder (0/255)
    if it is ever used.
    """
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"mask not found: {path}")
    if resize and m.shape[:2] != (IMG_HEIGHT, IMG_WIDTH):
        m = cv2.resize(m, (IMG_WIDTH, IMG_HEIGHT),
                       interpolation=cv2.INTER_NEAREST)
    return (m > 0).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  File listing and splitting
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    """Container for a development/test split."""
    train_files: list[str]
    test_files: list[str]
    train_dir: str
    train_mask_dir: str
    test_dir: str
    test_mask_dir: str


def list_split(split: str) -> list[str]:
    """Return the sorted list of file names for ``'train'`` or ``'test'``."""
    if split == "train":
        d = TRAIN_IMG_DIR
    elif split == "test":
        d = TEST_IMG_DIR
    else:
        raise ValueError(f"unknown split {split!r}")
    return sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))


def make_dev_test_split(dev_ratio: float = 0.7, seed: int = SEED) -> Split:
    """Build a development/test split from the official *training* folder.

    The official test set is held back entirely and used only at the very end.
    From the 1,004 official training images we take ``dev_ratio`` for
    development (tuning) and the remainder as an internal validation set used
    to choose the final configuration.  The split is deterministic.
    """
    files = list_split("train")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(files))
    files = [files[i] for i in perm]
    n_dev = int(round(dev_ratio * len(files)))
    return Split(
        train_files=files[:n_dev],          # development set
        test_files=files[n_dev:],            # internal validation set
        train_dir=str(TRAIN_IMG_DIR),
        train_mask_dir=str(TRAIN_MASK_DIR),
        test_dir=str(TRAIN_IMG_DIR),
        test_mask_dir=str(TRAIN_MASK_DIR),
    )


def iter_pairs(files: Iterable[str], img_dir: str, mask_dir: str,
               as_gray: bool = True):
    """Yield ``(image, mask, filename)`` tuples for the given file list."""
    for fn in files:
        img = load_image(os.path.join(img_dir, fn), as_gray=as_gray)
        mask = load_mask(os.path.join(mask_dir, fn))
        yield img, mask, fn


# --------------------------------------------------------------------------- #
#  Controlled degradation
# --------------------------------------------------------------------------- #
def add_gaussian(img: np.ndarray, sigma: float, seed: int = SEED) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation ``sigma``."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float, seed: int = SEED) -> np.ndarray:
    """Add salt & pepper noise: a fraction ``amount`` of pixels flipped to 0/255."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    n_pix = img.size
    if not 0 <= amount <= 1:
        raise ValueError("Salt-and-pepper amount must be in [0,1]")
    indices = rng.choice(n_pix, size=round(amount*n_pix), replace=False)
    half = len(indices)//2
    out.flat[indices[:half]] = 255
    out.flat[indices[half:]] = 0
    return out


def add_speckle(img: np.ndarray, var: float, seed: int = SEED) -> np.ndarray:
    """Multiplicative speckle noise: ``out = img * (1 + n)``, ``n ~ N(0, var)``."""
    rng = np.random.default_rng(seed)
    n = rng.normal(0.0, np.sqrt(var), img.shape)
    return np.clip(img * (1.0 + n), 0, 255).astype(np.uint8)


def add_poisson(img: np.ndarray, peak: float, seed: int = SEED) -> np.ndarray:
    """Poisson noise scaled by ``peak`` (higher peak -> more signal -> more noise)."""
    # ``random_noise`` with mode='poisson' uses the image values as the rate;
    # scaling up by ``peak`` lets us control the noise level.
    rng = np.random.default_rng(seed)
    vals = peak * (img.astype(np.float32) / 255.0)
    noisy = rng.poisson(vals).astype(np.float32) / peak * 255.0
    return np.clip(noisy, 0, 255).astype(np.uint8)


def degrade(img: np.ndarray, noise: str, level: float, seed: int = SEED) -> np.ndarray:
    """Dispatch to one of the four noise models.

    Parameters
    ----------
    noise : {'gaussian', 'sp', 'speckle', 'poisson'}
        Noise model.  ``'sp'`` is salt & pepper.
    level : float
        Gaussian: sigma in gray levels; SP: fraction of corrupted pixels;
        Speckle: variance of the multiplier; Poisson: peak scaling factor.
    """
    if noise == "gaussian":
        return add_gaussian(img, level, seed)
    if noise == "sp":
        return add_salt_pepper(img, level, seed)
    if noise == "speckle":
        return add_speckle(img, level, seed)
    if noise == "poisson":
        return add_poisson(img, level, seed)
    raise ValueError(f"unknown noise {noise!r}")
