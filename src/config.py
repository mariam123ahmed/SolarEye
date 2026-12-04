"""Project-wide configuration constants.

Every module imports paths and constants from here so that no path is
hard-coded in more than one place (a project requirement).
"""
from pathlib import Path
import os

# Repository root (one level up from this file).
ROOT = Path(__file__).resolve().parent.parent

# Dataset location.  The raw MSPS archive is unzipped here by ``data/download.sh``.
DATA_DIR = Path(os.environ.get("MSPS_DATA_DIR", ROOT / "data" / "raw" / "MSPS"))
TRAIN_IMG_DIR = DATA_DIR / "train" / "images"
TRAIN_MASK_DIR = DATA_DIR / "train" / "labels01"   # 0/1 binary masks
TEST_IMG_DIR = DATA_DIR / "test" / "images"
TEST_MASK_DIR = DATA_DIR / "test" / "labels01"

# Where intermediate artefacts (figures, CSV logs, prediction masks) are written.
EXPERIMENTS_DIR = Path(os.environ.get("MSPS_EXPERIMENTS_DIR", ROOT / "experiments"))
FIGURES_DIR = EXPERIMENTS_DIR / "figures"
LOGS_DIR = EXPERIMENTS_DIR / "logs"
PRED_DIR = EXPERIMENTS_DIR / "predictions"

# Fixed image geometry used by every pipeline stage so that all images pass
# through with identical dimensions.
IMG_HEIGHT = 590
IMG_WIDTH = 640

# Reproducibility: a single seed drives every random stage.
SEED = 42
