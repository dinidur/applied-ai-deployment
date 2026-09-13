"""Central configuration for the PaddyScan frontend.

Everything that a deployer might want to change lives here, and every value
can be overridden with an environment variable so the same code runs on a
laptop, in Docker, or on a shared server without edits.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Branding
# --------------------------------------------------------------------------
APP_NAME = os.getenv("APP_NAME", "PaddyScan")
APP_TAGLINE = os.getenv("APP_TAGLINE", "Rice Leaf Disease Classifier")

# --------------------------------------------------------------------------
# Backend (Flask inference API — see ../Backend/app.py)
# --------------------------------------------------------------------------
API_URL = os.getenv("PADDY_API_URL", "http://127.0.0.1:5000").rstrip("/")
PREDICT_ENDPOINT = f"{API_URL}/predict"
HEALTH_ENDPOINT = f"{API_URL}/"
REQUEST_TIMEOUT = float(os.getenv("PADDY_API_TIMEOUT", "30"))
HEALTH_TIMEOUT = float(os.getenv("PADDY_HEALTH_TIMEOUT", "3"))

# --------------------------------------------------------------------------
# Model contract — must stay in sync with the training notebook and Backend
# --------------------------------------------------------------------------
CLASSES = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
]
INPUT_SIZE = (224, 224)

# Below this top-1 probability the UI shows a "verify manually" caution.
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("PADDY_LOW_CONFIDENCE", "0.55"))

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
DATASET_DIR = Path(
    os.getenv("PADDY_DATASET_DIR", PROJECT_ROOT / "dataset" / "train_images")
)
STYLES_PATH = FRONTEND_DIR / "styles.css"

# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------
SERVER_NAME = os.getenv("PADDY_HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("PADDY_PORT", "7860"))
SHARE = os.getenv("PADDY_SHARE", "false").lower() in {"1", "true", "yes"}
MAX_BATCH_FILES = int(os.getenv("PADDY_MAX_BATCH", "24"))
