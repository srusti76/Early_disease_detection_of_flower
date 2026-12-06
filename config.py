"""Application configuration for the web-based Smart Flower Infection Detection system."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FLOWER_WEB_DATA_DIR", BASE_DIR / "data"))
DATABASE_PATH = Path(os.environ.get("FLOWER_WEB_DB_PATH", DATA_DIR / "flower_detection.db"))
UPLOAD_DIR = Path(os.environ.get("FLOWER_WEB_UPLOAD_DIR", DATA_DIR / "uploads"))

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

CLASSIFICATION_CATEGORIES = [
    "Healthy",
    "Suspected infection",
    "Visible infection",
    "Natural ageing",
    "Physical damage",
    "Uncertain",
]

ALERT_CATEGORIES = {"Suspected infection", "Visible infection"}
DEFAULT_CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.55"))
