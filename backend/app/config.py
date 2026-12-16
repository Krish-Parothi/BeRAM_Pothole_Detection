"""Configuration constants and filesystem paths for the BeRAM Road Defect API."""

from __future__ import annotations

import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"

WEIGHTS_PT_PATH = BACKEND_DIR / "weights" / "best.pt"

DATA_DIR = Path(os.environ.get("BERAM_DATA_DIR", str(BACKEND_DIR / "data")))
CAPTURES_DIR = DATA_DIR / "captures"
DB_PATH = DATA_DIR / "reports.db"

DEFAULT_CONF = float(os.environ.get("BERAM_CONF", "0.30"))
STATIC_IMGSZ = int(os.environ.get("BERAM_STATIC_IMGSZ", "640"))
LIVE_IMGSZ = int(os.environ.get("BERAM_LIVE_IMGSZ", "480"))

# Duplicate suppression defaults: same defect type within 8m and 15s
DEDUP_DISTANCE_METERS = float(os.environ.get("BERAM_DEDUP_METERS", "8.0"))
DEDUP_COOLDOWN_SECONDS = float(os.environ.get("BERAM_DEDUP_SECONDS", "15.0"))

