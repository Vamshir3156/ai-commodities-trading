from __future__ import annotations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
REPORTS_DIR = DATA_DIR / "reports"

for _p in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
    _p.mkdir(parents=True, exist_ok=True)
