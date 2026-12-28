"""Where things live on disk. Every path can be moved with ``MUSIQ_HOME``."""

from __future__ import annotations

import os
from pathlib import Path


def _find_home() -> Path:
    if env := os.environ.get("MUSIQ_HOME"):
        return Path(env).expanduser().resolve()
    # src/musiq/paths.py -> repository root, when running from a checkout.
    checkout = Path(__file__).resolve().parents[2]
    return checkout if (checkout / "data").is_dir() else Path.cwd()


HOME = _find_home()
CATALOG = HOME / "data" / "catalog.csv.gz"
CONFIGS = HOME / "configs"
MODELS = HOME / "models"
RESULTS = HOME / "results"
RUNS = HOME / "runs"
WEB_DIST = HOME / "web" / "dist"
DATABASE = Path(os.environ.get("MUSIQ_DB", HOME / "var" / "musiq.db"))
