"""Configuration loader shared between Kaggle training and local inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOCOL_PATH = PROJECT_ROOT / "configs" / "cv31_protocol.json"


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """Load the frozen CV-31 experimental protocol."""
    cfg_path = Path(path) if path is not None else DEFAULT_PROTOCOL_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)
