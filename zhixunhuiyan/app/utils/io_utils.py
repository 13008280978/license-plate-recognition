from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import resolve_project_path


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_project_dir(config: dict[str, Any], relative_path: str | Path) -> Path:
    target = resolve_project_path(config, relative_path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def now_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return target


def load_text_set(path: str | Path) -> set[str]:
    target = Path(path)
    if not target.exists():
        return set()
    values: set[str] = set()
    with target.open("r", encoding="utf-8") as f:
        for raw in f:
            item = raw.strip().upper()
            if item:
                values.add(item)
    return values
