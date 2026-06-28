from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "智巡慧眼",
        "title": "智巡慧眼多模态识别系统",
        "scenario": "校园与园区场景的视频巡检和目标识别",
    },
    "general_model": {
        "weights": "yolo11n.pt",
        "conf": 0.35,
        "iou": 0.45,
        "device": "auto",
        "imgsz": 640,
    },
    "plate_model": {
        "enabled": True,
        "local_path": "data/weights/license_plate.pt",
        "hf_repo": "morsetechlab/yolov11-license-plate-detection",
        "preferred_files": ["yolov11n-license-plate.pt", "best.pt"],
        "conf": 0.30,
        "iou": 0.45,
        "crop_padding_ratio": 0.08,
    },
    "ocr": {
        "backend": "easyocr",
        "languages": ["ch_sim", "en"],
        "use_gpu": "auto",
        "min_confidence": 0.15,
    },
    "labels": {
        "show_confidence": True,
        "show_original_class": True,
        "colors": {
            "person": [255, 72, 72],
            "animal": [84, 214, 44],
            "object": [64, 128, 255],
            "plate": [255, 191, 0],
        },
        "chinese_names": {
            "person": "人",
            "animal": "动物",
            "object": "物体",
            "plate": "车牌",
        },
    },
    "rules": {
        "animal_intrusion": {"enabled": True},
        "crowding": {"enabled": True, "person_threshold": 5},
        "plate_blacklist": {"enabled": False, "path": "configs/plate_blacklist_example.txt"},
        "plate_whitelist": {"enabled": False, "path": "configs/plate_whitelist_example.txt"},
        "restricted_zone": {
            "enabled": False,
            "monitored_categories": ["person", "animal"],
            "polygon": [[120, 120], [520, 120], [520, 420], [120, 420]],
        },
    },
    "video": {
        "process_every_n_frame": 1,
        "save_logs": True,
        "codec": "mp4v",
    },
    "camera": {
        "default_index": 0,
        "window_name": "智巡慧眼实时检测",
        "enable_plate_in_realtime": True,
        "save_snapshots": True,
        "save_summary": True,
        "save_video": False,
        "video_codec": "mp4v",
        "stream_every": 0.35,
        "stream_time_limit": 120,
    },
    "ui": {
        "host": "127.0.0.1",
        "port": 7860,
        "share": False,
        "open_in_browser": True,
        "font_path": "",
        "box_width": 4,
        "title_bar_height": 34,
    },
    "outputs": {
        "root_dir": "data/outputs",
        "logs_dir": "data/logs",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in (override or {}).items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    config_file = Path(config_path).expanduser().resolve() if config_path else project_root / "configs" / "app_config.yaml"
    config = deepcopy(DEFAULT_CONFIG)

    if config_file.exists():
        with config_file.open("r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        config = deep_merge(config, user_cfg)

    config["_meta"] = {
        "project_root": str(project_root),
        "config_path": str(config_file),
    }
    return config


def resolve_project_path(config: dict[str, Any], path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    project_root = Path(config["_meta"]["project_root"])
    return (project_root / path).resolve()
