from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def clip_box(box: Iterable[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(0, min(int(round(x2)), width - 1))
    y2 = max(0, min(int(round(y2)), height - 1))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return x1, y1, x2, y2


def expand_box(box: Iterable[float], image_shape: tuple[int, int, int], pad_ratio: float = 0.08) -> tuple[int, int, int, int]:
    height, width = image_shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio
    return clip_box((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)


def bbox_center(box: Iterable[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0


def point_in_polygon(point: tuple[float, float], polygon: list[list[int]]) -> bool:
    if not polygon:
        return False
    px, py = point
    contour = np.array([(int(x), int(y)) for x, y in polygon], dtype=np.int32)
    return cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0
