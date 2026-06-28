from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.constants import CATEGORY_EN_TO_CN


class Visualizer:
    def __init__(self, config: dict):
        self.config = config
        label_cfg = config.get("labels", {})
        self.colors = {key: tuple(value) for key, value in label_cfg.get("colors", {}).items()}
        self.cn_names = label_cfg.get("chinese_names", CATEGORY_EN_TO_CN)
        self.box_width = int(config.get("ui", {}).get("box_width", 4))
        font_path = self._find_font_path()
        self.font_small = self._load_font(font_path, 20)
        self.font_big = self._load_font(font_path, 22)

    def _find_font_path(self) -> str:
        ui_cfg = self.config.get("ui", {})
        user_font = ui_cfg.get("font_path", "")
        candidate_paths = [
            user_font,
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ]
        for path_str in candidate_paths:
            if path_str and Path(path_str).exists():
                return path_str
        return ""

    def _load_font(self, font_path: str, size: int):
        try:
            if font_path:
                return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass
        return ImageFont.load_default()

    def _make_label_text(self, det: dict) -> str:
        category = det.get("category", "object")
        category_label = det.get("category_label") or self.cn_names.get(category, category)
        if det.get("is_plate", False):
            plate_text = det.get("text") or "未识别"
            return f"{category_label} | {plate_text}"

        label = category_label
        if self.config.get("labels", {}).get("show_original_class", True) and det.get("class_name"):
            label += f" | {det['class_name']}"
        if self.config.get("labels", {}).get("show_confidence", True):
            label += f" {float(det.get('score', 0.0)):.2f}"
        return label

    def _draw_box_with_label(self, draw: ImageDraw.ImageDraw, box, color: tuple[int, int, int], label_text: str) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=self.box_width)
        if not label_text:
            return
        text_bbox = draw.textbbox((0, 0), label_text, font=self.font_small)
        pad_x, pad_y = 6, 4
        box_width = (text_bbox[2] - text_bbox[0]) + pad_x * 2
        box_height = (text_bbox[3] - text_bbox[1]) + pad_y * 2
        label_x1 = x1
        label_y1 = max(0, y1 - box_height - 2)
        label_x2 = x1 + box_width
        label_y2 = label_y1 + box_height
        draw.rectangle([label_x1, label_y1, label_x2, label_y2], fill=color)
        draw.text((label_x1 + pad_x, label_y1 + pad_y - 1), label_text, font=self.font_small, fill=(0, 0, 0))

    def _draw_header(self, draw: ImageDraw.ImageDraw, width: int, stats: dict, alerts: list[dict]) -> None:
        bar_height = int(self.config.get("ui", {}).get("title_bar_height", 34))
        draw.rectangle([0, 0, width, bar_height], fill=(26, 26, 26))
        header = (
            f"人:{stats.get('person_count', 0)}  "
            f"动物:{stats.get('animal_count', 0)}  "
            f"物体:{stats.get('object_count', 0)}  "
            f"车牌:{stats.get('plate_count', 0)}  "
            f"延迟:{stats.get('latency_ms', 0):.1f}ms"
        )
        draw.text((10, 6), header, font=self.font_big, fill=(255, 255, 255))
        if alerts:
            alert_text = "；".join(alert.get("message", "") for alert in alerts[:2])
            draw.text((10, bar_height + 6), alert_text, font=self.font_small, fill=(255, 80, 80))

    def draw(self, image_bgr, detections: list[dict], plates: list[dict], stats: dict, alerts: list[dict]):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)
        _, width = image_bgr.shape[:2]
        self._draw_header(draw, width, stats, alerts)

        for det in detections:
            color = self.colors.get(det.get("category", "object"), (255, 255, 255))
            self._draw_box_with_label(draw, det.get("bbox", [0, 0, 1, 1]), color, self._make_label_text(det))

        for plate in plates:
            plate_det = {
                "bbox": plate.get("bbox", [0, 0, 1, 1]),
                "text": plate.get("text", ""),
                "category": "plate",
                "category_label": self.cn_names.get("plate", "车牌"),
                "is_plate": True,
            }
            color = self.colors.get("plate", (255, 191, 0))
            self._draw_box_with_label(draw, plate_det["bbox"], color, self._make_label_text(plate_det))

        return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
