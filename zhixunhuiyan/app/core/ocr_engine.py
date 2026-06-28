from __future__ import annotations

import cv2

from app.constants import PLATE_ALLOWED_CHARS
from app.utils.text_utils import (
    choose_best_plate,
    combine_plate_segments,
    extract_plate_prefix,
    extract_plate_suffix,
    normalize_plate_text,
    plate_regex_score,
)


class PlateOCREngine:
    def __init__(self, config: dict):
        self.config = config
        self.reader = None
        self.enabled = True
        self.error_message = ""
        self.allowlist = "".join(sorted(PLATE_ALLOWED_CHARS))

    def _resolve_gpu(self) -> bool:
        option = self.config.get("ocr", {}).get("use_gpu", "auto")
        if isinstance(option, bool):
            return option
        if str(option).lower() not in {"auto", ""}:
            return str(option).lower() in {"true", "1", "yes", "gpu"}
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _ensure_reader(self) -> None:
        if self.reader is not None or not self.enabled:
            return
        try:
            import easyocr

            languages = self.config.get("ocr", {}).get("languages", ["ch_sim", "en"])
            self.reader = easyocr.Reader(languages, gpu=self._resolve_gpu(), verbose=False)
        except Exception as exc:
            self.enabled = False
            self.error_message = f"OCR 初始化失败：{exc}"
            self.reader = None

    @staticmethod
    def _resize_gray_plate(gray, target_height: int):
        scale = max(2.0, float(target_height) / max(1, gray.shape[0]))
        new_height = max(1, int(round(gray.shape[0] * scale)))
        new_width = max(1, int(round(gray.shape[1] * scale * 1.35)))
        return cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

    def _make_variant(self, gray, *, target_height: int, invert: bool = False, threshold: bool = False, clahe: bool = False):
        base = gray
        if clahe:
            base = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(base)
        if invert:
            base = 255 - base
        resized = self._resize_gray_plate(base, target_height)
        if threshold:
            resized = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    def _preprocess_variants(self, crop, accurate: bool = False):
        if crop is None or crop.size == 0:
            return []
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        target_height = 320 if accurate else 160
        variants = [
            crop,
            self._make_variant(gray, target_height=target_height, invert=False, threshold=False, clahe=False),
            self._make_variant(gray, target_height=target_height, invert=True, threshold=False, clahe=False),
            self._make_variant(gray, target_height=target_height, invert=False, threshold=True, clahe=False),
            self._make_variant(gray, target_height=target_height, invert=True, threshold=True, clahe=False),
        ]
        if accurate:
            variants.extend(
                [
                    self._make_variant(gray, target_height=target_height, invert=False, threshold=False, clahe=True),
                    self._make_variant(gray, target_height=target_height, invert=True, threshold=False, clahe=True),
                    self._make_variant(gray, target_height=target_height, invert=False, threshold=True, clahe=True),
                    self._make_variant(gray, target_height=target_height, invert=True, threshold=True, clahe=True),
                ]
            )
        return variants

    def _segment_variants(self, crop, kind: str):
        if crop is None or crop.size == 0:
            return []
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        target_height = 280 if kind == "prefix" else 240
        if kind == "prefix":
            return [
                self._make_variant(gray, target_height=target_height, invert=True, threshold=False, clahe=False),
                self._make_variant(gray, target_height=target_height, invert=True, threshold=True, clahe=True),
            ]
        return [
            self._make_variant(gray, target_height=target_height, invert=False, threshold=False, clahe=False),
            self._make_variant(gray, target_height=target_height, invert=True, threshold=False, clahe=False),
            self._make_variant(gray, target_height=target_height, invert=False, threshold=True, clahe=False),
        ]

    def _readtext(self, image_variant):
        try:
            return self.reader.readtext(
                image_variant,
                detail=1,
                paragraph=False,
                decoder="beamsearch",
                beamWidth=5,
            )
        except TypeError:
            return self.reader.readtext(image_variant, detail=1, paragraph=False)
        except Exception:
            return []

    def _collect_candidates(self, variants, min_confidence: float) -> list[tuple[str, float]]:
        collected: dict[str, float] = {}
        for image_variant in variants:
            for item in self._readtext(image_variant):
                if len(item) < 2:
                    continue
                raw_text = str(item[1]).strip()
                confidence = float(item[2]) if len(item) > 2 else 0.0
                if not raw_text or confidence < min_confidence:
                    continue
                normalized = normalize_plate_text(raw_text)
                prefix = extract_plate_prefix(raw_text)
                suffix = extract_plate_suffix(raw_text)
                if not normalized and not prefix and len(suffix) < 4:
                    continue
                collected[raw_text] = max(collected.get(raw_text, 0.0), confidence)
        return sorted(collected.items(), key=lambda item: item[1], reverse=True)

    def _combine_segment_candidates(self, crop) -> list[tuple[str, float]]:
        if crop is None or crop.size == 0:
            return []
        height, width = crop.shape[:2]
        if min(height, width) < 24:
            return []

        prefix_regions = [crop[:, : max(1, int(width * 0.30))], crop[:, : max(1, int(width * 0.40))]]
        suffix_regions = [crop[:, max(0, int(width * 0.15)) :], crop[:, max(0, int(width * 0.25)) :]]
        prefix_scores: dict[str, float] = {}
        suffix_scores: dict[str, float] = {}

        for region in prefix_regions:
            for raw_text, confidence in self._collect_candidates(self._segment_variants(region, "prefix"), min_confidence=0.03):
                prefix = extract_plate_prefix(raw_text)
                if prefix:
                    prefix_scores[prefix] = max(prefix_scores.get(prefix, 0.0), confidence)

        for region in suffix_regions:
            for raw_text, confidence in self._collect_candidates(self._segment_variants(region, "suffix"), min_confidence=0.03):
                suffix = extract_plate_suffix(raw_text)
                if len(suffix) >= 4:
                    suffix_scores[suffix] = max(suffix_scores.get(suffix, 0.0), confidence)

        combined: dict[str, float] = {}
        top_prefixes = sorted(prefix_scores.items(), key=lambda item: item[1], reverse=True)[:4]
        top_suffixes = sorted(suffix_scores.items(), key=lambda item: item[1], reverse=True)[:6]
        for prefix, prefix_conf in top_prefixes:
            for suffix, suffix_conf in top_suffixes:
                merged = combine_plate_segments(prefix, suffix)
                if not merged:
                    continue
                combined[merged] = max(combined.get(merged, 0.0), (prefix_conf + suffix_conf) / 2.0)
        return sorted(combined.items(), key=lambda item: item[1], reverse=True)

    @staticmethod
    def _summarize_candidates(candidates: list[tuple[str, float]]) -> list[dict]:
        deduped: dict[str, float] = {}
        for text, confidence in candidates:
            normalized = normalize_plate_text(text)
            if not normalized:
                continue
            deduped[normalized] = max(deduped.get(normalized, 0.0), float(confidence))
        ranked = sorted(
            deduped.items(),
            key=lambda item: (plate_regex_score(item[0]), item[1], len(item[0])),
            reverse=True,
        )
        return [{"text": text, "confidence": float(conf)} for text, conf in ranked[:10]]

    def recognize(self, crop, mode: str = "fast") -> dict:
        self._ensure_reader()
        if not self.enabled or self.reader is None:
            return {"text": "", "confidence": 0.0, "candidates": [], "error": self.error_message}

        accurate = str(mode).lower() in {"accurate", "image", "best"}
        base_min_conf = float(self.config.get("ocr", {}).get("min_confidence", 0.15))
        full_min_conf = max(0.03, min(base_min_conf, 0.08 if accurate else base_min_conf))
        full_candidates = self._collect_candidates(self._preprocess_variants(crop, accurate=accurate), min_confidence=full_min_conf)
        candidate_pool = list(full_candidates)
        best_text, best_conf = choose_best_plate(candidate_pool)

        if accurate and plate_regex_score(best_text) < 14:
            candidate_pool.extend(self._combine_segment_candidates(crop))
            best_text, best_conf = choose_best_plate(candidate_pool)

        return {
            "text": best_text,
            "confidence": best_conf,
            "candidates": self._summarize_candidates(candidate_pool),
            "error": "",
        }
