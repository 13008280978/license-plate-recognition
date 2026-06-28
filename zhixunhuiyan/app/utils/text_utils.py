from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable

from app.constants import (
    ALPHA_TO_DIGIT,
    DIGIT_TO_ALPHA,
    OCR_PROVINCE_ALIASES,
    OCR_SYMBOL_ALIASES,
    PLATE_ALLOWED_CHARS,
    PLATE_SPECIAL_CHARS,
    PROVINCE_CHARS,
)

STANDARD_PLATE_RE = re.compile(
    rf"^[{PROVINCE_CHARS}][A-Z][A-Z0-9]{{4}}[A-Z0-9{PLATE_SPECIAL_CHARS}]$"
)
NEW_ENERGY_SMALL_RE = re.compile(rf"^[{PROVINCE_CHARS}][A-Z][DF][A-HJ-NP-Z0-9]{{5}}$")
NEW_ENERGY_LARGE_RE = re.compile(rf"^[{PROVINCE_CHARS}][A-Z][A-HJ-NP-Z0-9]{{5}}[DF]$")
PLATE_SUFFIX_CHARS = set(string.ascii_uppercase + string.digits + PLATE_SPECIAL_CHARS)


def _sanitize_ocr_text(raw_text: str) -> str:
    text = (raw_text or "").strip().upper()
    if not text:
        return ""
    text = "".join(OCR_PROVINCE_ALIASES.get(ch, ch) for ch in text)
    return "".join(OCR_SYMBOL_ALIASES.get(ch, ch) for ch in text)


def normalize_plate_text(raw_text: str) -> str:
    text = _sanitize_ocr_text(raw_text)
    text = "".join(ch for ch in text if ch in PLATE_ALLOWED_CHARS)
    if not text:
        return ""

    chars = list(text)
    if len(chars) >= 2 and chars[1] in DIGIT_TO_ALPHA:
        chars[1] = DIGIT_TO_ALPHA[chars[1]]
    return "".join(chars)


def extract_plate_prefix(raw_text: str) -> str:
    text = normalize_plate_text(raw_text)
    if not text:
        return ""

    province_idx = next((idx for idx, ch in enumerate(text) if ch in PROVINCE_CHARS), -1)
    if province_idx < 0:
        return ""

    text = text[province_idx:]
    if len(text) == 1:
        return text

    for ch in text[1:4]:
        letter = DIGIT_TO_ALPHA.get(ch, ch)
        if letter.isalpha():
            return text[0] + letter
    return text[0]


def extract_plate_suffix(raw_text: str) -> str:
    text = _sanitize_ocr_text(raw_text)
    text = "".join(ch for ch in text if ch in PLATE_SUFFIX_CHARS)
    if not text:
        return ""

    if len(text) >= 7 and text[0].isalpha():
        return text[:7]
    if len(text) > 6:
        return text[-6:]
    return text


def combine_plate_segments(prefix_text: str, suffix_text: str) -> str:
    prefix = extract_plate_prefix(prefix_text)
    suffix = extract_plate_suffix(suffix_text)
    if not prefix:
        return normalize_plate_text(suffix)
    if not suffix:
        return prefix

    if len(prefix) >= 2 and suffix.startswith(prefix[1]):
        return normalize_plate_text(prefix[0] + suffix)
    return normalize_plate_text(prefix + suffix)


def _new_energy_digit_hint(text: str) -> str:
    if len(text) != 8 or text[0] not in PROVINCE_CHARS or not text[1].isalpha() or text[2] not in {"D", "F"}:
        return ""
    chars = list(text)
    changed = False
    for idx in range(4, len(chars)):
        if chars[idx] in ALPHA_TO_DIGIT:
            chars[idx] = ALPHA_TO_DIGIT[chars[idx]]
            changed = True
    return "".join(chars) if changed else ""


def plate_regex_score(text: str) -> int:
    text = normalize_plate_text(text)
    if not text:
        return 0
    score = 0
    if len(text) in (7, 8):
        score += 2
    if STANDARD_PLATE_RE.match(text):
        score += 8
    if NEW_ENERGY_SMALL_RE.match(text) or NEW_ENERGY_LARGE_RE.match(text):
        score += 10
    if len(text) >= 2 and text[0] in PROVINCE_CHARS and text[1].isalpha():
        score += 4
    score += min(2, sum(ch.isdigit() for ch in text[2:]) // 2)
    return score


def choose_best_plate(candidates: Iterable[tuple[str, float]]) -> tuple[str, float]:
    candidate_scores: dict[str, dict[str, float]] = {}
    for raw_text, confidence in candidates:
        normalized = normalize_plate_text(raw_text)
        if not normalized:
            continue

        normalized_variants = [normalized]
        hinted = _new_energy_digit_hint(normalized)
        if hinted and hinted != normalized:
            normalized_variants.append(hinted)

        for variant in normalized_variants:
            entry = candidate_scores.setdefault(variant, {"best_confidence": 0.0, "support": 0.0})
            entry["best_confidence"] = max(entry["best_confidence"], float(confidence))
            entry["support"] += max(float(confidence), 0.01)

    if not candidate_scores:
        return "", 0.0

    best_text = max(
        candidate_scores,
        key=lambda text: (
            plate_regex_score(text),
            candidate_scores[text]["support"],
            candidate_scores[text]["best_confidence"],
            len(text),
        ),
    )
    return best_text, float(candidate_scores[best_text]["best_confidence"])


def summarize_classes(class_names: Iterable[str]) -> dict[str, int]:
    counter = Counter(class_names)
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def build_scene_report(stats: dict, alerts: list[dict], plates: list[dict]) -> str:
    sentence_parts: list[str] = []
    sentence_parts.append(
        f"当前画面检测到 {stats.get('person_count', 0)} 人、{stats.get('animal_count', 0)} 个动物、{stats.get('object_count', 0)} 个物体。"
    )
    if plates:
        plate_texts = [item.get("text", "") for item in plates if item.get("text")]
        if plate_texts:
            sentence_parts.append("识别到车牌：" + "、".join(plate_texts[:5]) + "。")
        else:
            sentence_parts.append(f"检测到 {len(plates)} 个车牌框，但当前 OCR 未输出稳定车牌文本。")
    else:
        sentence_parts.append("当前未检测到车牌。")

    if alerts:
        messages = [alert.get("message", "") for alert in alerts if alert.get("message")]
        sentence_parts.append("触发预警：" + "；".join(messages[:4]) + "。")
    else:
        sentence_parts.append("当前未触发预警规则。")

    class_summary = stats.get("class_summary", {}) or {}
    if class_summary:
        top_items = list(class_summary.items())[:6]
        sentence_parts.append(
            "高频类别统计：" + "，".join(f"{name}×{count}" for name, count in top_items) + "。"
        )
    return "".join(sentence_parts)
