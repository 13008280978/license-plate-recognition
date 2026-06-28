from __future__ import annotations

import string

HUMAN_CLASSES = {"person"}
ANIMAL_CLASSES = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}

PROVINCE_CHARS = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领"
PLATE_SPECIAL_CHARS = "挂学警港澳领使"
PLATE_ALLOWED_CHARS = set(PROVINCE_CHARS + PLATE_SPECIAL_CHARS + string.ascii_uppercase + string.digits)

DIGIT_TO_ALPHA = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}
ALPHA_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}

OCR_SYMBOL_ALIASES = {
    "|": "1",
    "!": "1",
    "I": "I",
    "L": "L",
    "/": "",
    "\\": "",
    "[": "",
    "]": "",
    "(": "",
    ")": "",
    "{": "",
    "}": "",
    "<": "",
    ">": "",
    "·": "",
    ".": "",
    "。": "",
    "，": "",
    ",": "",
    "、": "",
    "-": "",
    "_": "",
    ":": "",
    ";": "",
    "'": "",
    "\"": "",
    "`": "",
    "~": "",
    "*": "",
    " ": "",
}

OCR_PROVINCE_ALIASES = {
    "咫": "辽",
    "逦": "辽",
    "迟": "辽",
    "邈": "辽",
    "淅": "浙",
    "赶": "吉",
}

CATEGORY_EN_TO_CN = {
    "person": "人",
    "animal": "动物",
    "object": "物体",
    "plate": "车牌",
}

CATEGORY_ORDER = ["person", "animal", "object", "plate"]


def get_super_category(class_name: str) -> str:
    normalized = (class_name or "").strip().lower()
    if normalized in HUMAN_CLASSES:
        return "person"
    if normalized in ANIMAL_CLASSES:
        return "animal"
    return "object"
