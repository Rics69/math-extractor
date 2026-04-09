import base64
import io
import re
from typing import Any, Dict, List, Sequence, Tuple

import pdfplumber
from PIL import Image

MATH_CHARS = set("=+-*/^_()[]{}<>|~≈≠≤≥∑∫√∞∂∇·×÷±∈∉∀∃→←↦↔⊂⊆⊄∪∩∥⊥αλβγδεζηθικμνξπρστφχψω")
MATH_FUNCTION_PATTERN = re.compile(
    r"\b(?:sin|cos|tan|log|ln|exp|det|lim|max|min|sup|inf|rank|tr|ker)\b",
    re.IGNORECASE,
)
FORMULA_LINE_PATTERN = re.compile(
    r"(?:\\(?:frac|sum|int|prod|sqrt|lim)|\$\s*[^$]+\s*\$|"
    r"[=<>^_]|(?:\b[A-Za-zА-Яа-яЁё]\s*=\s*[^=]))"
)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _word_height(word: Dict[str, Any]) -> float:
    return float(word.get("bottom", 0.0)) - float(word.get("top", 0.0))


def _group_words_into_lines(words: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not words:
        return []

    sorted_words = sorted(words, key=lambda item: (round(float(item["top"]), 1), float(item["x0"])))
    lines: List[List[Dict[str, Any]]] = []

    for word in sorted_words:
        if not lines:
            lines.append([word])
            continue

        current = lines[-1]
        avg_top = sum(float(item["top"]) for item in current) / len(current)
        tolerance = max(4.0, (_word_height(word) or 0.0) * 0.55)
        if abs(float(word["top"]) - avg_top) <= tolerance:
            current.append(word)
        else:
            lines.append([word])

    grouped: List[Dict[str, Any]] = []
    for index, line_words in enumerate(lines):
        text = _clean_text(" ".join(str(word.get("text", "")).strip() for word in line_words if str(word.get("text", "")).strip()))
        if not text:
            continue
        grouped.append(
            {
                "line_index": index,
                "text": text,
                "x0": min(float(word["x0"]) for word in line_words),
                "x1": max(float(word["x1"]) for word in line_words),
                "top": min(float(word["top"]) for word in line_words),
                "bottom": max(float(word["bottom"]) for word in line_words),
            }
        )
    return grouped


def _formula_score(text: str) -> int:
    compact = text.replace(" ", "")
    if len(compact) < 3:
        return 0

    math_char_count = sum(1 for char in compact if char in MATH_CHARS)
    digit_count = sum(1 for char in compact if char.isdigit())

    score = 0
    if FORMULA_LINE_PATTERN.search(text):
        score += 2
    if MATH_FUNCTION_PATTERN.search(text):
        score += 1
    if math_char_count >= 2:
        score += 2
    if digit_count >= 2:
        score += 1
    if math_char_count / max(len(compact), 1) >= 0.12:
        score += 2
    if len(text.split()) <= 6 and math_char_count >= 1:
        score += 1
    if re.search(r"[A-Za-zА-Яа-яЁё]\([^)]*\)", text):
        score += 1

    penalty = 0
    alphabetic_words = len(re.findall(r"[A-Za-zА-Яа-яЁё]{4,}", text))
    if alphabetic_words >= 8 and math_char_count <= 1:
        penalty += 2
    if text.endswith(".") and math_char_count == 0:
        penalty += 1

    return max(score - penalty, 0)


def _merge_formula_lines(lines: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []

    for line in lines:
        if not merged:
            merged.append(dict(line))
            continue

        current = merged[-1]
        vertical_gap = float(line["top"]) - float(current["bottom"])
        x_overlap = min(float(current["x1"]), float(line["x1"])) - max(float(current["x0"]), float(line["x0"]))
        overlap_width = max(0.0, x_overlap)
        min_width = max(min(float(current["x1"]) - float(current["x0"]), float(line["x1"]) - float(line["x0"])), 1.0)

        if vertical_gap <= 16 and overlap_width / min_width >= 0.18:
            current["text"] = _clean_text(f'{current["text"]} {line["text"]}')
            current["x0"] = min(float(current["x0"]), float(line["x0"]))
            current["x1"] = max(float(current["x1"]), float(line["x1"]))
            current["top"] = min(float(current["top"]), float(line["top"]))
            current["bottom"] = max(float(current["bottom"]), float(line["bottom"]))
            current["score"] = max(int(current.get("score", 0)), int(line.get("score", 0)))
        else:
            merged.append(dict(line))

    return merged


def _bbox_with_padding(bbox: Tuple[float, float, float, float], width: float, height: float, padding: float = 8.0) -> Tuple[float, float, float, float]:
    x0, top, x1, bottom = bbox
    return (
        max(0.0, x0 - padding),
        max(0.0, top - padding),
        min(width, x1 + padding),
        min(height, bottom + padding),
    )


def _crop_to_data_uri(
    image: Image.Image,
    page_width: float,
    page_height: float,
    bbox: Tuple[float, float, float, float],
    max_width: int = 520,
) -> Tuple[str, int, int]:
    x0, top, x1, bottom = bbox
    scale_x = image.width / max(page_width, 1.0)
    scale_y = image.height / max(page_height, 1.0)

    left = max(0, int(round(x0 * scale_x)))
    upper = max(0, int(round(top * scale_y)))
    right = min(image.width, int(round(x1 * scale_x)))
    lower = min(image.height, int(round(bottom * scale_y)))

    if right <= left or lower <= upper:
        raise ValueError("Invalid crop bbox for formula preview")

    cropped = image.crop((left, upper, right, lower)).convert("RGB")
    if cropped.width > max_width:
        ratio = max_width / cropped.width
        cropped = cropped.resize((max_width, max(1, int(cropped.height * ratio))), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    cropped.save(buffer, format="PNG", optimize=True)
    data_uri = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{data_uri}", cropped.width, cropped.height


def detect_formula_regions(path: str, min_score: int = 4) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    with pdfplumber.open(path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(
                x_tolerance=2,
                y_tolerance=2,
                keep_blank_chars=False,
                use_text_flow=True,
            ) or []
            if not words:
                continue

            line_candidates = []
            for line in _group_words_into_lines(words):
                score = _formula_score(line["text"])
                if score >= min_score:
                    line_candidates.append({**line, "score": score})

            if not line_candidates:
                continue

            page_image = page.to_image(resolution=170, antialias=True).original
            page_width = float(page.width)
            page_height = float(page.height)

            for region_index, line in enumerate(_merge_formula_lines(line_candidates)):
                bbox = _bbox_with_padding(
                    (float(line["x0"]), float(line["top"]), float(line["x1"]), float(line["bottom"])),
                    page_width,
                    page_height,
                )
                try:
                    image_data_uri, image_width, image_height = _crop_to_data_uri(page_image, page_width, page_height, bbox)
                except ValueError:
                    continue

                x0, top, x1, bottom = bbox
                confidence = min(0.99, 0.45 + float(line.get("score", min_score)) * 0.08)
                results.append(
                    {
                        "id": f"formula-p{page_index}-{region_index}",
                        "page": page_index,
                        "text": line["text"],
                        "visual_confidence": round(confidence, 4),
                        "bbox": {
                            "x0": round(x0, 2),
                            "y0": round(top, 2),
                            "x1": round(x1, 2),
                            "y1": round(bottom, 2),
                            "width": round(x1 - x0, 2),
                            "height": round(bottom - top, 2),
                        },
                        "image_data_uri": image_data_uri,
                        "image_width": image_width,
                        "image_height": image_height,
                    }
                )

    return results
