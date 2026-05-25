from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import cv2
import numpy as np

from answer_sheet_detector.config import DetectorConfig
from answer_sheet_detector.ocr_engines import extract_page_words, recognize_crop_text
from answer_sheet_detector.schemas import BoundingBox


@dataclass(slots=True)
class MarkerCandidate:
    question_number: int
    label_bbox: BoundingBox
    confidence: float
    ocr_text: str
    suspicious: bool = False
    suspicion_reasons: list[str] | None = None


@dataclass(slots=True)
class OcrToken:
    text: str
    bbox: BoundingBox
    confidence: float


@dataclass(slots=True)
class SearchWindow:
    left_ratio: float
    top_ratio: float
    bottom_ratio: float


@dataclass(slots=True)
class PhraseCandidate:
    text: str
    bbox: BoundingBox
    confidence: float
    is_line_prefix: bool = False
    source: str = "ocr-token"


@dataclass(slots=True)
class DetectionContext:
    page_type: str
    search_window: SearchWindow
    exclusions: list[BoundingBox]
    filtered_tokens: list[OcrToken]
    lines: list[list[OcrToken]]


def _parse_question_number(text: str, config: DetectorConfig) -> int | None:
    clean = " ".join(text.replace("\n", " ").split())
    leading_marker = re.match(r"^\s*(\d{1,2})(?:[)\].:]|$)", clean)
    if leading_marker:
        number = int(leading_marker.group(1))
        if config.min_question_number <= number <= config.max_question_number:
            return number
    for pattern in config.regex_patterns:
        match = pattern.search(clean)
        if not match:
            continue
        number = int(match.group(1))
        if config.min_question_number <= number <= config.max_question_number:
            return number
    return None


def _parse_left_anchored_numeric_prefix(text: str, config: DetectorConfig) -> int | None:
    clean = " ".join(text.replace("\n", " ").split()).strip()
    if not clean:
        return None

    compact = clean.replace(" ", "")
    match = re.match(r"^(\d{1,2})(?:[)\].:]|[A-Za-z][A-Za-z]*)?$", compact)
    if not match:
        return None

    number = int(match.group(1))
    if config.min_question_number <= number <= config.max_question_number:
        return number
    return None


def _parse_leading_merged_marker(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
) -> int | None:
    compact = " ".join(text.replace("\n", " ").split()).strip()
    if not compact:
        return None

    width = image_shape[1]
    height = image_shape[0]
    margin_distance = min(bbox.x1, max(0, width - bbox.x2))
    if margin_distance > int(width * config.strict_marker_left_ratio):
        return None
    if bbox.y1 > int(height * 0.18):
        return None

    match = re.match(r"^(\d{1,2})\b", compact)
    if not match:
        return None

    number = int(match.group(1))
    if not (config.min_question_number <= number <= config.max_question_number):
        return None

    trailing = compact[match.end():].strip()
    if not trailing:
        return number

    # Allow OCR that merged the marker with the first formula/text on the same line.
    if trailing and len(trailing) >= 2:
        return number

    return None


def _confidence_from_text(text: str, number: int | None) -> float:
    if number is None:
        return 0.0
    compact = text.strip()
    bonus = 0.25 if any(ch.isdigit() for ch in compact) else 0.0
    bonus += 0.25 if any(token.lower().startswith(("q", "ans", "a")) for token in re.split(r"\s+", compact)) else 0.0
    bonus += 0.1 if any(ch in compact for ch in ").(") else 0.0
    return min(0.99, 0.4 + bonus)


def _marker_priority(text: str) -> int:
    compact = text.replace(" ", "").strip().lower()
    if re.match(r"^\d{2}[)\].:]?", compact):
        return 4
    if compact.startswith(("q", "ans")) and any(ch.isdigit() for ch in compact):
        return 4
    if re.match(r"^\d[)\].:]?", compact):
        return 3
    if any(ch.isdigit() for ch in compact) and any(ch in compact for ch in ").("):
        return 2
    if any(ch.isdigit() for ch in compact):
        return 1
    return 0


def _marker_text_score(text: str, config: DetectorConfig) -> float:
    compact = text.strip()
    if not compact:
        return 0.0

    question_number = _parse_question_number(compact, config)
    if question_number is not None:
        return 1.0 + _confidence_from_text(compact, question_number)

    score = 0.0
    if any(ch.isdigit() for ch in compact):
        score += 0.35
    if any(ch in compact for ch in ").("):
        score += 0.25
    if compact.lower().startswith(("q", "ans", "a")):
        score += 0.25
    if len(compact) <= 6:
        score += 0.1
    return score


def _extract_ocr_tokens(image_bgr: np.ndarray, config: DetectorConfig) -> list[OcrToken]:
    page_words, _ = extract_page_words(image_bgr=image_bgr, config=config)
    tokens: list[OcrToken] = []
    for word in page_words:
        text = word.text.strip()
        if not text:
            continue
        if word.confidence < (config.min_ocr_confidence / 100.0) and not any(ch.isdigit() for ch in text):
            continue
        tokens.append(
            OcrToken(
                text=text,
                bbox=word.bbox,
                confidence=word.confidence,
            )
        )
    return tokens


def _classify_page_type(tokens: list[OcrToken], config: DetectorConfig) -> str:
    if not tokens:
        return "regular"

    lines = _group_tokens_into_lines(tokens=tokens, config=config)
    keyword_hits = 0
    for line in lines:
        line_text = " ".join(token.text for token in line).lower()
        if any(keyword in line_text for keyword in config.cover_page_keywords):
            keyword_hits += 1

    return "cover" if keyword_hits >= 2 else "regular"


def _search_window_for_page_type(page_type: str, config: DetectorConfig) -> SearchWindow:
    if page_type == "cover":
        return SearchWindow(
            left_ratio=config.cover_page_search_left_ratio,
            top_ratio=config.cover_page_search_top_ratio,
            bottom_ratio=config.cover_page_search_bottom_ratio,
        )
    return SearchWindow(
        left_ratio=config.regular_page_search_left_ratio,
        top_ratio=config.regular_page_search_top_ratio,
        bottom_ratio=config.regular_page_search_bottom_ratio,
    )


def _filter_marker_search_region(
    tokens: list[OcrToken],
    image_shape: tuple[int, int],
    search_window: SearchWindow,
) -> list[OcrToken]:
    height, width = image_shape[:2]
    left_limit = int(width * search_window.left_ratio)
    right_limit = width - left_limit
    top_limit = int(height * search_window.top_ratio)
    bottom_limit = int(height * search_window.bottom_ratio)

    filtered: list[OcrToken] = []
    for token in tokens:
        if token.bbox.x1 > left_limit and token.bbox.x2 < right_limit:
            continue
        if token.bbox.y1 < top_limit or token.bbox.y1 > bottom_limit:
            continue
        filtered.append(token)
    return filtered


def _filter_bbox_by_search_window(
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    search_window: SearchWindow,
) -> bool:
    height, width = image_shape[:2]
    left_limit = int(width * search_window.left_ratio)
    right_limit = width - left_limit
    top_limit = int(height * search_window.top_ratio)
    bottom_limit = int(height * search_window.bottom_ratio)
    in_margin_band = bbox.x1 <= left_limit or bbox.x2 >= right_limit
    return in_margin_band and top_limit <= bbox.y1 <= bottom_limit


def _group_tokens_into_lines(tokens: list[OcrToken], config: DetectorConfig) -> list[list[OcrToken]]:
    if not tokens:
        return []

    ordered = sorted(tokens, key=lambda token: (token.bbox.y1, token.bbox.x1))
    lines: list[list[OcrToken]] = []
    for token in ordered:
        placed = False
        for line in lines:
            avg_top = int(sum(item.bbox.y1 for item in line) / len(line))
            if abs(token.bbox.y1 - avg_top) <= config.group_vertical_tolerance:
                line.append(token)
                placed = True
                break
        if not placed:
            lines.append([token])

    for line in lines:
        line.sort(key=lambda token: token.bbox.x1)
    return lines


def _line_bbox(line: list[OcrToken]) -> BoundingBox:
    return BoundingBox(
        x1=min(token.bbox.x1 for token in line),
        y1=min(token.bbox.y1 for token in line),
        x2=max(token.bbox.x2 for token in line),
        y2=max(token.bbox.y2 for token in line),
    )


def _find_exclusion_regions(
    tokens: list[OcrToken],
    image_shape: tuple[int, int],
    config: DetectorConfig,
) -> list[BoundingBox]:
    height, width = image_shape[:2]
    exclusions: list[BoundingBox] = []
    lines = _group_tokens_into_lines(tokens=tokens, config=config)

    for line in lines:
        line_text = " ".join(token.text for token in line).lower()
        if not any(keyword in line_text for keyword in config.printed_region_keywords):
            continue

        bbox = _line_bbox(line)
        vertical_pad = config.exclusion_line_vertical_pad
        bottom_pad = vertical_pad

        if "question no" in line_text or "marks obtained" in line_text or "total" in line_text:
            bottom_pad = config.marks_table_bottom_pad

        exclusions.append(
            BoundingBox(
                x1=max(0, bbox.x1 - config.exclusion_line_horizontal_pad),
                y1=max(0, bbox.y1 - vertical_pad),
                x2=min(width, bbox.x2 + config.exclusion_line_horizontal_pad),
                y2=min(height, bbox.y2 + bottom_pad),
            )
        )

    return exclusions


def _bbox_overlaps(a: BoundingBox, b: BoundingBox) -> bool:
    return not (a.x2 < b.x1 or a.x1 > b.x2 or a.y2 < b.y1 or a.y1 > b.y2)


def _remove_excluded_tokens(tokens: list[OcrToken], exclusions: list[BoundingBox]) -> list[OcrToken]:
    if not exclusions:
        return tokens
    filtered: list[OcrToken] = []
    for token in tokens:
        if any(_bbox_overlaps(token.bbox, region) for region in exclusions):
            continue
        filtered.append(token)
    return filtered


def _build_phrase_candidates(line: list[OcrToken], config: DetectorConfig) -> list[tuple[str, BoundingBox, float]]:
    phrases: list[tuple[str, BoundingBox, float]] = []
    for start in range(len(line)):
        text_parts: list[str] = []
        x1 = line[start].bbox.x1
        y1 = line[start].bbox.y1
        x2 = line[start].bbox.x2
        y2 = line[start].bbox.y2
        confidences: list[float] = []
        prev = line[start]

        for end in range(start, min(len(line), start + 3)):
            token = line[end]
            if end > start:
                gap = token.bbox.x1 - prev.bbox.x2
                if gap > config.max_horizontal_join_gap:
                    break

            text_parts.append(token.text)
            x1 = min(x1, token.bbox.x1)
            y1 = min(y1, token.bbox.y1)
            x2 = max(x2, token.bbox.x2)
            y2 = max(y2, token.bbox.y2)
            confidences.append(token.confidence)

            phrase_text = " ".join(text_parts)
            phrase_bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
            phrase_conf = sum(confidences) / max(1, len(confidences))
            phrases.append((phrase_text, phrase_bbox, phrase_conf))
            prev = token

    return phrases


def _build_line_prefix_candidates(line: list[OcrToken], config: DetectorConfig) -> list[tuple[str, BoundingBox, float]]:
    if not line:
        return []

    prefixes: list[tuple[str, BoundingBox, float]] = []
    text_parts: list[str] = []
    x1 = line[0].bbox.x1
    y1 = line[0].bbox.y1
    x2 = line[0].bbox.x2
    y2 = line[0].bbox.y2
    confidences: list[float] = []
    prev = line[0]

    for idx, token in enumerate(line[: config.line_prefix_token_limit]):
        if idx > 0:
            gap = token.bbox.x1 - prev.bbox.x2
            if gap > config.max_horizontal_join_gap:
                break

        text_parts.append(token.text)
        x1 = min(x1, token.bbox.x1)
        y1 = min(y1, token.bbox.y1)
        x2 = max(x2, token.bbox.x2)
        y2 = max(y2, token.bbox.y2)
        confidences.append(token.confidence)
        prefixes.append(
            (
                " ".join(text_parts),
                BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                sum(confidences) / max(1, len(confidences)),
            )
        )
        prev = token

    return prefixes


def _extract_line_prefix_ocr_candidates(
    binary: np.ndarray,
    image_bgr: np.ndarray,
    exclusions: list[BoundingBox],
    image_shape: tuple[int, int],
    search_window: SearchWindow,
    config: DetectorConfig,
) -> list[PhraseCandidate]:
    height, width = binary.shape[:2]
    top = int(height * search_window.top_ratio)
    bottom = int(height * search_window.bottom_ratio)
    left_band_right = int(width * search_window.left_ratio)
    right_band_left = width - left_band_right

    search_binary = np.zeros_like(binary)
    search_binary[top:bottom, 0:left_band_right] = binary[top:bottom, 0:left_band_right]
    search_binary[top:bottom, right_band_left:width] = binary[top:bottom, right_band_left:width]

    for region in exclusions:
        x1 = max(0, region.x1)
        y1 = max(top, region.y1)
        x2 = min(width, region.x2)
        y2 = min(bottom, region.y2)
        if x2 > x1 and y2 > y1:
            search_binary[y1:y2, x1:x2] = 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (config.line_region_kernel_width, config.line_region_kernel_height),
    )
    merged = cv2.morphologyEx(search_binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    region_candidates: list[tuple[BoundingBox, np.ndarray]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < config.line_region_min_width or h < config.line_region_min_height:
            continue
        if h > config.line_region_max_height:
            continue
        if h / max(1, height) > config.line_region_max_height_ratio:
            continue
        if (w / max(1, h)) < config.line_region_min_aspect_ratio:
            continue

        line_bbox = BoundingBox(x1=x, y1=y, x2=x + w, y2=y + h)
        if not _filter_bbox_by_search_window(line_bbox, image_shape=image_shape, search_window=search_window):
            continue
        if any(_bbox_overlaps(line_bbox, region) for region in exclusions):
            continue

        prefix_width = min(config.line_prefix_crop_max_width, max(40, int(w * config.line_prefix_crop_ratio)))
        crop_y1 = max(0, y - 6)
        crop_y2 = min(height, y + h + 6)
        is_right_margin = (x + w / 2) >= (width / 2)
        if is_right_margin:
            crop_x1 = max(0, x + w - prefix_width)
            crop_x2 = min(width, x + w)
        else:
            crop_x1 = max(0, x)
            crop_x2 = min(width, x + prefix_width)
        roi = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
        if roi.size == 0:
            continue

        region_candidates.append((BoundingBox(x1=crop_x1, y1=crop_y1, x2=crop_x2, y2=crop_y2), roi))

    region_candidates.sort(key=lambda item: (item[0].y1, item[0].x1))
    if config.line_prefix_max_regions > 0:
        region_candidates = region_candidates[: config.line_prefix_max_regions]

    candidates: list[PhraseCandidate] = []
    for bbox, roi in region_candidates:
        text, confidence = _best_marker_ocr_from_roi(roi=roi, config=config)
        if not text:
            continue

        candidates.append(
            PhraseCandidate(
                text=text,
                bbox=bbox,
                confidence=confidence,
                is_line_prefix=True,
                source="line-prefix-ocr",
            )
        )

    candidates.sort(key=lambda item: (item.bbox.y1, item.bbox.x1))
    return candidates


def _best_marker_ocr_from_roi(roi: np.ndarray, config: DetectorConfig) -> tuple[str, float]:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    variants = [("enlarged", enlarged)]
    if config.line_prefix_multi_variant_ocr:
        _, otsu = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(
            enlarged,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
        variants.extend(
            [
                ("gray", gray),
                ("otsu", otsu),
                ("adaptive", adaptive),
            ]
        )
    best_text = ""
    best_score = 0.0
    best_conf = 0.0
    for _, variant in variants:
        variant_bgr = cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR)
        text, backend_conf, _ = recognize_crop_text(image_bgr=variant_bgr, config=config)
        if not text:
            continue
        score = _marker_text_score(text, config)
        if score <= 0:
            continue
        conf = min(0.97, max(backend_conf, 0.45 + (score * 0.18)))
        if score > best_score:
            best_text = text
            best_score = score
            best_conf = conf

    return best_text, best_conf


def _build_detection_context(
    binary: np.ndarray,
    image_bgr: np.ndarray,
    config: DetectorConfig,
) -> DetectionContext:
    all_tokens = _extract_ocr_tokens(image_bgr=image_bgr, config=config)
    page_type = _classify_page_type(tokens=all_tokens, config=config)
    search_window = _search_window_for_page_type(page_type=page_type, config=config)
    exclusions = _find_exclusion_regions(tokens=all_tokens, image_shape=image_bgr.shape, config=config)
    filtered_tokens = _remove_excluded_tokens(tokens=all_tokens, exclusions=exclusions)
    filtered_tokens = _filter_marker_search_region(
        tokens=filtered_tokens,
        image_shape=image_bgr.shape,
        search_window=search_window,
    )
    lines = _group_tokens_into_lines(tokens=filtered_tokens, config=config)
    return DetectionContext(
        page_type=page_type,
        search_window=search_window,
        exclusions=exclusions,
        filtered_tokens=filtered_tokens,
        lines=lines,
    )


def _score_candidate(
    question_number: int | None,
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    ocr_confidence: float,
    is_line_prefix: bool,
    config: DetectorConfig,
    page_type: str,
    source: str,
) -> float:
    if question_number is None:
        return 0.0

    height, width = image_shape[:2]
    margin_distance = min(bbox.x1, max(0, width - bbox.x2))
    left_bias = 1.0 - min(1.0, margin_distance / max(1, width))
    vertical_penalty = 0.15 if bbox.y1 < int(height * 0.22) else 0.0
    if page_type == "cover" and bbox.y1 < int(height * 0.60):
        vertical_penalty += 0.20
    text_score = _confidence_from_text(text, question_number)
    score = 0.45 * text_score + 0.35 * left_bias + 0.2 * ocr_confidence - vertical_penalty
    near_margin = margin_distance <= int(width * config.line_prefix_left_bonus_threshold)
    if is_line_prefix and near_margin:
        score += 0.12
    if source == "line-prefix-ocr":
        score += 0.08
    return max(0.0, min(0.99, score))


def _recover_common_ocr_confusions(text: str) -> str:
    return (
        text.replace(" ", "")
        .replace("B", "8")
        .replace("S", "5")
        .replace("l", "1")
        .replace("I", "1")
        .replace("O", "0")
    )


def _looks_like_marker_text(text: str) -> bool:
    compact = text.replace(" ", "").strip()
    has_digit = any(ch.isdigit() for ch in compact)
    has_marker_prefix = compact.lower().startswith(("q", "ans", "a"))
    has_marker_punct = any(ch in compact for ch in ").(")
    has_ocr_digit_confusion = any(ch in compact for ch in "BSO")
    return has_digit or (has_marker_prefix and has_marker_punct) or (has_marker_prefix and has_ocr_digit_confusion and len(compact) <= 4)


def _looks_like_math_expression(text: str) -> bool:
    compact = text.replace(" ", "").strip()
    if not compact:
        return False

    lower = compact.lower()
    if lower.startswith(("q", "ans")):
        return False
    if re.match(r"^\d{1,2}(?:[)\].:]|[A-Za-z][A-Za-z=]*)?$", compact):
        return False

    if "=" in compact:
        return True
    if any(ch in compact for ch in "[]{}"):
        return True

    operator_count = sum(compact.count(ch) for ch in "+-*/")
    if operator_count >= 2 and any(ch.isalpha() for ch in compact):
        return True

    if lower.startswith("ab") or lower.startswith("bc") or lower.startswith("ac"):
        return True

    return False


def _has_strong_marker_structure(text: str) -> bool:
    compact = text.replace(" ", "").strip().lower()
    if compact.startswith(("q", "ans")):
        return True
    if any(ch in compact for ch in ").(") and any(ch.isdigit() for ch in compact):
        return True
    if re.match(r"^\d{2,}(?:[A-Za-z=].*)?$", compact):
        return True
    return False


def _numeric_group_count(text: str) -> int:
    return len(re.findall(r"\d{1,2}", text))


def _operator_count(text: str) -> int:
    return sum(text.count(ch) for ch in "=+-*/[]{}")


def _is_bare_numeric_candidate(text: str) -> bool:
    compact = text.replace(" ", "").strip()
    return bool(re.fullmatch(r"\d{1,2}", compact))


def _allow_bare_numeric_marker(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
) -> bool:
    compact = text.replace(" ", "").strip()
    if not compact.isdigit():
        return False

    width = image_shape[1]
    height = image_shape[0]
    margin_distance = min(bbox.x1, max(0, width - bbox.x2))
    is_left_anchored = margin_distance <= int(width * config.strict_marker_left_ratio)
    if not is_left_anchored:
        return False

    # One-digit markers are much easier to confuse with math content, so keep
    # them in a tighter top-left zone than two-digit markers.
    if len(compact) == 1:
        very_top_edge = bbox.y1 <= int(height * 0.12)
        very_close_to_margin = margin_distance <= int(width * min(0.10, config.strict_marker_left_ratio * 0.5))
        return very_top_edge and very_close_to_margin

    if len(compact) == 2:
        very_close_to_margin = margin_distance <= int(width * min(0.09, config.strict_marker_left_ratio * 0.4))
        if very_close_to_margin and bbox.y1 <= int(height * 0.38):
            return True
        return bbox.y1 <= int(height * 0.18)

    return False


def _passes_marker_position_gate(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
    source: str,
) -> bool:
    compact = text.replace(" ", "").strip()
    if not compact:
        return False

    width = image_shape[1]
    strict_left_limit = int(width * config.strict_marker_left_ratio)
    margin_distance = min(bbox.x1, max(0, width - bbox.x2))
    is_left_anchored = margin_distance <= strict_left_limit
    has_strong_structure = _has_strong_marker_structure(text)
    starts_with_explicit_prefix = compact.lower().startswith(("q", "ans"))
    is_bare_numeric = _is_bare_numeric_candidate(text)

    # Line-prefix OCR is already geometry-driven; keep it if it still looks marker-like.
    if source == "line-prefix-ocr":
        if is_bare_numeric:
            return _allow_bare_numeric_marker(text, bbox, image_shape, config)
        return is_left_anchored or has_strong_structure

    if len(compact) > config.strict_marker_max_text_length and not starts_with_explicit_prefix:
        return False

    # Plain digits in the margin are often matrix/vector entries, not question markers.
    # Only allow them in a narrow top-left marker zone.
    if is_bare_numeric:
        return _allow_bare_numeric_marker(text, bbox, image_shape, config)

    if not is_left_anchored and not starts_with_explicit_prefix:
        return False

    return True


def _is_top_edge_marker_region(
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
) -> bool:
    width = image_shape[1]
    height = image_shape[0]
    margin_distance = min(bbox.x1, max(0, width - bbox.x2))
    return margin_distance <= int(width * config.strict_marker_left_ratio) and bbox.y1 <= int(height * 0.18)


def _is_edge_numeric_marker_candidate(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
) -> bool:
    width = image_shape[1]
    margin_distance = min(bbox.x1, max(0, width - bbox.x2))
    if margin_distance > int(width * config.strict_marker_left_ratio):
        return False
    compact = " ".join(text.replace("\n", " ").split()).strip()
    return re.match(r"^\d{1,2}[)\].:]?", compact) is not None


def _is_plausible_marker_candidate(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
    source: str,
) -> bool:
    compact = " ".join(text.replace("\n", " ").split()).strip()
    if not compact:
        return False

    lower = compact.lower()
    compact_no_space = compact.replace(" ", "")
    starts_with_prefix = lower.startswith(("q", "ans", "a"))
    strong_structure = _has_strong_marker_structure(compact)
    numeric_groups = _numeric_group_count(compact)
    operator_count = _operator_count(compact)
    width_ratio = bbox.width / max(1, image_shape[1])

    if source != "line-prefix-ocr" and width_ratio > config.max_marker_bbox_width_ratio and not starts_with_prefix:
        return False

    if re.fullmatch(r"\d[A-Za-z]{1,8}", compact_no_space) and not any(ch in compact for ch in ").("):
        return False

    if strong_structure:
        return True

    if numeric_groups >= 3 and operator_count >= 2 and not starts_with_prefix:
        return False

    if source != "line-prefix-ocr" and len(compact) > config.strict_marker_max_text_length and numeric_groups >= 2:
        return False

    if compact[:1].isdigit() and operator_count >= 3 and numeric_groups >= 2:
        return False

    return True


def _marker_suspicion_reasons(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    confidence: float,
    source: str,
    config: DetectorConfig,
) -> list[str]:
    compact = " ".join(text.replace("\n", " ").split()).strip()
    reasons: list[str] = []
    if not compact:
        return ["empty-ocr"]

    width_ratio = bbox.width / max(1, image_shape[1])
    if width_ratio > config.max_marker_bbox_width_ratio * 0.8:
        reasons.append("wide-marker-text")
    if _is_bare_numeric_candidate(compact):
        reasons.append("bare-numeric")
    if _numeric_group_count(compact) >= 3:
        reasons.append("many-numeric-groups")
    if _operator_count(compact) >= 3 and not _has_strong_marker_structure(compact):
        reasons.append("math-like-text")
    if source == "line-prefix-ocr":
        reasons.append("crop-ocr-recovery")
    if confidence < 0.72:
        reasons.append("low-confidence")
    return reasons


def _maybe_parse_question_number(
    text: str,
    bbox: BoundingBox,
    image_shape: tuple[int, int],
    config: DetectorConfig,
    source: str,
) -> int | None:
    question_number = _parse_question_number(text, config)
    if question_number is not None:
        return question_number

    question_number = _parse_question_number(text.replace(" ", ""), config)
    if question_number is not None:
        return question_number

    recovered_text = _recover_common_ocr_confusions(text)
    question_number = _parse_question_number(recovered_text, config)
    if question_number is not None:
        return question_number

    strict_left_limit = int(image_shape[1] * config.strict_marker_left_ratio)
    margin_distance = min(bbox.x1, max(0, image_shape[1] - bbox.x2))
    if margin_distance <= strict_left_limit and source in {"ocr-token", "ocr-token-prefix", "line-prefix-ocr"}:
        question_number = _parse_left_anchored_numeric_prefix(text, config)
        if question_number is not None:
            return question_number
        return _parse_leading_merged_marker(text, bbox, image_shape, config)

    return None


def _is_same_line_candidate(a: MarkerCandidate, b: MarkerCandidate, tolerance: int) -> bool:
    center_a = (a.label_bbox.y1 + a.label_bbox.y2) // 2
    center_b = (b.label_bbox.y1 + b.label_bbox.y2) // 2
    return abs(center_a - center_b) <= tolerance


def _suppress_competing_candidates(
    candidates: list[MarkerCandidate],
    config: DetectorConfig,
) -> list[MarkerCandidate]:
    if not candidates:
        return []

    ordered = sorted(candidates, key=lambda item: (-item.confidence, item.label_bbox.y1, item.label_bbox.x1))
    kept: list[MarkerCandidate] = []
    for candidate in ordered:
        conflicts = [
            existing
            for existing in kept
            if _is_same_line_candidate(existing, candidate, config.candidate_line_merge_tolerance)
        ]
        if not conflicts:
            kept.append(candidate)
            continue

        strongest_conflict = max(conflicts, key=lambda item: (_marker_priority(item.ocr_text), item.confidence))
        candidate_rank = (_marker_priority(candidate.ocr_text), candidate.confidence)
        conflict_rank = (_marker_priority(strongest_conflict.ocr_text), strongest_conflict.confidence)
        if candidate.question_number == strongest_conflict.question_number and candidate.confidence > strongest_conflict.confidence:
            kept.remove(strongest_conflict)
            kept.append(candidate)
            continue
        if candidate_rank > conflict_rank and candidate.confidence >= strongest_conflict.confidence + 0.03:
            kept.remove(strongest_conflict)
            kept.append(candidate)

    return sorted(kept, key=lambda item: (item.label_bbox.y1, item.label_bbox.x1))


def _is_explicit_marker_candidate(candidate: MarkerCandidate) -> bool:
    if candidate.suspicion_reasons and "bare-numeric" in candidate.suspicion_reasons:
        return False
    if _has_strong_marker_structure(candidate.ocr_text):
        return True
    compact = candidate.ocr_text.replace(" ", "").strip().lower()
    return compact.startswith(("q", "ans")) or any(ch in compact for ch in ").")


def export_debug_line_prefix_crops(
    binary: np.ndarray,
    image_bgr: np.ndarray,
    config: DetectorConfig,
    output_dir: Path,
    page_stub: str,
    rotation_degrees: int = 0,
    red_mask: np.ndarray | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    context = _build_detection_context(binary=binary, image_bgr=image_bgr, config=config)

    metadata: dict[str, object] = {
        "page_type": context.page_type,
        "rotation_degrees": rotation_degrees,
        "red_mask_thresholds": {
            "enabled": config.suppress_red_annotations,
            "hue_range_1": [config.red_hue_low_1, config.red_hue_high_1],
            "hue_range_2": [config.red_hue_low_2, config.red_hue_high_2],
            "min_saturation": config.red_min_saturation,
            "min_value": config.red_min_value,
            "dilate_size": config.red_mask_dilate_size,
        },
        "search_window": {
            "left_ratio": context.search_window.left_ratio,
            "top_ratio": context.search_window.top_ratio,
            "bottom_ratio": context.search_window.bottom_ratio,
        },
        "line_prefix_ocr_config": {
            "enabled": config.enable_line_prefix_ocr,
            "only_if_no_markers": config.line_prefix_ocr_only_if_no_markers,
            "max_regions": config.line_prefix_max_regions,
            "multi_variant_ocr": config.line_prefix_multi_variant_ocr,
        },
        "exclusions": [region.to_dict() for region in context.exclusions],
        "line_prefix_candidates": [],
    }

    line_prefix_ocr_candidates = _extract_line_prefix_ocr_candidates(
        binary=binary,
        image_bgr=image_bgr,
        exclusions=context.exclusions,
        image_shape=image_bgr.shape,
        search_window=context.search_window,
        config=config,
    )

    if red_mask is not None:
        red_mask_name = f"{page_stub}_red_mask.png"
        cv2.imwrite(str(output_dir / red_mask_name), red_mask)
        metadata["red_mask_image"] = red_mask_name

    for index, candidate in enumerate(line_prefix_ocr_candidates, start=1):
        crop = image_bgr[candidate.bbox.y1:candidate.bbox.y2, candidate.bbox.x1:candidate.bbox.x2]
        if crop.size == 0:
            continue

        image_name = f"{page_stub}_prefix_{index:03d}.{config.debug_crop_format}"
        image_path = output_dir / image_name
        params: list[int] = []
        if config.debug_crop_format.lower() in {"jpg", "jpeg"}:
            params = [cv2.IMWRITE_JPEG_QUALITY, config.debug_crop_jpeg_quality]
        cv2.imwrite(str(image_path), crop, params)
        metadata["line_prefix_candidates"].append(
            {
                "image": image_name,
                "text": candidate.text,
                "bbox": candidate.bbox.to_dict(),
                "confidence": candidate.confidence,
                "source": candidate.source,
                "looks_like_marker": _looks_like_marker_text(candidate.text),
            }
        )

    metadata_path = output_dir / f"{page_stub}_debug.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def detect_question_markers(
    binary: np.ndarray,
    image_bgr: np.ndarray,
    config: DetectorConfig,
    page_index: int | None = None,
) -> list[MarkerCandidate]:
    del page_index

    context = _build_detection_context(binary=binary, image_bgr=image_bgr, config=config)
    page_type = context.page_type
    lines = context.lines

    candidates: list[MarkerCandidate] = []
    for line in lines:
        phrase_candidates = _build_phrase_candidates(line, config)
        prefix_candidates = _build_line_prefix_candidates(line, config)
        scored_candidates = [
            PhraseCandidate(text=text, bbox=bbox, confidence=conf, is_line_prefix=False, source="ocr-token")
            for text, bbox, conf in phrase_candidates
        ]
        scored_candidates.extend(
            PhraseCandidate(text=text, bbox=bbox, confidence=conf, is_line_prefix=True, source="ocr-token-prefix")
            for text, bbox, conf in prefix_candidates
        )

        for phrase_candidate in scored_candidates:
            phrase_text = phrase_candidate.text
            phrase_bbox = phrase_candidate.bbox
            phrase_ocr_conf = phrase_candidate.confidence
            is_line_prefix = phrase_candidate.is_line_prefix
            parsed_question_number = _maybe_parse_question_number(
                text=phrase_text,
                bbox=phrase_bbox,
                image_shape=image_bgr.shape,
                config=config,
                source=phrase_candidate.source,
            )
            parsed_margin_marker = (
                parsed_question_number is not None
                and (
                    _is_top_edge_marker_region(phrase_bbox, image_bgr.shape, config)
                    or _is_edge_numeric_marker_candidate(phrase_text, phrase_bbox, image_bgr.shape, config)
                )
            )
            if not _looks_like_marker_text(phrase_text):
                continue
            if _looks_like_math_expression(phrase_text) and not parsed_margin_marker:
                continue
            if not parsed_margin_marker and not _is_plausible_marker_candidate(
                text=phrase_text,
                bbox=phrase_bbox,
                image_shape=image_bgr.shape,
                config=config,
                source=phrase_candidate.source,
            ):
                continue
            if not _passes_marker_position_gate(
                text=phrase_text,
                bbox=phrase_bbox,
                image_shape=image_bgr.shape,
                config=config,
                source=phrase_candidate.source,
            ) and not parsed_margin_marker:
                continue

            question_number = parsed_question_number

            score = _score_candidate(
                question_number=question_number,
                text=phrase_text,
                bbox=phrase_bbox,
                image_shape=image_bgr.shape,
                ocr_confidence=phrase_ocr_conf,
                is_line_prefix=is_line_prefix,
                config=config,
                page_type=page_type,
                source=phrase_candidate.source,
            )
            if question_number is None or score <= 0.35:
                continue
            if score < 0.62 and not _has_strong_marker_structure(phrase_text):
                continue

            suspicion_reasons = _marker_suspicion_reasons(
                text=phrase_text,
                bbox=phrase_bbox,
                image_shape=image_bgr.shape,
                confidence=score,
                source=phrase_candidate.source,
                config=config,
            )
            padded_bbox = phrase_bbox.padded(
                pad=config.bbox_padding,
                max_width=image_bgr.shape[1],
                max_height=image_bgr.shape[0],
            )
            candidates.append(
                MarkerCandidate(
                    question_number=question_number,
                    label_bbox=padded_bbox,
                    confidence=score,
                    ocr_text=phrase_text,
                    suspicious=bool(suspicion_reasons),
                    suspicion_reasons=suspicion_reasons,
                )
            )

    line_prefix_ocr_candidates: list[PhraseCandidate] = []
    should_run_line_prefix_ocr = config.enable_line_prefix_ocr and (
        not config.line_prefix_ocr_only_if_no_markers or not candidates
    )
    if should_run_line_prefix_ocr:
        line_prefix_ocr_candidates = _extract_line_prefix_ocr_candidates(
            binary=binary,
            image_bgr=image_bgr,
            exclusions=context.exclusions,
            image_shape=image_bgr.shape,
            search_window=context.search_window,
            config=config,
        )

    for phrase_candidate in line_prefix_ocr_candidates:
        phrase_text = phrase_candidate.text
        parsed_question_number = _maybe_parse_question_number(
            text=phrase_text,
            bbox=phrase_candidate.bbox,
            image_shape=image_bgr.shape,
            config=config,
            source=phrase_candidate.source,
        )
        parsed_margin_marker = (
            parsed_question_number is not None
            and (
                _is_top_edge_marker_region(phrase_candidate.bbox, image_bgr.shape, config)
                or _is_edge_numeric_marker_candidate(phrase_text, phrase_candidate.bbox, image_bgr.shape, config)
            )
        )
        if not _looks_like_marker_text(phrase_text):
            continue
        if _looks_like_math_expression(phrase_text) and not parsed_margin_marker:
            continue
        if not parsed_margin_marker and not _is_plausible_marker_candidate(
            text=phrase_text,
            bbox=phrase_candidate.bbox,
            image_shape=image_bgr.shape,
            config=config,
            source=phrase_candidate.source,
        ):
            continue
        if not _passes_marker_position_gate(
            text=phrase_text,
            bbox=phrase_candidate.bbox,
            image_shape=image_bgr.shape,
            config=config,
            source=phrase_candidate.source,
        ) and not parsed_margin_marker:
            continue

        question_number = parsed_question_number

        score = _score_candidate(
            question_number=question_number,
            text=phrase_text,
            bbox=phrase_candidate.bbox,
            image_shape=image_bgr.shape,
            ocr_confidence=phrase_candidate.confidence,
            is_line_prefix=True,
            config=config,
            page_type=page_type,
            source=phrase_candidate.source,
        )
        if question_number is None or score <= 0.35:
            continue
        if score < 0.62 and not _has_strong_marker_structure(phrase_text):
            continue

        suspicion_reasons = _marker_suspicion_reasons(
            text=phrase_text,
            bbox=phrase_candidate.bbox,
            image_shape=image_bgr.shape,
            confidence=score,
            source=phrase_candidate.source,
            config=config,
        )
        padded_bbox = phrase_candidate.bbox.padded(
            pad=config.bbox_padding,
            max_width=image_bgr.shape[1],
            max_height=image_bgr.shape[0],
        )
        candidates.append(
            MarkerCandidate(
                question_number=question_number,
                label_bbox=padded_bbox,
                confidence=score,
                ocr_text=phrase_text,
                suspicious=bool(suspicion_reasons),
                suspicion_reasons=suspicion_reasons,
            )
        )

    by_question: dict[int, MarkerCandidate] = {}
    for candidate in sorted(candidates, key=lambda item: (-item.confidence, item.label_bbox.y1)):
        existing = by_question.get(candidate.question_number)
        if existing is None:
            by_question[candidate.question_number] = candidate
            continue

        if candidate.confidence > existing.confidence + 0.05:
            by_question[candidate.question_number] = candidate

    ordered_candidates = _suppress_competing_candidates(list(by_question.values()), config=config)
    if any(_is_explicit_marker_candidate(candidate) for candidate in ordered_candidates):
        ordered_candidates = [
            candidate
            for candidate in ordered_candidates
            if not candidate.suspicious
            or not candidate.suspicion_reasons
            or "bare-numeric" not in candidate.suspicion_reasons
        ]
    return ordered_candidates
