from __future__ import annotations

import re

import cv2
import numpy as np
import pytesseract

from answer_sheet_detector.config import DetectorConfig
from answer_sheet_detector.logging_utils import get_logger, log_event


LOGGER = get_logger("preprocess")


def _rotate_image(image_bgr: np.ndarray, rotation_degrees: int) -> np.ndarray:
    if rotation_degrees == 0:
        return image_bgr
    if rotation_degrees == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation: {rotation_degrees}")


def _resize_for_orientation(image_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    scale = min(1.0, max_dim / max(height, width))
    if scale == 1.0:
        return image_bgr
    return cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _score_horizontal_structure(gray: np.ndarray) -> float:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    row_profile = thresh.mean(axis=1)
    col_profile = thresh.mean(axis=0)
    row_variation = float(np.std(row_profile))
    col_variation = float(np.std(col_profile))
    return row_variation - (0.7 * col_variation)


def _score_horizontal_lines(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=max(40, gray.shape[1] // 8),
        maxLineGap=12,
    )
    if lines is None:
        return 0.0

    horizontal_total = 0.0
    vertical_penalty = 0.0
    for line in lines[:, 0]:
        x1, y1, x2, y2 = map(int, line)
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length <= 0:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle <= 12 or angle >= 168:
            horizontal_total += length
        elif 78 <= angle <= 102:
            vertical_penalty += length

    width = max(1.0, float(gray.shape[1]))
    return (horizontal_total / width) - (0.6 * vertical_penalty / width)


def _orientation_corner_quality(image_bgr: np.ndarray, config: DetectorConfig) -> float:
    preview = _resize_for_orientation(image_bgr, max_dim=config.orientation_preview_max_dim)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    height, width = thresh.shape[:2]
    patch_h = max(12, int(height * 0.12))
    patch_w = max(12, int(width * 0.12))

    top_left = float(thresh[:patch_h, :patch_w].mean())
    top_right = float(thresh[:patch_h, width - patch_w:width].mean())
    bottom_left = float(thresh[height - patch_h:height, :patch_w].mean())
    bottom_right = float(thresh[height - patch_h:height, width - patch_w:width].mean())

    top_total = top_left + top_right
    bottom_total = bottom_left + bottom_right
    if max(top_total, bottom_total) < config.orientation_corner_min_total:
        return 0.0

    return (top_total - bottom_total) / 255.0


def _orientation_text_quality(image_bgr: np.ndarray, config: DetectorConfig) -> float:
    preview = _resize_for_orientation(image_bgr, max_dim=config.orientation_preview_max_dim)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.GaussianBlur(gray, (3, 3), 0)

    pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd
    data = pytesseract.image_to_data(enhanced, config="--psm 11", output_type=pytesseract.Output.DICT)

    readable_words = 0.0
    fragments = 0.0
    explicit_marker_bonus = 0.0
    for raw_text in data["text"]:
        text = raw_text.strip()
        if not text:
            continue
        alpha_runs = re.findall(r"[A-Za-z]{2,}", text)
        if alpha_runs:
            longest_run = max(len(run) for run in alpha_runs)
            if longest_run >= 3:
                readable_words += 1.0
            else:
                readable_words += 0.35
        if len(text) == 1 and text.isalnum():
            fragments += 1.0
        if re.match(r"^\d{1,2}[)\].:]?$", text):
            explicit_marker_bonus += 2.0

    return readable_words + explicit_marker_bonus - (1.1 * fragments)


def _looks_like_orientation_marker(text: str) -> bool:
    compact = text.replace(" ", "").strip()
    if not compact:
        return False
    return (
        re.match(r"^\d{1,2}[)\].:]?$", compact) is not None
        or re.match(r"^\d{1,2}[A-Za-z=]{1,4}$", compact) is not None
        or re.match(r"^(Q|Ans|A)\d{1,2}$", compact, re.IGNORECASE) is not None
    )


def _orientation_marker_quality(image_bgr: np.ndarray, config: DetectorConfig) -> float:
    preview = _resize_for_orientation(image_bgr, max_dim=config.orientation_preview_max_dim)
    preview_height, preview_width = preview.shape[:2]
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.GaussianBlur(gray, (3, 3), 0)

    pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd
    data = pytesseract.image_to_data(enhanced, config="--psm 11", output_type=pytesseract.Output.DICT)

    quality = 0.0
    for i, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        if not text or not _looks_like_orientation_marker(text):
            continue
        try:
            x = int(data["left"][i])
            y = int(data["top"][i])
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            x, y, conf = 0, 0, 0.0

        if x <= int(preview_width * 0.18) and y <= int(preview_height * 0.30):
            quality += 2.5 + max(0.0, conf / 100.0)
        elif x <= int(preview_width * 0.18):
            quality += 1.0 + max(0.0, conf / 150.0)

    return quality


def _orientation_margin_anchor_quality(image_bgr: np.ndarray, config: DetectorConfig) -> float:
    preview = _resize_for_orientation(image_bgr, max_dim=config.orientation_preview_max_dim)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    height, width = thresh.shape[:2]
    band_width = max(20, int(width * config.orientation_margin_band_width_ratio))
    band_height = max(20, int(height * config.orientation_margin_band_height_ratio))
    top_band = thresh[:band_height, :band_width]
    bottom_band = thresh[height - band_height:height, :band_width]

    top_density = float(top_band.mean()) / 255.0
    bottom_density = float(bottom_band.mean()) / 255.0
    if max(top_density, bottom_density) < 0.01:
        return 0.0

    return (top_density - bottom_density) * config.orientation_margin_anchor_bonus


def _score_orientation(image_bgr: np.ndarray, config: DetectorConfig) -> float:
    preview = _resize_for_orientation(image_bgr, max_dim=config.orientation_preview_max_dim)
    preview_height, preview_width = preview.shape[:2]
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.GaussianBlur(gray, (3, 3), 0)

    pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd
    data = pytesseract.image_to_data(enhanced, config="--psm 11", output_type=pytesseract.Output.DICT)

    char_count = 0
    confidence_sum = 0.0
    valid_count = 0
    horizontal_bonus = 0.0
    readable_word_bonus = 0.0
    fragment_penalty = 0.0
    marker_bonus = 0.0

    for i, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        if not text:
            continue

        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            confidence = -1.0

        if confidence < config.orientation_min_ocr_confidence:
            continue

        alnum_chars = sum(ch.isalnum() for ch in text)
        if alnum_chars == 0:
            continue

        width = int(data["width"][i])
        height = int(data["height"][i])
        if width > 0 and height > 0:
            horizontal_bonus += 1.0 if width >= height else -0.75

        alpha_runs = re.findall(r"[A-Za-z]{2,}", text)
        if alpha_runs:
            longest_run = max(len(run) for run in alpha_runs)
            if longest_run >= 3:
                readable_word_bonus += config.orientation_readable_word_bonus
            else:
                readable_word_bonus += config.orientation_readable_word_bonus * 0.35
        elif len(text) == 1:
            fragment_penalty += config.orientation_fragment_penalty

        if sum(ch.isalnum() for ch in text) <= 1 and any(not ch.isalnum() for ch in text):
            fragment_penalty += config.orientation_fragment_penalty * 0.5
        if len(text) == 1 and text.isalnum():
            fragment_penalty += config.orientation_single_char_penalty
        if _looks_like_orientation_marker(text):
            try:
                x = int(data["left"][i])
                y = int(data["top"][i])
            except (TypeError, ValueError):
                x = 0
                y = 0
            if x <= int(preview_width * 0.18) and y <= int(preview_height * 0.30):
                marker_bonus += config.orientation_marker_bonus
            elif x <= int(preview_width * 0.18):
                marker_bonus += config.orientation_marker_bonus * 0.6

        char_count += alnum_chars
        confidence_sum += confidence / 100.0
        valid_count += 1

    if valid_count == 0:
        base_score = 0.0
    else:
        avg_conf = confidence_sum / valid_count
        base_score = (
            (char_count * 0.8)
            + (avg_conf * 8.0)
            + horizontal_bonus
            + readable_word_bonus
            + marker_bonus
            - fragment_penalty
        )

    structure_score = _score_horizontal_structure(gray)
    horizontal_line_score = _score_horizontal_lines(gray)
    corner_score = _orientation_corner_quality(preview, config)
    margin_anchor_score = _orientation_margin_anchor_quality(preview, config)
    base_score += structure_score * config.orientation_structure_weight
    base_score += horizontal_line_score * config.orientation_hough_weight
    base_score += corner_score * config.orientation_corner_weight
    base_score += margin_anchor_score

    if config.orientation_prefer_portrait and preview_height >= preview_width:
        base_score += config.orientation_portrait_bonus

    return base_score


def _orientation_rotations(config: DetectorConfig) -> list[int]:
    rotations = [0, 90, 270]
    if config.allow_upside_down_rotation:
        rotations.append(180)
    return rotations


def _orientation_confidence_from_scores(scores: dict[int, float], chosen_rotation: int) -> float:
    if not scores:
        return 0.0
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_rotation, best_score = ordered[0]
    if chosen_rotation != best_rotation:
        best_score = scores.get(chosen_rotation, best_score)
    second_score = ordered[1][1] if len(ordered) > 1 else best_score
    margin = max(0.0, best_score - second_score)
    scale = abs(best_score) + abs(second_score) + 1.0
    return max(0.0, min(1.0, margin / scale))


def compute_orientation_scores(image_bgr: np.ndarray, config: DetectorConfig) -> dict[int, float]:
    return {
        rotation: _score_orientation(_rotate_image(image_bgr, rotation), config=config)
        for rotation in _orientation_rotations(config)
    }


def suggest_rotation_degrees(image_bgr: np.ndarray, config: DetectorConfig) -> tuple[int, dict[int, float]]:
    if not config.enable_orientation_correction:
        log_event(LOGGER, "rotation_disabled")
        return 0, {0: 0.0}
    if config.forced_rotation_degrees in {0, 90, 180, 270}:
        rotation = int(config.forced_rotation_degrees)
        log_event(LOGGER, "rotation_forced", rotation_degrees=rotation)
        return rotation, {rotation: 0.0}

    candidates = []
    rotations = _orientation_rotations(config)
    for rotation in rotations:
        rotated = _rotate_image(image_bgr, rotation)
        score = _score_orientation(rotated, config=config)
        candidates.append((score, rotation, rotated))

    rotation_map = {rotation: (score, image) for score, rotation, image in candidates}
    if 90 in rotation_map and 270 in rotation_map:
        score_90 = rotation_map[90][0]
        score_270 = rotation_map[270][0]
        score_0 = rotation_map.get(0, (float("-inf"), None))[0]
        sideways_competitive = max(score_90, score_270) >= (score_0 - config.orientation_sideways_tiebreak_margin)
        if sideways_competitive and abs(score_90 - score_270) <= config.orientation_sideways_tiebreak_margin:
            marker_quality_90 = _orientation_marker_quality(rotation_map[90][1], config)
            marker_quality_270 = _orientation_marker_quality(rotation_map[270][1], config)
            if abs(marker_quality_90 - marker_quality_270) > 0.5:
                if marker_quality_90 > marker_quality_270:
                    best_score, best_rotation = score_90, 90
                else:
                    best_score, best_rotation = score_270, 270
            else:
                anchor_quality_90 = _orientation_margin_anchor_quality(rotation_map[90][1], config)
                anchor_quality_270 = _orientation_margin_anchor_quality(rotation_map[270][1], config)
                if abs(anchor_quality_90 - anchor_quality_270) > 0.25:
                    if anchor_quality_90 > anchor_quality_270:
                        best_score, best_rotation = score_90, 90
                    else:
                        best_score, best_rotation = score_270, 270
                else:
                    quality_90 = _orientation_text_quality(rotation_map[90][1], config)
                    quality_270 = _orientation_text_quality(rotation_map[270][1], config)
                    if quality_90 > quality_270:
                        best_score, best_rotation = score_90, 90
                    else:
                        best_score, best_rotation = score_270, 270
            if best_score <= 0:
                log_event(
                    LOGGER,
                    "rotation_scores_non_positive",
                    scores={rotation: round(score, 3) for score, rotation, _ in candidates},
                )
                return 0, {rotation: score for score, rotation, _ in candidates}
            log_event(
                LOGGER,
                "rotation_tiebreak_choice",
                chosen_rotation=best_rotation,
                score_90=round(score_90, 3),
                score_270=round(score_270, 3),
                marker_quality_90=round(marker_quality_90, 3),
                marker_quality_270=round(marker_quality_270, 3),
                anchor_quality_90=round(anchor_quality_90, 3) if 'anchor_quality_90' in locals() else 0.0,
                anchor_quality_270=round(anchor_quality_270, 3) if 'anchor_quality_270' in locals() else 0.0,
            )
            return best_rotation, {rotation: score for score, rotation, _ in candidates}

    best_score, best_rotation, _ = max(candidates, key=lambda item: item[0])
    if best_score <= 0:
        log_event(
            LOGGER,
            "rotation_scores_non_positive",
            scores={rotation: round(score, 3) for score, rotation, _ in candidates},
        )
        return 0, {rotation: score for score, rotation, _ in candidates}
    log_event(
        LOGGER,
        "rotation_choice",
        chosen_rotation=best_rotation,
        scores={rotation: round(score, 3) for score, rotation, _ in candidates},
    )
    return best_rotation, {rotation: score for score, rotation, _ in candidates}


def coarse_orient_image(image_bgr: np.ndarray, config: DetectorConfig) -> tuple[np.ndarray, int, float, dict[int, float]]:
    rotation, scores = suggest_rotation_degrees(image_bgr=image_bgr, config=config)
    confidence = _orientation_confidence_from_scores(scores=scores, chosen_rotation=rotation)
    return _rotate_image(image_bgr, rotation), rotation, confidence, scores


def deskew_image(image_bgr: np.ndarray, config: DetectorConfig) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return image_bgr

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    angle = -angle

    if abs(angle) > config.max_deskew_degrees:
        return image_bgr

    height, width = image_bgr.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def build_red_annotation_mask(image_bgr: np.ndarray, config: DetectorConfig) -> np.ndarray:
    if not config.suppress_red_annotations:
        return np.zeros(image_bgr.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_red_1 = np.array([config.red_hue_low_1, config.red_min_saturation, config.red_min_value], dtype=np.uint8)
    upper_red_1 = np.array([config.red_hue_high_1, 255, 255], dtype=np.uint8)
    lower_red_2 = np.array([config.red_hue_low_2, config.red_min_saturation, config.red_min_value], dtype=np.uint8)
    upper_red_2 = np.array([config.red_hue_high_2, 255, 255], dtype=np.uint8)

    mask_1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
    mask_2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
    red_mask = cv2.bitwise_or(mask_1, mask_2)

    kernel_size = max(1, config.red_mask_dilate_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    red_mask = cv2.dilate(red_mask, kernel, iterations=1)
    return red_mask


def suppress_red_annotations(image_bgr: np.ndarray, config: DetectorConfig) -> tuple[np.ndarray, np.ndarray]:
    red_mask = build_red_annotation_mask(image_bgr=image_bgr, config=config)

    cleaned = image_bgr.copy()
    cleaned[red_mask > 0] = (255, 255, 255)
    return cleaned, red_mask


def preprocess_page(
    image_bgr: np.ndarray,
    config: DetectorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, float, dict[int, float]]:
    oriented, rotation_degrees, orientation_confidence, orientation_scores = coarse_orient_image(image_bgr=image_bgr, config=config)
    corrected_display = deskew_image(oriented, config=config)
    corrected_detection, red_mask = suppress_red_annotations(corrected_display, config=config)
    gray = cv2.cvtColor(corrected_detection, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    return corrected_display, corrected_detection, binary, rotation_degrees, red_mask, orientation_confidence, orientation_scores
