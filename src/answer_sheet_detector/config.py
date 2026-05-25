from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Optional


@dataclass(slots=True)
class DetectorConfig:
    render_dpi: int = 180
    tesseract_cmd: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    page_ocr_backend: str = "paddle"
    crop_ocr_backend: str = "trocr"
    model_cache_dir: Path = Path(os.environ.get("INFERENTICS_MODEL_CACHE", "model_cache_runtime"))
    paddle_lang: str = "en"
    trocr_model_name: str = "microsoft/trocr-small-handwritten"
    export_debug_crops: bool = False
    enable_orientation_correction: bool = True
    forced_rotation_degrees: Optional[int] = None
    orientation_preview_max_dim: int = 1200
    orientation_min_ocr_confidence: float = 10.0
    orientation_prefer_portrait: bool = True
    orientation_portrait_bonus: float = 18.0
    orientation_structure_weight: float = 22.0
    orientation_hough_weight: float = 10.0
    orientation_readable_word_bonus: float = 3.5
    orientation_fragment_penalty: float = 1.5
    orientation_single_char_penalty: float = 3.5
    orientation_sideways_tiebreak_margin: float = 40.0
    orientation_marker_bonus: float = 12.0
    orientation_corner_weight: float = 250.0
    orientation_corner_min_total: float = 60.0
    allow_upside_down_rotation: bool = False
    max_deskew_degrees: float = 4.0
    suppress_red_annotations: bool = True
    red_hue_low_1: int = 0
    red_hue_high_1: int = 12
    red_hue_low_2: int = 168
    red_hue_high_2: int = 180
    red_min_saturation: int = 70
    red_min_value: int = 60
    red_mask_dilate_size: int = 3
    visualization_format: str = "jpg"
    visualization_jpeg_quality: int = 85
    debug_crop_format: str = "jpg"
    debug_crop_jpeg_quality: int = 82
    marker_search_left_ratio: float = 0.24
    strict_marker_left_ratio: float = 0.24
    strict_marker_max_text_length: int = 12
    max_marker_bbox_width_ratio: float = 0.28
    candidate_line_merge_tolerance: int = 42
    marker_search_top_ratio: float = 0.18
    marker_search_bottom_ratio: float = 0.98
    cover_page_search_left_ratio: float = 0.26
    cover_page_search_top_ratio: float = 0.62
    cover_page_search_bottom_ratio: float = 0.98
    regular_page_search_left_ratio: float = 0.28
    regular_page_search_top_ratio: float = 0.03
    regular_page_search_bottom_ratio: float = 0.98
    bbox_padding: int = 14
    group_vertical_tolerance: int = 28
    max_horizontal_join_gap: int = 90
    min_ocr_confidence: float = 20.0
    line_region_kernel_width: int = 55
    line_region_kernel_height: int = 5
    line_region_min_width: int = 60
    line_region_min_height: int = 18
    line_region_max_height: int = 120
    line_region_min_aspect_ratio: float = 1.8
    line_region_max_height_ratio: float = 0.18
    line_prefix_crop_ratio: float = 0.16
    line_prefix_crop_max_width: int = 220
    line_prefix_token_limit: int = 2
    enable_line_prefix_ocr: bool = True
    line_prefix_ocr_only_if_no_markers: bool = True
    line_prefix_max_regions: int = 10
    line_prefix_multi_variant_ocr: bool = True
    line_prefix_left_bonus_threshold: float = 0.12
    orientation_margin_band_width_ratio: float = 0.18
    orientation_margin_band_height_ratio: float = 0.34
    orientation_margin_anchor_bonus: float = 6.5
    exclusion_line_vertical_pad: int = 35
    exclusion_line_horizontal_pad: int = 40
    marks_table_bottom_pad: int = 220
    min_question_number: int = 1
    max_question_number: int = 38
    output_dir: Path = Path("outputs")
    printed_region_keywords: tuple[str, ...] = (
        "signature",
        "invigilator",
        "rechecker",
        "evaluator",
        "supplementary",
        "question no",
        "marks obtained",
        "total marks",
        "total",
    )
    cover_page_keywords: tuple[str, ...] = (
        "question no",
        "marks obtained",
        "total marks",
        "supplementary",
        "invigilator",
        "rechecker",
        "evaluator",
    )
    regex_patterns: list[re.Pattern[str]] = field(
        default_factory=lambda: [
            re.compile(r"\bQ\.?\s*(\d{1,2})\b", re.IGNORECASE),
            re.compile(r"\bAns\.?\s*(\d{1,2})\b", re.IGNORECASE),
            re.compile(r"\bA\s*(\d{1,2})\b", re.IGNORECASE),
            re.compile(r"\((\d{1,2})\)"),
            re.compile(r"\b(\d{1,2})[\)\.]\b"),
        ]
    )
