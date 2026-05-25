from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from answer_sheet_detector.config import DetectorConfig
from answer_sheet_detector.io.pdf_loader import RenderedPage, render_pdf_pages
from answer_sheet_detector.logging_utils import LOG_FILE, get_logger, log_event
from answer_sheet_detector.pipeline import AnswerSheetPipeline
from answer_sheet_detector.preprocess.page_preprocessor import preprocess_page, suggest_rotation_degrees
from answer_sheet_detector.schemas import PageResult
from answer_sheet_detector.viz.overlay import draw_overlay


SAMPLE_PDF_CANDIDATES = [
    Path(r"C:\Users\prati\Downloads\inferentics-sample-student-papers (1)\inferentics-sample-student-papers\sample_paper_A.pdf"),
]
UPLOAD_TEMP_ROOT = Path(tempfile.gettempdir()) / "inferentics_streamlit_uploads"
ROTATION_OPTIONS = ["Use Global", "Auto", "0°", "90° Right", "90° Left"]
PROCESSING_OPTIONS = ["Single Page", "Full PDF"]
LOGGER = get_logger("streamlit")


def _inject_app_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(248, 210, 166, 0.32), transparent 28%),
                radial-gradient(circle at top right, rgba(166, 214, 224, 0.28), transparent 24%),
                linear-gradient(180deg, #f8f4ee 0%, #f1ede6 100%);
            color: #2b2117;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }
        .hero-card, .soft-card {
            background: rgba(255, 252, 247, 0.82);
            border: 1px solid rgba(92, 76, 56, 0.12);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 18px 44px rgba(74, 58, 40, 0.08);
        }
        .soft-card {
            padding: 0.85rem 1rem;
            margin-bottom: 0.8rem;
        }
        .eyebrow {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #8e5e2e;
            font-weight: 700;
        }
        .hero-title {
            font-size: 2rem;
            line-height: 1.05;
            font-weight: 700;
            color: #2b2117;
            margin: 0.2rem 0 0.45rem 0;
        }
        .hero-copy {
            color: #4b4137;
            font-size: 1rem;
            margin: 0;
        }
        :root {
            --app-text: #241b12;
            --app-muted: #5c4c38;
            --app-panel: rgba(255, 252, 247, 0.96);
            --app-panel-border: rgba(92, 76, 56, 0.16);
            --app-accent: #8e5e2e;
        }
        .stApp,
        .stApp p,
        .stApp label,
        .stApp span,
        .stApp div,
        .stApp li {
            color: #2b2117;
        }
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4 {
            color: #241b12;
        }
        [data-testid="stAppViewContainer"] * {
            color: var(--app-text);
        }
        [data-testid="stSidebar"] {
            background: rgba(255, 250, 243, 0.94);
            border-right: 1px solid rgba(92, 76, 56, 0.14);
        }
        [data-testid="stSidebar"] * {
            color: #2b2117 !important;
        }
        [data-testid="stToolbar"] * {
            color: var(--app-text) !important;
        }
        [data-testid="stHeader"] {
            background: rgba(241, 237, 230, 0.82);
        }
        [data-testid="stHeader"] * {
            color: var(--app-text) !important;
        }
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-headerNoPadding"] {
            color: var(--app-text) !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricDelta"] {
            color: #241b12 !important;
        }
        .stRadio label,
        .stSelectbox label,
        .stSlider label,
        .stToggle label,
        .stFileUploader label,
        .stDownloadButton label,
        .stTextInput label {
            color: #2b2117 !important;
            font-weight: 600;
        }
        .stRadio div[role="radiogroup"] label,
        .stCheckbox label,
        .stToggle p {
            color: #2b2117 !important;
        }
        .stRadio div[role="radiogroup"] > label,
        .stSelectbox div[data-baseweb="select"] *,
        .stMultiSelect div[data-baseweb="select"] *,
        .stNumberInput *,
        .stTextInput *,
        .stTextArea *,
        .stDateInput *,
        .stTimeInput * {
            color: var(--app-text) !important;
        }
        div[data-baseweb="select"] > div {
            background: var(--app-panel) !important;
            border-color: var(--app-panel-border) !important;
        }
        div[data-baseweb="select"] input {
            color: var(--app-text) !important;
        }
        div[role="listbox"] *,
        ul[role="listbox"] * {
            color: var(--app-text) !important;
            background: #fffaf5 !important;
        }
        [data-baseweb="popover"] *,
        [data-baseweb="menu"] * {
            color: var(--app-text) !important;
        }
        .stFileUploader section,
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploaderDropzoneInstructions"] > div,
        [data-testid="stFileUploaderDropzoneInstructions"] > div > div,
        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            background: var(--app-panel) !important;
            color: var(--app-text) !important;
            border-color: var(--app-panel-border) !important;
        }
        .stTextArea textarea,
        .stTextArea textarea:disabled,
        .stTextArea [data-baseweb="textarea"],
        .stTextArea [data-baseweb="base-input"],
        .stTextArea [data-testid="stTextArea"],
        .stTextArea [data-testid="stTextArea"] * {
            background: rgba(255, 250, 243, 0.98) !important;
            color: var(--app-text) !important;
            -webkit-text-fill-color: var(--app-text) !important;
            border-color: var(--app-panel-border) !important;
        }
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stFileUploaderDropzone"] * {
            color: var(--app-text) !important;
            background: rgba(255, 250, 243, 0.98) !important;
            border-color: var(--app-panel-border) !important;
        }
        .stButton > button,
        .stDownloadButton > button {
            background: rgba(255, 250, 243, 0.98) !important;
            color: #241b12 !important;
            border: 1px solid rgba(92, 76, 56, 0.16);
            box-shadow: none !important;
            opacity: 1 !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background: #f2e7d7 !important;
            color: #241b12 !important;
            border-color: rgba(142, 94, 46, 0.55) !important;
        }
        .stButton > button:disabled,
        .stDownloadButton > button:disabled {
            background: rgba(241, 237, 230, 0.96) !important;
            color: #5c4c38 !important;
            border-color: rgba(92, 76, 56, 0.12) !important;
            opacity: 1 !important;
        }
        .stButton > button p,
        .stDownloadButton > button p,
        .stButton > button span,
        .stDownloadButton > button span {
            color: inherit !important;
        }
        .stFileUploader button,
        .stFileUploader button *,
        .stFileUploader [data-testid="stBaseButton-secondary"],
        .stFileUploader [data-testid="stBaseButton-secondary"] * {
            color: var(--app-text) !important;
        }
        .stFileUploader small,
        .stFileUploader span,
        .stFileUploader p {
            color: var(--app-text) !important;
        }
        .stFileUploader svg,
        .stFileUploader path {
            fill: var(--app-accent) !important;
            color: var(--app-accent) !important;
        }
        .stButton > button[kind="primary"] {
            background: #8e5e2e;
            color: #fffaf5 !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: #75491f !important;
            color: #fffaf5 !important;
        }
        .stDataFrame, .stTable {
            color: #241b12;
        }
        [data-testid="stDataFrame"] *,
        [data-testid="stTable"] * {
            color: var(--app-text) !important;
        }
        [data-testid="stDataFrame"] [role="grid"],
        [data-testid="stDataFrame"] [role="grid"] * {
            background: rgba(255, 252, 247, 0.96) !important;
        }
        [data-testid="stDataFrame"] [role="columnheader"],
        [data-testid="stDataFrame"] [role="gridcell"],
        [data-testid="stDataFrame"] [role="rowheader"] {
            color: var(--app-text) !important;
        }
        .stExpander summary,
        .stExpander details summary p {
            color: #241b12 !important;
        }
        [data-testid="stExpander"] {
            background: rgba(255, 252, 247, 0.88);
            border: 1px solid rgba(92, 76, 56, 0.14);
            border-radius: 14px;
        }
        [data-testid="stAlertContainer"] *,
        [data-testid="stMarkdownContainer"] *,
        [data-testid="stJson"] *,
        [data-testid="stCodeBlock"] * {
            color: var(--app-text) !important;
        }
        [data-testid="stCodeBlock"],
        [data-testid="stCode"],
        .stCode,
        .stCodeBlock,
        pre,
        pre code {
            background: rgba(255, 250, 243, 0.98) !important;
            color: var(--app-text) !important;
            border: 1px solid var(--app-panel-border) !important;
        }
        [data-testid="stCodeBlock"] code,
        [data-testid="stCode"] code,
        .stCode code,
        .stCode pre,
        .stCode span,
        pre span,
        code span {
            color: var(--app-text) !important;
            -webkit-text-fill-color: var(--app-text) !important;
            background: transparent !important;
            text-shadow: none !important;
        }
        [data-testid="stCodeBlock"] pre,
        [data-testid="stCode"] pre,
        [data-testid="stJson"] {
            background: rgba(250, 246, 240, 0.96) !important;
        }
        [data-testid="stJson"],
        [data-testid="stJson"] * {
            color: var(--app-text) !important;
            background: rgba(255, 250, 243, 0.98) !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="popover"] *,
        [role="tooltip"],
        [role="tooltip"] * {
            background: rgba(255, 250, 243, 0.98) !important;
            color: var(--app-text) !important;
        }
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {
            background: rgba(255, 250, 243, 0.9) !important;
        }
        [data-testid="stStatusWidget"] *,
        [data-testid="stToolbar"] * {
            color: var(--app-text) !important;
        }
        [data-testid="stForm"] {
            background: rgba(255, 252, 247, 0.92) !important;
            border: 1px solid var(--app-panel-border) !important;
        }
        .stCaption,
        [data-testid="stCaptionContainer"] {
            color: #5c4c38 !important;
        }
        code {
            background: rgba(244, 236, 223, 0.95) !important;
            color: #6f3514 !important;
            border: 1px solid rgba(92, 76, 56, 0.12) !important;
            border-radius: 8px !important;
            padding: 0.12rem 0.38rem !important;
        }
        pre {
            color: #241b12 !important;
        }
        a, a:visited {
            color: #7a4b1f !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _rotate_for_preview(image_bgr, rotation_degrees: int):
    if rotation_degrees == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_bgr


def _thumbnail_for_review(image_bgr, max_width: int = 900):
    height, width = image_bgr.shape[:2]
    if width <= max_width:
        return image_bgr
    scale = max_width / float(width)
    return cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _available_sample_pdfs() -> list[Path]:
    return [path for path in SAMPLE_PDF_CANDIDATES if path.exists()]


def _safe_upload_name(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    return cleaned or "uploaded.pdf"


def _write_uploaded_pdf(uploaded_file) -> Path:
    UPLOAD_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    file_bytes = bytes(uploaded_file.getbuffer())
    content_hash = hashlib.sha1(file_bytes).hexdigest()[:12]
    safe_name = _safe_upload_name(uploaded_file.name)
    pdf_path = UPLOAD_TEMP_ROOT / f"{content_hash}_{safe_name}"
    pdf_path.write_bytes(file_bytes)
    log_event(LOGGER, "uploaded_pdf_saved", filename=uploaded_file.name, saved_path=str(pdf_path))
    return pdf_path


def _cached_render_pages(pdf_path_str: str, dpi: int) -> list[RenderedPage]:
    return render_pdf_pages(Path(pdf_path_str), dpi=dpi)


def _rotation_label_to_degrees(label: str) -> int | None:
    mapping = {
        "Use Global": None,
        "Auto": None,
        "0°": 0,
        "90° Right": 90,
        "90° Left": 270,
    }
    return mapping[label]


def _rotation_degrees_to_label(rotation: int) -> str:
    mapping = {
        0: "0°",
        90: "90° Right",
        180: "0°",
        270: "90° Left",
    }
    return mapping.get(rotation, "0°")


def _document_key(pdf_path: Path, dpi: int) -> str:
    payload = f"{pdf_path.resolve()}::{dpi}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _results_state_key(document_key: str, mode: str) -> str:
    return f"results::{document_key}::{mode}"


def _page_override_state_key(document_key: str) -> str:
    return f"page-overrides::{document_key}"


def _page_override_draft_key(document_key: str, page_index: int) -> str:
    return f"page-override-draft::{document_key}::{page_index}"


def _active_results_mode_key(document_key: str) -> str:
    return f"active-results-mode::{document_key}"


def _override_change_flag_key(document_key: str) -> str:
    return f"override-change-flag::{document_key}"


def _build_base_config(
    export_debug: bool,
    suppress_red: bool,
    correct_orientation: bool,
    global_rotation_label: str,
    render_dpi: int,
    page_backend: str,
    crop_backend: str,
) -> DetectorConfig:
    return DetectorConfig(
        export_debug_crops=export_debug,
        suppress_red_annotations=suppress_red,
        enable_orientation_correction=correct_orientation,
        forced_rotation_degrees=_rotation_label_to_degrees(global_rotation_label),
        render_dpi=render_dpi,
        page_ocr_backend=page_backend,
        crop_ocr_backend=crop_backend,
    )


def _config_for_page(base_config: DetectorConfig, page_override_label: str | None) -> DetectorConfig:
    if not page_override_label or page_override_label == "Use Global":
        return base_config
    return replace(base_config, forced_rotation_degrees=_rotation_label_to_degrees(page_override_label))


def _run_single_page(
    page: RenderedPage,
    base_config: DetectorConfig,
    page_override_label: str | None,
) -> PageResult:
    page_config = _config_for_page(base_config, page_override_label)
    log_event(
        LOGGER,
        "single_page_run_requested",
        document_name=page.document_name,
        page_index=page.page_index,
        page_override=page_override_label or "Use Global",
    )
    pipeline = AnswerSheetPipeline(config=page_config)
    return pipeline.run_page(page.document_name, page.page_index, page.image_bgr)


def _run_full_pdf(
    pages: list[RenderedPage],
    base_config: DetectorConfig,
    page_overrides: dict[int, str],
) -> list[PageResult]:
    log_event(
        LOGGER,
        "full_pdf_run_requested",
        page_count=len(pages),
        page_override_count=len(page_overrides),
    )
    progress = st.progress(0.0, text="Preparing full-PDF rotation plan...")
    status = st.empty()
    effective_page_overrides = _resolve_full_pdf_rotation_overrides(
        pages=pages,
        base_config=base_config,
        page_overrides=page_overrides,
        progress_bar=progress,
        status=status,
    )
    progress.progress(0.0, text="Processing pages...")
    results: list[PageResult] = []
    total_pages = max(1, len(pages))

    for index, page in enumerate(pages, start=1):
        override_label = effective_page_overrides.get(page.page_index, "Use Global")
        page_config = _config_for_page(base_config, override_label)
        pipeline = AnswerSheetPipeline(config=page_config)
        result = pipeline.run_page(page.document_name, page.page_index, page.image_bgr)
        results.append(result)
        progress.progress(index / total_pages, text=f"Processed {index}/{total_pages} pages")
        status.caption(
            f"Page {page.page_index + 1}: rotation "
            f"{result.rotation_degrees}°, detections {len(result.detections)}"
        )

    progress.empty()
    status.empty()
    log_event(LOGGER, "full_pdf_run_complete", page_count=len(results))
    return results


def _resolve_full_pdf_rotation_overrides(
    pages: list[RenderedPage],
    base_config: DetectorConfig,
    page_overrides: dict[int, str],
    progress_bar=None,
    status=None,
) -> dict[int, str]:
    effective_overrides = dict(page_overrides)
    global_forced_rotation = base_config.forced_rotation_degrees
    if not base_config.enable_orientation_correction or global_forced_rotation in {0, 90, 180, 270}:
        return effective_overrides

    auto_suggestions: dict[int, tuple[int, dict[int, float]]] = {}
    total_pages = max(1, len(pages))
    for index, page in enumerate(pages, start=1):
        override_label = effective_overrides.get(page.page_index, "Use Global")
        forced = _rotation_label_to_degrees(override_label)
        if forced in {0, 90, 180, 270}:
            auto_suggestions[page.page_index] = (forced, {forced: 0.0})
        else:
            page_config = _config_for_page(base_config, override_label)
            rotation, scores = suggest_rotation_degrees(page.image_bgr, page_config)
            auto_suggestions[page.page_index] = (rotation, scores)

        if progress_bar is not None:
            progress_bar.progress(
                index / total_pages,
                text=f"Preparing rotation plan {index}/{total_pages} pages...",
            )
        if status is not None:
            suggested_rotation, _ = auto_suggestions[page.page_index]
            status.caption(
                f"Rotation plan page {page.page_index + 1}: {suggested_rotation}°"
            )

    for page in pages:
        override_label = effective_overrides.get(page.page_index, "Use Global")
        if _rotation_label_to_degrees(override_label) in {0, 90, 180, 270}:
            continue

        suggested_rotation, scores = auto_suggestions[page.page_index]
        if suggested_rotation not in {90, 270}:
            continue

        score_90 = scores.get(90)
        score_270 = scores.get(270)
        if score_90 is None or score_270 is None:
            continue
        if abs(score_90 - score_270) > base_config.orientation_sideways_tiebreak_margin:
            continue

        neighbor_votes: list[int] = []
        for offset in (-2, -1, 1, 2):
            neighbor_index = page.page_index + offset
            if neighbor_index < 0 or neighbor_index >= len(pages):
                continue
            neighbor_rotation, _ = auto_suggestions.get(neighbor_index, (0, {}))
            if neighbor_rotation in {90, 270}:
                neighbor_votes.append(neighbor_rotation)

        if not neighbor_votes:
            continue

        vote_90 = neighbor_votes.count(90)
        vote_270 = neighbor_votes.count(270)
        if max(vote_90, vote_270) < 2 or vote_90 == vote_270:
            continue

        smoothed_rotation = 90 if vote_90 > vote_270 else 270
        auto_suggestions[page.page_index] = (smoothed_rotation, scores)

    for page in pages:
        override_label = effective_overrides.get(page.page_index, "Use Global")
        if _rotation_label_to_degrees(override_label) in {0, 90, 180, 270}:
            continue
        suggested_rotation, _ = auto_suggestions[page.page_index]
        effective_overrides[page.page_index] = _rotation_degrees_to_label(suggested_rotation)

    log_event(
        LOGGER,
        "full_pdf_rotation_plan_ready",
        effective_overrides=effective_overrides,
    )
    return effective_overrides


def _read_recent_logs(limit: int = 120) -> str:
    if not LOG_FILE.exists():
        return "No logs yet."
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-limit:])


def _render_log_block(log_text: str) -> None:
    escaped = (
        log_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _label_value(label: str, value: str) -> None:
    safe_label = (
        str(label).replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    safe_value = (
        str(value).replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    st.markdown(
        f"""
        <div style="margin: 0.2rem 0 0.7rem 0;">
            <div style="font-size: 0.95rem; color: #4b4137; margin-bottom: 0.18rem;">{safe_label}</div>
            <div style="
                background: rgba(244, 236, 223, 0.92);
                color: #6f3514;
                border: 1px solid rgba(92, 76, 56, 0.12);
                border-radius: 8px;
                padding: 0.28rem 0.5rem;
                font-size: 0.95rem;
                word-break: break-word;
            ">{safe_value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _summarize_results(results: list[PageResult]) -> dict[str, float | int]:
    total_pages = len(results)
    detected_pages = sum(1 for result in results if result.detections)
    total_detections = sum(len(result.detections) for result in results)
    rotated_pages = sum(1 for result in results if result.rotation_degrees != 0)
    review_pages = sum(1 for result in results if result.needs_review)
    suspicious_detections = sum(1 for result in results for det in result.detections if det.suspicious)
    avg_conf = (
        sum(det.confidence for result in results for det in result.detections) / max(1, total_detections)
    )
    avg_orientation_confidence = (
        sum(result.orientation_confidence for result in results) / max(1, total_pages)
    )
    return {
        "total_pages": total_pages,
        "detected_pages": detected_pages,
        "total_detections": total_detections,
        "rotated_pages": rotated_pages,
        "avg_conf": avg_conf,
        "review_pages": review_pages,
        "suspicious_detections": suspicious_detections,
        "avg_orientation_confidence": avg_orientation_confidence,
    }


def _rotation_status_label(rotation_degrees: int) -> str:
    if rotation_degrees == 0:
        return "Upright"
    if rotation_degrees == 90:
        return "Rotated Right"
    if rotation_degrees == 270:
        return "Rotated Left"
    if rotation_degrees == 180:
        return "Upside Down"
    return f"{rotation_degrees}°"


def _confidence_label(value: float) -> str:
    if value >= 0.45:
        return "High"
    if value >= 0.18:
        return "Medium"
    return "Low"


def _page_status_label(result: PageResult | None) -> str:
    if result is None:
        return "Not processed"
    mapping = {
        "markers_detected": "Markers detected",
        "markers_detected_needs_review": "Markers detected, review suggested",
        "continuation_candidate": "Continuation candidate",
        "sparse_or_blank": "Sparse or blank page",
        "no_markers_detected": "No markers detected",
    }
    return mapping.get(result.page_status, result.page_status.replace("_", " ").title())


def _result_lookup(results: list[PageResult]) -> dict[int, PageResult]:
    return {result.page_index: result for result in results}


def _display_page_result(
    selected_page: RenderedPage,
    base_config: DetectorConfig,
    page_override_label: str | None,
    result: PageResult | None,
    page_error: Exception | None,
) -> None:
    page_config = _config_for_page(base_config, page_override_label)
    (
        corrected_display,
        corrected_detection,
        binary,
        _rotation_degrees,
        red_mask,
        orientation_confidence,
        orientation_scores,
    ) = preprocess_page(selected_page.image_bgr, config=page_config)
    overlay = draw_overlay(corrected_display, result) if result is not None else corrected_display.copy()

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    display_mode = st.radio(
        "Preview mode",
        options=["Overlay", "Corrected Page", "Detection Image", "Binary", "Raw Upload"],
        horizontal=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if display_mode == "Corrected Page":
        display_image = _to_rgb(corrected_display)
    elif display_mode == "Overlay":
        display_image = _to_rgb(overlay)
    elif display_mode == "Detection Image":
        display_image = _to_rgb(corrected_detection)
    elif display_mode == "Binary":
        display_image = binary
    else:
        display_image = _to_rgb(selected_page.image_bgr)

    if page_error is not None:
        st.error(f"Page processing failed: {page_error}")
        st.caption("The page image is still shown so you can inspect it and adjust the page rotation override.")

    left, right = st.columns([2, 1])
    with left:
        st.image(display_image, use_container_width=True)
    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Page Summary")
        _label_value("Document", selected_page.document_name)
        _label_value("Page", str(selected_page.page_index + 1))
        _label_value("Override", page_override_label or "Use Global")
        if result is not None:
            r1, r2 = st.columns(2)
            r1.metric("Rotation", _rotation_status_label(result.rotation_degrees))
            r2.metric("Detections", len(result.detections))
            c1, c2 = st.columns(2)
            c1.metric("Orientation confidence", _confidence_label(result.orientation_confidence))
            c2.metric("Status", "Review" if result.needs_review else "OK")
            if result.detections:
                avg_conf = sum(d.confidence for d in result.detections) / len(result.detections)
                st.metric("Average confidence", f"{avg_conf:.2f}")
            st.caption(f"Page status: {_page_status_label(result)}")
            if result.review_notes:
                st.caption("Review notes: " + ", ".join(result.review_notes))
        else:
            st.caption(f"Orientation confidence: {_confidence_label(orientation_confidence)}")
            if orientation_scores:
                st.caption("Orientation scores: " + ", ".join(f"{deg}°={score:.1f}" for deg, score in sorted(orientation_scores.items())))
        if page_config.suppress_red_annotations:
            red_pixels = int((red_mask > 0).sum())
            st.caption(f"Red annotation mask pixels: {red_pixels}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Detections")
    table_rows: list[dict[str, Any]] = []
    if result is not None:
        table_rows = [
            {
                "question_number": d.question_number,
                "confidence": round(d.confidence, 3),
                "suspicious": d.suspicious,
                "suspicion_reasons": ", ".join(d.suspicion_reasons or []),
                "ocr_text": d.ocr_text,
                "label_bbox": d.label_bbox.to_dict(),
                "answer_bbox": d.answer_bbox.to_dict(),
            }
            for d in result.detections
        ]
    if table_rows:
        st.dataframe(table_rows, use_container_width=True)
    elif page_error is None:
        st.info("No answer markers were detected on this page.")
    else:
        st.info("Detections are unavailable because page processing failed.")

    if result is not None:
        with st.expander("Full Page JSON", expanded=False):
            st.json(result.to_dict(), expanded=2)

        st.download_button(
            label="Download page JSON",
            data=json.dumps(result.to_dict(), indent=2),
            file_name=f"{result.document_name}_page_{result.page_index + 1}.json",
            mime="application/json",
        )


def _render_all_pages_review(
    pages: list[RenderedPage],
    base_config: DetectorConfig,
    page_overrides: dict[int, str],
    result_lookup: dict[int, PageResult],
    document_key: str,
) -> None:
    with st.expander("All Pages Review", expanded=True):
        st.caption("Each card shows the current chosen rotation and detection count so you can spot bad pages quickly.")

        for row_start in range(0, len(pages), 2):
            row_pages = pages[row_start:row_start + 2]
            columns = st.columns(len(row_pages))
            for column, page in zip(columns, row_pages, strict=True):
                page_override_label = page_overrides.get(page.page_index, "Use Global")
                page_result = result_lookup.get(page.page_index)
                rotation_degrees = page_result.rotation_degrees if page_result is not None else 0
                detection_count = len(page_result.detections) if page_result is not None else 0
                preview_image = _thumbnail_for_review(_rotate_for_preview(page.image_bgr, rotation_degrees))

                with column:
                    st.image(_to_rgb(preview_image), use_container_width=True)
                    st.caption(
                        f"Page {page.page_index + 1} | "
                        f"Rotation {rotation_degrees}° | "
                        f"Detections {detection_count}"
                    )
                    if page_result is not None:
                        st.caption(
                            f"Status: {_page_status_label(page_result)} | "
                            f"Orientation confidence: {_confidence_label(page_result.orientation_confidence)}"
                        )
                    if page_override_label != "Use Global":
                        st.caption(f"Override: {page_override_label}")
                    rotate_cols = st.columns(4)
                    if rotate_cols[0].button("Auto", key=f"review-auto-{page.page_index}", use_container_width=True):
                        page_overrides[page.page_index] = "Auto"
                        st.session_state[_override_change_flag_key(document_key)] = True
                        st.rerun()
                    if rotate_cols[1].button("0°", key=f"review-0-{page.page_index}", use_container_width=True):
                        page_overrides[page.page_index] = "0°"
                        st.session_state[_override_change_flag_key(document_key)] = True
                        st.rerun()
                    if rotate_cols[2].button("Right", key=f"review-r-{page.page_index}", use_container_width=True):
                        page_overrides[page.page_index] = "90° Right"
                        st.session_state[_override_change_flag_key(document_key)] = True
                        st.rerun()
                    if rotate_cols[3].button("Left", key=f"review-l-{page.page_index}", use_container_width=True):
                        page_overrides[page.page_index] = "90° Left"
                        st.session_state[_override_change_flag_key(document_key)] = True
                        st.rerun()


st.set_page_config(page_title="Answer Sheet Detector", layout="wide")
_inject_app_styles()
st.markdown(
    """
    <div class="hero-card">
      <div class="eyebrow">Inferentics Demo</div>
      <div class="hero-title">Handwritten Answer Sheet Detector</div>
      <p class="hero-copy">Review scanned answer sheets, auto-correct page rotation, inspect detected answer regions, and step in with page-level overrides only when needed.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(f"Session log file: {LOG_FILE}")

with st.sidebar:
    st.header("Processing")
    processing_mode = st.radio("Processing mode", options=PROCESSING_OPTIONS, horizontal=False)
    st.divider()
    st.subheader("Preprocessing")
    export_debug = st.toggle("Enable debug crops", value=False)
    suppress_red = st.toggle("Suppress red teacher marks", value=True)
    correct_orientation = st.toggle("Auto-rotate pages", value=True)
    global_rotation_mode = st.selectbox("Global rotation override", options=["Auto", "0°", "90° Right", "90° Left"], index=0)
    st.divider()
    st.subheader("OCR")
    page_backend = st.selectbox("Page OCR backend", options=["paddle"], index=0)
    crop_backend = st.selectbox("Crop OCR backend", options=["trocr"], index=0)
    render_dpi = st.slider("Render DPI", min_value=150, max_value=260, value=180, step=10)
    st.divider()
    st.caption("Use page-level overrides only for pages where auto-rotation remains ambiguous. Single-page mode is the fastest inspection path.")

sample_pdfs = _available_sample_pdfs()
source_options = ["Upload PDF"]
if sample_pdfs:
    source_options.append("Use sample PDF")
source_mode = st.radio("Input source", options=source_options, horizontal=True)

selected_pdf_path: Path | None = None
if source_mode == "Upload PDF":
    uploaded_file = st.file_uploader("Upload answer sheet PDF", type=["pdf"])
    if uploaded_file is not None:
        selected_pdf_path = _write_uploaded_pdf(uploaded_file)
else:
    sample_map = {path.name: path for path in sample_pdfs}
    selected_sample_name = st.selectbox("Choose sample PDF", options=list(sample_map))
    selected_pdf_path = sample_map[selected_sample_name]
    st.caption(f"Using sample: {selected_pdf_path}")

if selected_pdf_path is None:
    st.info("Upload a PDF or choose the sample sheet to run the detector and inspect outputs.")
    st.stop()

log_event(LOGGER, "document_selected", pdf_path=str(selected_pdf_path))

base_config = _build_base_config(
    export_debug=export_debug,
    suppress_red=suppress_red,
    correct_orientation=correct_orientation,
    global_rotation_label=global_rotation_mode,
    render_dpi=render_dpi,
    page_backend=page_backend,
    crop_backend=crop_backend,
)

pages = _cached_render_pages(str(selected_pdf_path), base_config.render_dpi)
document_key = _document_key(selected_pdf_path, base_config.render_dpi)
page_override_key = _page_override_state_key(document_key)
if page_override_key not in st.session_state:
    st.session_state[page_override_key] = {}
page_overrides: dict[int, str] = st.session_state[page_override_key]
active_results_mode_key = _active_results_mode_key(document_key)
if active_results_mode_key not in st.session_state:
    st.session_state[active_results_mode_key] = processing_mode
override_change_flag_key = _override_change_flag_key(document_key)
if override_change_flag_key not in st.session_state:
    st.session_state[override_change_flag_key] = False

m1, m2, m3 = st.columns(3)
m1.metric("Pages", len(pages))
m2.metric("Mode", processing_mode)
m3.metric("Global Rotation", global_rotation_mode)

page_options = [f"Page {idx + 1}" for idx in range(len(pages))]
selected_label = st.selectbox("Select page", page_options)
selected_index = page_options.index(selected_label)
selected_page = pages[selected_index]

current_page_override = page_overrides.get(selected_index, "Use Global")
draft_override_key = _page_override_draft_key(document_key, selected_index)
if draft_override_key not in st.session_state:
    st.session_state[draft_override_key] = current_page_override if current_page_override in ROTATION_OPTIONS else "Use Global"

selected_page_override = st.selectbox(
    "Selected page rotation override",
    options=ROTATION_OPTIONS,
    index=ROTATION_OPTIONS.index(
        st.session_state[draft_override_key]
        if st.session_state[draft_override_key] in ROTATION_OPTIONS
        else "Use Global"
    ),
    key=f"page-override-select::{document_key}::{selected_index}",
)
st.session_state[draft_override_key] = selected_page_override

override_cols = st.columns(3)
with override_cols[0]:
    if st.button("Apply To This Page", use_container_width=True):
        page_overrides[selected_index] = selected_page_override
        st.session_state[override_change_flag_key] = True
        log_event(
            LOGGER,
            "page_override_applied",
            page_index=selected_index,
            override=selected_page_override,
        )
        st.success(f"Saved override {selected_page_override} for page {selected_index + 1}.")
with override_cols[1]:
    if st.button("Clear This Page Override", use_container_width=True):
        page_overrides.pop(selected_index, None)
        st.session_state[draft_override_key] = "Use Global"
        st.session_state[override_change_flag_key] = True
        log_event(LOGGER, "page_override_cleared", page_index=selected_index)
        st.success(f"Cleared override for page {selected_index + 1}.")
with override_cols[2]:
    if st.button("Clear All Page Overrides", use_container_width=True):
        page_overrides.clear()
        for page_idx in range(len(pages)):
            st.session_state[_page_override_draft_key(document_key, page_idx)] = "Use Global"
        st.session_state[override_change_flag_key] = True
        log_event(LOGGER, "all_page_overrides_cleared", page_count=len(pages))
        st.success("Cleared all page-specific overrides.")

display_mode = st.session_state.get(active_results_mode_key, processing_mode)
if display_mode not in PROCESSING_OPTIONS:
    display_mode = processing_mode
cached_results = st.session_state.get(_results_state_key(document_key, display_mode))
if st.session_state.get(override_change_flag_key):
    st.info("Rotation override updated. Rerun the page or full PDF to refresh results.")
    st.session_state[override_change_flag_key] = False
just_completed_message: str | None = None

action_cols = st.columns(2)
with action_cols[0]:
    run_single = st.button("Run Selected Page", type="primary", use_container_width=True)
with action_cols[1]:
    run_full = st.button("Run Full PDF", use_container_width=True)

if run_single:
    try:
        single_result = _run_single_page(
            selected_page,
            base_config=base_config,
            page_override_label=page_overrides.get(selected_index, "Use Global"),
        )
        single_payload = {
            "results": [single_result],
            "error": None,
        }
        st.session_state[_results_state_key(document_key, "Single Page")] = single_payload
        st.session_state[active_results_mode_key] = "Single Page"
        display_mode = "Single Page"
        cached_results = single_payload
        just_completed_message = f"Processed page {selected_index + 1}."
    except Exception as exc:
        log_event(LOGGER, "single_page_run_failed", page_index=selected_index, error=str(exc))
        single_payload = {
            "results": [],
            "error": str(exc),
        }
        st.session_state[_results_state_key(document_key, "Single Page")] = single_payload
        st.session_state[active_results_mode_key] = "Single Page"
        display_mode = "Single Page"
        cached_results = single_payload

if run_full:
    try:
        full_results = _run_full_pdf(pages, base_config=base_config, page_overrides=page_overrides)
        full_payload = {
            "results": full_results,
            "error": None,
        }
        st.session_state[_results_state_key(document_key, "Full PDF")] = full_payload
        st.session_state[active_results_mode_key] = "Full PDF"
        display_mode = "Full PDF"
        cached_results = full_payload
        just_completed_message = f"Processed all {len(pages)} pages."
    except Exception as exc:
        log_event(LOGGER, "full_pdf_run_failed", error=str(exc))
        full_payload = {
            "results": [],
            "error": str(exc),
        }
        st.session_state[_results_state_key(document_key, "Full PDF")] = full_payload
        st.session_state[active_results_mode_key] = "Full PDF"
        display_mode = "Full PDF"
        cached_results = full_payload

if cached_results is None:
    cached_results = st.session_state.get(_results_state_key(document_key, display_mode))
result_lookup: dict[int, PageResult] = {}
page_error: Exception | None = None
summary: dict[str, float | int] | None = None

if cached_results:
    if cached_results.get("error"):
        st.error(f"{display_mode} processing failed: {cached_results['error']}")
    results = cached_results.get("results", [])
    if results:
        result_lookup = _result_lookup(results)
        summary = _summarize_results(results)
        if just_completed_message is not None:
            st.success(just_completed_message)

if summary is not None:
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Pages With Detections", int(summary["detected_pages"]))
    s2.metric("Detected Regions", int(summary["total_detections"]))
    s3.metric("Rotated Pages", int(summary["rotated_pages"]))
    s4.metric("Average Confidence", f"{summary['avg_conf']:.2f}")
    s5.metric("Review Pages", int(summary["review_pages"]))
    s6.metric("Avg Orientation", _confidence_label(float(summary["avg_orientation_confidence"])))

    all_results_payload = [result.to_dict() for result in sorted(result_lookup.values(), key=lambda item: item.page_index)]
    st.download_button(
        label="Download All Results JSON",
        data=json.dumps(all_results_payload, indent=2),
        file_name=f"{selected_pdf_path.stem}_results.json",
        mime="application/json",
    )
    if display_mode == "Full PDF":
        _render_all_pages_review(
            pages=pages,
            base_config=base_config,
            page_overrides=page_overrides,
            result_lookup=result_lookup,
            document_key=document_key,
        )
else:
    st.info(f"Choose an action above to process the {display_mode.lower()} workflow.")

selected_result = result_lookup.get(selected_index)
if selected_result is None and display_mode == "Full PDF":
    single_cached = st.session_state.get(_results_state_key(document_key, "Single Page"))
    if single_cached and not single_cached.get("error"):
        single_results = single_cached.get("results", [])
        if single_results:
            selected_result = single_results[0]
_display_page_result(
    selected_page=selected_page,
    base_config=base_config,
    page_override_label=page_overrides.get(selected_index, "Use Global"),
    result=selected_result,
    page_error=page_error,
)

with st.expander("Recent Logs", expanded=False):
    st.caption("logs/inferentics.log")
    _render_log_block(_read_recent_logs())
