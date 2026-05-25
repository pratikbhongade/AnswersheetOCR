from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from answer_sheet_detector.config import DetectorConfig
from answer_sheet_detector.detect.label_detector import detect_question_markers, export_debug_line_prefix_crops
from answer_sheet_detector.io.pdf_loader import render_pdf_pages
from answer_sheet_detector.logging_utils import get_logger, log_event
from answer_sheet_detector.preprocess.page_preprocessor import preprocess_page
from answer_sheet_detector.regions.answer_region_builder import build_answer_regions
from answer_sheet_detector.schemas import PageResult
from answer_sheet_detector.viz.overlay import draw_overlay


class AnswerSheetPipeline:
    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._page_artifacts: dict[tuple[str, int], dict[str, Any]] = {}
        self._logger = get_logger("pipeline")

    def _save_image(self, image_bgr, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = output_path.suffix.lower()
        params: list[int] = []
        if suffix in {".jpg", ".jpeg"}:
            params = [cv2.IMWRITE_JPEG_QUALITY, self.config.visualization_jpeg_quality]
        ok = cv2.imwrite(str(output_path), image_bgr, params)
        if ok:
            return

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if suffix in {".jpg", ".jpeg"}:
            Image.fromarray(image_rgb).save(output_path, quality=self.config.visualization_jpeg_quality)
        else:
            Image.fromarray(image_rgb).save(output_path)

    def _page_status(
        self,
        binary,
        markers_count: int,
        orientation_confidence: float,
        detections,
    ) -> tuple[str, bool, list[str]]:
        ink_density = float(binary.mean()) / 255.0
        suspicious_count = sum(1 for detection in detections if detection.suspicious)
        notes: list[str] = []

        if orientation_confidence < 0.12:
            notes.append("low-orientation-confidence")
        if suspicious_count:
            notes.append(f"{suspicious_count}-suspicious-detections")

        if markers_count > 0:
            if suspicious_count:
                return "markers_detected_needs_review", True, notes
            return "markers_detected", bool(notes), notes

        if ink_density >= 0.035:
            notes.append("likely-continuation-page")
            return "continuation_candidate", True, notes
        if ink_density <= 0.012:
            notes.append("sparse-page")
            return "sparse_or_blank", True, notes

        notes.append("no-markers-found")
        return "no_markers_detected", True, notes

    def run_pdf(self, pdf_path: Path) -> list[PageResult]:
        log_event(self._logger, "run_pdf_start", pdf_path=str(pdf_path), render_dpi=self.config.render_dpi)
        pages = render_pdf_pages(pdf_path, dpi=self.config.render_dpi)
        results = [self.run_page(page.document_name, page.page_index, page.image_bgr) for page in pages]
        log_event(self._logger, "run_pdf_complete", pdf_path=str(pdf_path), page_count=len(results))
        return results

    def run_page(self, document_name: str, page_index: int, image_bgr) -> PageResult:
        log_event(
            self._logger,
            "run_page_start",
            document_name=document_name,
            page_index=page_index,
            image_width=int(image_bgr.shape[1]),
            image_height=int(image_bgr.shape[0]),
        )
        (
            corrected_display,
            corrected_detection,
            binary,
            rotation_degrees,
            red_mask,
            orientation_confidence,
            orientation_scores,
        ) = preprocess_page(image_bgr, config=self.config)
        markers = detect_question_markers(
            binary=binary,
            image_bgr=corrected_detection,
            config=self.config,
            page_index=page_index,
        )
        detections = build_answer_regions(
            page_index=page_index,
            page_width=corrected_display.shape[1],
            page_height=corrected_display.shape[0],
            markers=markers,
        )
        page_status, needs_review, review_notes = self._page_status(
            binary=binary,
            markers_count=len(markers),
            orientation_confidence=orientation_confidence,
            detections=detections,
        )
        self._page_artifacts[(document_name, page_index)] = {
            "corrected_display": corrected_display,
            "corrected_detection": corrected_detection,
            "binary": binary,
            "rotation_degrees": rotation_degrees,
            "red_mask": red_mask,
            "orientation_confidence": orientation_confidence,
            "orientation_scores": orientation_scores,
        }
        result = PageResult(
            document_name=document_name,
            page_index=page_index,
            width=corrected_display.shape[1],
            height=corrected_display.shape[0],
            rotation_degrees=rotation_degrees,
            orientation_confidence=orientation_confidence,
            orientation_scores={int(rotation): float(score) for rotation, score in orientation_scores.items()},
            page_status=page_status,
            needs_review=needs_review,
            review_notes=review_notes,
            detections=detections,
        )
        log_event(
            self._logger,
            "run_page_complete",
            document_name=document_name,
            page_index=page_index,
            rotation_degrees=rotation_degrees,
            marker_count=len(markers),
            detection_count=len(detections),
        )
        return result

    def write_outputs(self, pdf_path: Path, results: list[PageResult]) -> None:
        log_event(
            self._logger,
            "write_outputs_start",
            pdf_path=str(pdf_path),
            output_dir=str(self.config.output_dir),
            result_count=len(results),
        )
        pages = render_pdf_pages(pdf_path, dpi=self.config.render_dpi)
        json_dir = self.config.output_dir / "json"
        viz_dir = self.config.output_dir / "visualizations"
        debug_dir = self.config.output_dir / "debug_crops"
        json_dir.mkdir(parents=True, exist_ok=True)
        viz_dir.mkdir(parents=True, exist_ok=True)
        if self.config.export_debug_crops:
            debug_dir.mkdir(parents=True, exist_ok=True)

        for page, result in zip(pages, results, strict=True):
            json_path = json_dir / f"{result.document_name}_page_{result.page_index + 1}.json"
            json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

            artifacts = self._page_artifacts.get((result.document_name, result.page_index))
            if artifacts is None:
                (
                    corrected_display,
                    corrected_detection,
                    binary,
                    rotation_degrees,
                    red_mask,
                    _orientation_confidence,
                    _orientation_scores,
                ) = preprocess_page(page.image_bgr, config=self.config)
            else:
                corrected_display = artifacts["corrected_display"]
                corrected_detection = artifacts["corrected_detection"]
                binary = artifacts["binary"]
                rotation_degrees = artifacts["rotation_degrees"]
                red_mask = artifacts["red_mask"]

            overlay = draw_overlay(corrected_display, result)
            image_path = viz_dir / f"{result.document_name}_page_{result.page_index + 1}.{self.config.visualization_format}"
            self._save_image(overlay, image_path)

            if self.config.export_debug_crops:
                page_stub = f"{result.document_name}_page_{result.page_index + 1}"
                export_debug_line_prefix_crops(
                    binary=binary,
                    image_bgr=corrected_detection,
                    config=self.config,
                    output_dir=debug_dir,
                    page_stub=page_stub,
                    rotation_degrees=rotation_degrees,
                    red_mask=red_mask,
                )

        self._page_artifacts.clear()
        log_event(self._logger, "write_outputs_complete", output_dir=str(self.config.output_dir))
