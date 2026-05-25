from __future__ import annotations

from answer_sheet_detector.detect.label_detector import MarkerCandidate
from answer_sheet_detector.schemas import BoundingBox, LabelDetection


def build_answer_regions(
    page_index: int,
    page_width: int,
    page_height: int,
    markers: list[MarkerCandidate],
) -> list[LabelDetection]:
    if not markers:
        return []

    markers = sorted(markers, key=lambda item: item.label_bbox.y1)
    results: list[LabelDetection] = []
    for idx, marker in enumerate(markers):
        next_top = markers[idx + 1].label_bbox.y1 if idx + 1 < len(markers) else page_height
        top = marker.label_bbox.y1
        bottom = max(top + marker.label_bbox.height + 10, next_top - 8)
        answer_bbox = BoundingBox(
            x1=marker.label_bbox.x1,
            y1=top,
            x2=page_width,
            y2=min(page_height, bottom),
        )
        results.append(
            LabelDetection(
                question_number=marker.question_number,
                label_bbox=marker.label_bbox,
                answer_bbox=answer_bbox,
                confidence=marker.confidence,
                ocr_text=marker.ocr_text,
                page_index=page_index,
                suspicious=marker.suspicious,
                suspicion_reasons=marker.suspicion_reasons,
            )
        )
    return results
