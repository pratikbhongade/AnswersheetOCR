from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(slots=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def padded(self, pad: int, max_width: int, max_height: int) -> "BoundingBox":
        return BoundingBox(
            x1=max(0, self.x1 - pad),
            y1=max(0, self.y1 - pad),
            x2=min(max_width, self.x2 + pad),
            y2=min(max_height, self.y2 + pad),
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(slots=True)
class LabelDetection:
    question_number: int
    label_bbox: BoundingBox
    answer_bbox: BoundingBox
    confidence: float
    ocr_text: str
    page_index: int
    source: str = "ocr-regex"
    suspicious: bool = False
    suspicion_reasons: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["label_bbox"] = self.label_bbox.to_dict()
        payload["answer_bbox"] = self.answer_bbox.to_dict()
        return payload


@dataclass(slots=True)
class PageResult:
    document_name: str
    page_index: int
    width: int
    height: int
    detections: list[LabelDetection]
    rotation_degrees: int = 0
    orientation_confidence: float = 0.0
    orientation_scores: dict[int, float] | None = None
    page_status: str = "markers_detected"
    needs_review: bool = False
    review_notes: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_name": self.document_name,
            "page_index": self.page_index,
            "width": self.width,
            "height": self.height,
            "rotation_degrees": self.rotation_degrees,
            "orientation_confidence": self.orientation_confidence,
            "orientation_scores": self.orientation_scores or {},
            "page_status": self.page_status,
            "needs_review": self.needs_review,
            "review_notes": self.review_notes or [],
            "detections": [d.to_dict() for d in self.detections],
        }
