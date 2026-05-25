from __future__ import annotations

import cv2

from answer_sheet_detector.schemas import PageResult


def draw_overlay(image_bgr: np.ndarray, page_result: PageResult) -> np.ndarray:
    canvas = image_bgr.copy()
    for detection in page_result.detections:
        lb = detection.label_bbox
        ab = detection.answer_bbox
        answer_color = (0, 200, 255) if not detection.suspicious else (0, 120, 255)
        label_color = (0, 255, 0) if not detection.suspicious else (0, 0, 255)
        cv2.rectangle(canvas, (ab.x1, ab.y1), (ab.x2, ab.y2), answer_color, 2)
        cv2.rectangle(canvas, (lb.x1, lb.y1), (lb.x2, lb.y2), label_color, 2)
        text = f"Q{detection.question_number} {detection.confidence:.2f}"
        if detection.suspicious:
            text += " REVIEW"
        cv2.putText(
            canvas,
            text,
            (lb.x1, max(20, lb.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 220),
            2,
            cv2.LINE_AA,
        )
    return canvas
