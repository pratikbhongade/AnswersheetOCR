from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from answer_sheet_detector.schemas import BoundingBox


@dataclass(slots=True)
class EvalDetection:
    document_name: str
    page_index: int
    question_number: int
    answer_bbox: BoundingBox
    label_bbox: BoundingBox | None
    raw: dict[str, Any]


def _coerce_bbox(payload: dict[str, Any] | None) -> BoundingBox | None:
    if not payload:
        return None
    required = {"x1", "y1", "x2", "y2"}
    if not required.issubset(payload):
        return None
    return BoundingBox(
        x1=int(payload["x1"]),
        y1=int(payload["y1"]),
        x2=int(payload["x2"]),
        y2=int(payload["y2"]),
    )


def _normalize_pages(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [page for page in payload if isinstance(page, dict)]
    if isinstance(payload, dict):
        if isinstance(payload.get("pages"), list):
            return [page for page in payload["pages"] if isinstance(page, dict)]
        if "page_index" in payload and "detections" in payload:
            return [payload]
    raise ValueError("Unsupported results format. Expected a page object, a list of page objects, or {'pages': [...]} format.")


def load_detections(json_path: Path) -> list[EvalDetection]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    pages = _normalize_pages(payload)
    detections: list[EvalDetection] = []
    for page in pages:
        document_name = str(page.get("document_name", json_path.stem))
        page_index = int(page.get("page_index", 0))
        for detection in page.get("detections", []):
            if not isinstance(detection, dict):
                continue
            answer_bbox = _coerce_bbox(detection.get("answer_bbox"))
            if answer_bbox is None:
                continue
            question_number = detection.get("question_number")
            if question_number is None:
                continue
            detections.append(
                EvalDetection(
                    document_name=document_name,
                    page_index=page_index,
                    question_number=int(question_number),
                    answer_bbox=answer_bbox,
                    label_bbox=_coerce_bbox(detection.get("label_bbox")),
                    raw=detection,
                )
            )
    return detections


def bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    union_area = (a.width * a.height) + (b.width * b.height) - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def _detection_key(item: EvalDetection) -> tuple[str, int, int]:
    return (item.document_name, item.page_index, item.question_number)


def evaluate_results(
    predictions: list[EvalDetection],
    ground_truth: list[EvalDetection],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    pred_map = {_detection_key(item): item for item in predictions}
    gt_map = {_detection_key(item): item for item in ground_truth}
    all_keys = sorted(set(pred_map) | set(gt_map))

    tp = 0
    fp = 0
    fn = 0
    e2e_correct = 0
    matched_ious: list[float] = []
    gt_weighted_ious: list[float] = []
    per_question: list[dict[str, Any]] = []

    for key in all_keys:
        pred = pred_map.get(key)
        gt = gt_map.get(key)
        row: dict[str, Any] = {
            "document_name": key[0],
            "page_index": key[1],
            "question_number": key[2],
        }
        if pred and gt:
            iou = bbox_iou(pred.answer_bbox, gt.answer_bbox)
            matched_ious.append(iou)
            gt_weighted_ious.append(iou)
            tp += 1
            row["status"] = "matched"
            row["iou"] = iou
            row["end_to_end_correct"] = iou >= iou_threshold
            if iou >= iou_threshold:
                e2e_correct += 1
            else:
                row["error_type"] = "poor-localization"
        elif pred and not gt:
            fp += 1
            row["status"] = "false_positive"
            row["iou"] = 0.0
            row["end_to_end_correct"] = False
            row["error_type"] = "spurious-question"
            row["predicted_bbox"] = pred.answer_bbox.to_dict()
        elif gt and not pred:
            fn += 1
            gt_weighted_ious.append(0.0)
            row["status"] = "missed"
            row["iou"] = 0.0
            row["end_to_end_correct"] = False
            row["error_type"] = "missed-question"
            row["ground_truth_bbox"] = gt.answer_bbox.to_dict()
        per_question.append(row)

    gt_count = len(gt_map)
    pred_count = len(pred_map)
    precision = tp / pred_count if pred_count else 0.0
    recall = tp / gt_count if gt_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    end_to_end_accuracy = e2e_correct / gt_count if gt_count else 0.0

    error_counts: dict[str, int] = {}
    for row in per_question:
        error_type = row.get("error_type")
        if error_type:
            error_counts[error_type] = error_counts.get(error_type, 0) + 1

    review_rows = sorted(
        (
            row
            for row in per_question
            if row["status"] != "matched" or row.get("iou", 0.0) < 0.8
        ),
        key=lambda row: (row["page_index"], row["question_number"]),
    )

    return {
        "summary": {
            "ground_truth_questions": gt_count,
            "predicted_questions": pred_count,
            "true_positive_questions": tp,
            "false_positive_questions": fp,
            "false_negative_questions": fn,
            "question_detection_accuracy": recall,
            "question_detection_precision": precision,
            "question_detection_recall": recall,
            "question_detection_f1": f1,
            "mean_iou_matched": (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0,
            "mean_iou_ground_truth_weighted": (sum(gt_weighted_ious) / len(gt_weighted_ious)) if gt_weighted_ious else 0.0,
            "end_to_end_correct_questions": e2e_correct,
            "end_to_end_accuracy": end_to_end_accuracy,
            "iou_threshold": iou_threshold,
        },
        "error_counts": error_counts,
        "per_question": per_question,
        "review_subset": review_rows[:80],
    }


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_evaluation_markdown(
    evaluation: dict[str, Any],
    *,
    predictions_path: Path,
    ground_truth_path: Path,
) -> str:
    summary = evaluation["summary"]
    error_counts = evaluation["error_counts"]
    review_subset = evaluation["review_subset"]

    lines = [
        "# Evaluation Summary",
        "",
        f"- Predictions: `{predictions_path}`",
        f"- Ground truth: `{ground_truth_path}`",
        f"- IoU threshold for end-to-end correctness: `{summary['iou_threshold']:.2f}`",
        "",
        "## Metrics",
        "",
        f"- Question detection accuracy: `{_fmt_pct(summary['question_detection_accuracy'])}`",
        f"- Question detection precision: `{_fmt_pct(summary['question_detection_precision'])}`",
        f"- Question detection recall: `{_fmt_pct(summary['question_detection_recall'])}`",
        f"- Question detection F1: `{_fmt_pct(summary['question_detection_f1'])}`",
        f"- Mean IoU on matched questions: `{summary['mean_iou_matched']:.3f}`",
        f"- Mean IoU over all ground-truth questions: `{summary['mean_iou_ground_truth_weighted']:.3f}`",
        f"- End-to-end correctness: `{summary['end_to_end_correct_questions']}/{summary['ground_truth_questions']}` (`{_fmt_pct(summary['end_to_end_accuracy'])}`)",
        "",
        "## Error Breakdown",
        "",
    ]

    if error_counts:
        for key, value in sorted(error_counts.items()):
            lines.append(f"- {key}: `{value}`")
    else:
        lines.append("- No errors found.")

    lines.extend(["", "## Review Queue", ""])
    if not review_subset:
        lines.append("- No review items. All matched questions were strong.")
    else:
        for row in review_subset:
            status = row["status"]
            qn = row["question_number"]
            page = row["page_index"] + 1
            iou = row.get("iou", 0.0)
            lines.append(f"- Page {page}, Q{qn}: `{status}` (IoU `{iou:.3f}`)")

    return "\n".join(lines) + "\n"
