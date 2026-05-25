from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from answer_sheet_detector.evaluation import evaluate_results, load_detections, render_evaluation_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate predicted answer-region JSON against ground truth JSON.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predicted results JSON.")
    parser.add_argument("--ground-truth", type=Path, required=True, help="Path to ground-truth results JSON.")
    parser.add_argument("--output-json", type=Path, default=Path("outputs") / "evaluation_summary.json", help="Path for evaluation summary JSON.")
    parser.add_argument("--output-report", type=Path, default=Path("outputs") / "evaluation_summary.md", help="Path for evaluation markdown report.")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for end-to-end correctness.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    predictions = load_detections(args.predictions)
    ground_truth = load_detections(args.ground_truth)
    evaluation = evaluate_results(predictions, ground_truth, iou_threshold=args.iou_threshold)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    args.output_report.write_text(
        render_evaluation_markdown(
            evaluation,
            predictions_path=args.predictions,
            ground_truth_path=args.ground_truth,
        ),
        encoding="utf-8",
    )

    summary = evaluation["summary"]
    print(f"Question detection accuracy: {summary['question_detection_accuracy']:.3f}")
    print(f"Precision: {summary['question_detection_precision']:.3f}")
    print(f"Recall: {summary['question_detection_recall']:.3f}")
    print(f"F1: {summary['question_detection_f1']:.3f}")
    print(f"Mean IoU (matched): {summary['mean_iou_matched']:.3f}")
    print(f"End-to-end accuracy: {summary['end_to_end_accuracy']:.3f}")


if __name__ == "__main__":
    main()
