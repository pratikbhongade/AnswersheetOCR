from __future__ import annotations

import argparse
from pathlib import Path

from answer_sheet_detector.config import DetectorConfig
from answer_sheet_detector.pipeline import AnswerSheetPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run handwritten answer-sheet detection on a PDF.")
    parser.add_argument("--input", type=Path, required=True, help="Path to the input PDF file.")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Directory for JSON and overlays.")
    parser.add_argument(
        "--debug-crops",
        action="store_true",
        help="Export line-prefix OCR debug crops and metadata for each page.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = DetectorConfig(output_dir=args.output, export_debug_crops=args.debug_crops)
    pipeline = AnswerSheetPipeline(config=config)
    results = pipeline.run_pdf(args.input)
    pipeline.write_outputs(args.input, results)
    print(f"Processed {len(results)} pages from {args.input.name}")
    for result in results:
        print(f"Page {result.page_index + 1}: detected {len(result.detections)} answers")


if __name__ == "__main__":
    main()
