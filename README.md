# Handwritten Answer Sheet Detector

This project detects handwritten question markers such as `Q21`, `Ans 21`, and `21)` from scanned answer sheets and expands them into answer-region bounding boxes.

The focus is on scanned student papers that may be rotated, slightly skewed, sparsely written, or marked by an evaluator.

## What the system does

1. Renders PDF pages into images.
2. Auto-rotates each page to the most likely reading orientation.
3. Deskews the page and optionally suppresses red evaluator marks.
4. Runs PaddleOCR on the page to find likely marker lines near the page margin.
5. Runs TrOCR on focused prefix crops when page OCR is weak or sparse.
6. Parses question numbers with regex and geometry checks.
7. Builds answer regions that extend from each marker to the next marker or page end.
8. Exports JSON detections and visualization overlays.

## Current strengths

- Handles many mixed-quality handwritten pages without requiring a trained detector.
- Auto-rotation is improved, including many ambiguous sideways pages.
- Detection combines page OCR, crop OCR, margin heuristics, and exclusion zones to reduce false positives.
- The Streamlit app supports full-PDF review, single-page inspection, and per-page rotation overrides.
- Debug crops and logs make failure analysis straightforward.

## Remaining limitations

- Very sparse pages can still require manual rotation override.
- Detection assumes a mostly single-column answer flow.
- Extremely messy merged handwriting can still produce occasional false positives or missed markers.
- Answer regions are geometric, not semantic; diagrams or multi-part layouts may need downstream refinement.

## Project structure

```text
app/
  streamlit_app.py
src/answer_sheet_detector/
  cli.py
  config.py
  logging_utils.py
  ocr_engines.py
  pipeline.py
  schemas.py
  detect/label_detector.py
  io/pdf_loader.py
  preprocess/page_preprocessor.py
  regions/answer_region_builder.py
  viz/overlay.py
run_pipeline.py
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

The main detection pipeline uses PaddleOCR for page OCR and TrOCR for marker-crop OCR. Tesseract is used only for orientation scoring during auto-rotation. If Tesseract is installed in a different location on your machine, update `tesseract_cmd` in `src/answer_sheet_detector/config.py`. Model weights may populate the repo-local cache on first run.

## Run the CLI

```powershell
python run_pipeline.py --input "C:\path\to\Assignment.pdf" --output ".\outputs"
```

Outputs:

- `outputs/json/*.json`: page-level detection results
- `outputs/visualizations/*.{jpg,png}`: annotated overlays

To export debug crops and metadata for OCR tuning:

```powershell
python run_pipeline.py --input "C:\path\to\Assignment.pdf" --output ".\outputs" --debug-crops
```

Additional outputs:

- `outputs/debug_crops/*_prefix_*.jpg`
- `outputs/debug_crops/*_debug.json`
- optional red-mask debug images

## Evaluate against ground truth

Use the evaluation script to compare predicted JSON with a ground-truth JSON file in the same page-and-detections format.

```powershell
python evaluate_results.py `
  --predictions "C:\path\to\predictions.json" `
  --ground-truth "C:\path\to\ground_truth.json" `
  --output-json ".\outputs\evaluation_summary.json" `
  --output-report ".\outputs\evaluation_summary.md"
```

The evaluator reports:

- question detection accuracy
- question detection precision
- question detection recall
- question detection F1
- mean IoU on matched questions
- ground-truth-weighted mean IoU
- end-to-end correctness at a configurable IoU threshold
- per-question review rows for misses, poor localization, and false positives

## Run the demo UI

```powershell
streamlit run app/streamlit_app.py
```

Recommended review flow:

1. Open the PDF in `Full PDF` mode.
2. Run auto-rotation first.
3. Use the page review grid to spot suspicious pages.
4. Apply per-page overrides only where necessary.
5. Inspect the overlay and JSON for the selected page.

## Output format

Each page result includes:

- `document_name`
- `page_index`
- `width`, `height`
- `rotation_degrees`
- `orientation_confidence`
- `orientation_scores`
- `page_status`
- `needs_review`
- `review_notes`
- `detections[]`

Each detection includes:

- `question_number`
- `label_bbox`
- `answer_bbox`
- `confidence`
- `ocr_text`
- `page_index`
- `source`
- `suspicious`
- `suspicion_reasons`

## Implementation notes

- PaddleOCR is used for broad text discovery and exclusion-region finding.
- TrOCR acts as a recovery path when the handwritten marker is merged with nearby math or page OCR is unreliable.
- Candidate acceptance is gated by text structure, page position, and local competition with nearby candidates on the same line.
- Auto-rotation uses OCR quality, marker evidence, structural cues, and margin-anchor scoring. Tesseract is used only in this orientation-scoring stage.

## Submission note

This repository is organized for demonstration and evaluation. The main deliverable is the detector behavior, inspectable outputs, and reproducible JSON/overlay results on scanned answer-sheet PDFs.

For the written submission, see `FINAL_REPORT.md`.
