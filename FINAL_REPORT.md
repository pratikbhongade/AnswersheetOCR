# Final Report: Handwritten Answer Sheet Detector

## Problem

The task is to detect handwritten question markers on scanned answer sheets and convert them into answer regions. The pages may be rotated, slightly skewed, sparsely written, or marked by an evaluator, so the detector has to be tolerant of noisy real-world input.

## Method

The final system uses a document-processing pipeline built from OCR and geometric rules.

1. PDF pages are rendered as images.
2. Each page is auto-rotated to the most likely reading orientation.
3. The page is deskewed and red evaluator markings can be suppressed.
4. PaddleOCR is used to read the page and collect likely text tokens.
5. Tokens near the page margins are grouped into candidate marker lines.
6. TrOCR is used on focused prefix crops when page OCR is weak or incomplete.
7. Regex and position-based filters convert candidates into question numbers.
8. Each accepted marker is expanded into an answer region that continues until the next marker or the end of the page.

Tesseract is not used for the main page or crop OCR path. It is used only inside the orientation-scoring step during auto-rotation.

## Design Rationale

This approach was selected because it is easy to inspect, easy to tune, and works without collecting a training dataset. The intermediate outputs, such as debug crops, overlays, and OCR-derived candidates, make it possible to understand why the system succeeds or fails on a given page.

## Final Improvements

### Detection tuning

- Reduced cases where handwritten mathematics beginning with a number was mistaken for a question marker.
- Added stricter checks for very wide OCR spans and text that looks more like an equation than a marker.
- Replaced broad page-level suppression with local same-line competition so true markers on the same page are less likely to be removed.
- Added suspicious-detection flags and review reasons to the JSON output and app.

### Orientation handling

- Added orientation confidence based on the margin between the best and second-best rotation scores.
- Added margin-anchor scoring to help with sparse sideways pages.
- Limited sideways tie-breaking to genuinely ambiguous pages.

### Review support

- Added page status labels such as `continuation_candidate`, `sparse_or_blank`, and `markers_detected_needs_review`.
- Added review notes for low-orientation-confidence pages and suspicious detections.
- Updated overlays so suspicious detections are visually distinct.

### Evaluation support

- Added a standalone evaluation script for comparing predicted JSON against ground-truth JSON.
- Added summary outputs for detection accuracy, precision, recall, F1, mean IoU, end-to-end correctness, and per-question error analysis.

## Experiments and Observations

Several versions of the detector were tried during development.

- A simple OCR-and-regex baseline was easy to build, but it produced many false positives from handwritten mathematics.
- Restricting the search to page margins improved precision, but some real markers were missed when OCR merged them with the following expression.
- Adding crop OCR on line prefixes improved recovery on difficult pages.
- A page-wide strongest-marker filter improved some precision cases, but it removed valid detections elsewhere on the same page, so it was replaced with local conflict handling.
- Orientation improved once text cues were combined with structural and margin-based cues.

## Evaluation Metrics

The repository now includes an evaluation pipeline, but no ground-truth annotation file is present in this workspace. Because of that, final benchmark numbers should only be reported after running the evaluator with the actual ground-truth JSON.

Example command:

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
- end-to-end correctness at a chosen IoU threshold
- per-question review rows for misses, false positives, and weak localization

## Tradeoffs

- A heuristic pipeline is easier to debug than a trained detector, but it needs careful threshold tuning.
- Stricter filtering reduces false positives, but it can also lower recall on messy handwriting.
- Crop OCR improves difficult cases, but recovery detections should be reviewed more carefully.
- Continuation-page handling is useful, but it is still based on heuristics rather than full page understanding.

## Failure Cases

The main remaining weak points are:

- pages where an equation starts with a bare number near the margin
- continuation pages without a fresh visible marker
- very sparse pages with weak orientation cues
- diagram-heavy or multi-part layouts where a simple vertical answer span is too coarse
- handwriting where the marker is heavily merged into surrounding text

## Future Work

- Add cross-page sequence reasoning for continuation pages.
- Improve answer-region construction for diagrams and non-linear layouts.
- Replace some heuristic marker checks with a learned detection stage.
- Calibrate suspicious-detection rules using evaluated annotation data.
- Compare multiple OCR settings on a labelled validation set.

## Conclusion

The final system produces answer-region detections from scanned handwritten answer sheets using PaddleOCR, TrOCR, and geometric reasoning. It now includes the missing evaluation path, better review signals, and cleaner documentation for final submission.
