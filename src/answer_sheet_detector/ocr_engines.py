from __future__ import annotations

import logging
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from answer_sheet_detector.config import DetectorConfig
from answer_sheet_detector.schemas import BoundingBox


@dataclass(slots=True)
class OcrWord:
    text: str
    bbox: BoundingBox
    confidence: float


_PADDLE_OCR_INSTANCE: Any | None = None
_TROCR_PROCESSOR: Any | None = None
_TROCR_MODEL: Any | None = None
LOGGER = logging.getLogger(__name__)


def _prepare_paddle_env(config: DetectorConfig) -> None:
    model_root = config.model_cache_dir.resolve()
    paddlex_root = model_root / "paddlex"
    paddle_root = model_root / "paddle"
    hf_root = model_root / "huggingface"

    paddlex_root.mkdir(parents=True, exist_ok=True)
    paddle_root.mkdir(parents=True, exist_ok=True)
    hf_root.mkdir(parents=True, exist_ok=True)

    os.environ["PADDLE_PDX_CACHE_HOME"] = str(paddlex_root)
    os.environ["PADDLE_HOME"] = str(paddle_root)
    os.environ["HOME"] = str(model_root)
    os.environ["USERPROFILE"] = str(model_root)
    os.environ["XDG_CACHE_HOME"] = str(model_root / ".cache")
    os.environ["HF_HOME"] = str(hf_root)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_root / "transformers")
    os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(key, None)


def _install_langchain_compat_shim() -> None:
    try:
        from langchain_core.documents import Document
    except Exception:
        Document = None

    if Document is not None and "langchain.docstore.document" not in sys.modules:
        docstore_module = sys.modules.get("langchain.docstore")
        if docstore_module is None:
            docstore_module = types.ModuleType("langchain.docstore")
            sys.modules["langchain.docstore"] = docstore_module

        document_module = types.ModuleType("langchain.docstore.document")
        document_module.Document = Document
        sys.modules["langchain.docstore.document"] = document_module
        setattr(docstore_module, "document", document_module)

    if "langchain.text_splitter" not in sys.modules:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except Exception:
            return

        splitter_module = types.ModuleType("langchain.text_splitter")
        splitter_module.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
        sys.modules["langchain.text_splitter"] = splitter_module


def _get_paddle_ocr(config: DetectorConfig):
    global _PADDLE_OCR_INSTANCE
    if _PADDLE_OCR_INSTANCE is not None:
        return _PADDLE_OCR_INSTANCE

    _prepare_paddle_env(config)
    _install_langchain_compat_shim()
    from paddleocr import PaddleOCR

    _PADDLE_OCR_INSTANCE = PaddleOCR(
        lang=config.paddle_lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    return _PADDLE_OCR_INSTANCE


def _normalize_paddle_result(result: Any) -> list[OcrWord]:
    words: list[OcrWord] = []
    if result is None:
        return words

    candidates: list[Any]
    if isinstance(result, list):
        candidates = result
    else:
        candidates = [result]

    for item in candidates:
        if hasattr(item, "res"):
            item = item.res
        if isinstance(item, dict):
            rec_texts = item.get("rec_texts") or item.get("texts") or []
            rec_scores = item.get("rec_scores") or item.get("scores") or []
            rec_polys = item.get("rec_polys") or item.get("dt_polys") or item.get("polys") or []
            for idx, text in enumerate(rec_texts):
                if not text:
                    continue
                score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.5
                poly = rec_polys[idx] if idx < len(rec_polys) else None
                if poly is None:
                    continue
                pts = np.array(poly)
                x1 = int(np.min(pts[:, 0]))
                y1 = int(np.min(pts[:, 1]))
                x2 = int(np.max(pts[:, 0]))
                y2 = int(np.max(pts[:, 1]))
                words.append(OcrWord(text=str(text), bbox=BoundingBox(x1, y1, x2, y2), confidence=score))
    return words


def extract_page_words(image_bgr: np.ndarray, config: DetectorConfig) -> tuple[list[OcrWord], str]:
    backend = config.page_ocr_backend.lower()
    if backend not in {"auto", "paddle"}:
        raise ValueError(f"Unsupported page OCR backend without Tesseract fallback: {backend}")

    try:
        paddle = _get_paddle_ocr(config)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = paddle.predict(rgb)
        words = _normalize_paddle_result(result)
    except Exception as exc:
        # PaddleOCR occasionally throws shape-mismatch errors for some page batches.
        # Falling back to an empty token set keeps the pipeline alive so the
        # geometry-driven line-prefix OCR path can still detect markers.
        LOGGER.warning("Page-level PaddleOCR failed; continuing without page tokens: %s", exc)
        return [], "paddleocr-error"
    return words, "paddleocr"


def _get_trocr(config: DetectorConfig):
    global _TROCR_MODEL, _TROCR_PROCESSOR
    if _TROCR_MODEL is not None and _TROCR_PROCESSOR is not None:
        return _TROCR_PROCESSOR, _TROCR_MODEL

    _prepare_paddle_env(config)
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    cache_dir = (config.model_cache_dir / "trocr").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(config.trocr_model_name, cache_dir=str(cache_dir))
    _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(config.trocr_model_name, cache_dir=str(cache_dir))
    return _TROCR_PROCESSOR, _TROCR_MODEL


def recognize_crop_text(image_bgr: np.ndarray, config: DetectorConfig) -> tuple[str, float, str]:
    backend = config.crop_ocr_backend.lower()
    if backend not in {"auto", "trocr"}:
        raise ValueError(f"Unsupported crop OCR backend without Tesseract fallback: {backend}")

    processor, model = _get_trocr(config)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pixel_values = processor(images=rgb, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return text, (0.72 if text else 0.0), "trocr"
