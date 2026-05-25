from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium


@dataclass(slots=True)
class RenderedPage:
    document_name: str
    page_index: int
    image_bgr: np.ndarray


def render_pdf_pages(pdf_path: Path, dpi: int) -> list[RenderedPage]:
    pdf = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    pages: list[RenderedPage] = []
    for page_index in range(len(pdf)):
        page = pdf[page_index]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        rgb = np.array(pil_image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        pages.append(
            RenderedPage(
                document_name=pdf_path.stem,
                page_index=page_index,
                image_bgr=bgr,
            )
        )
    return pages

