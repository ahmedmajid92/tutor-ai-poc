from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import fitz  # PyMuPDF
from tqdm import tqdm

from .config import SubjectConfig
from .openai_client import OpenAIClients
from .prompts import get_prompt
from .utils import ensure_dir, normalize_whitespace, sha1_bytes

# PyMuPDF renders at 72 DPI by default; we scale from a 200 DPI base.
PYMUPDF_BASE_DPI = 72
RENDER_BASE_DPI = 200


@dataclass
class OCRResult:
    page_number: int
    markdown: str
    page_image_path: Path
    md_path: Path


def render_pdf_pages(pdf_path: Path, *, dpi_scale: float = 2.0) -> Iterator[tuple[int, bytes]]:
    """Yield (1-based page_number, png_bytes) rendered from a PDF.

    *dpi_scale* is a multiplier on ``RENDER_BASE_DPI`` (200).
    Effective DPI = 200 × dpi_scale  (e.g. 2.0 → 400, 3.0 → 600).
    """
    effective_dpi = RENDER_BASE_DPI * dpi_scale
    zoom = effective_dpi / PYMUPDF_BASE_DPI
    doc = fitz.open(pdf_path)
    matrix = fitz.Matrix(zoom, zoom)
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pix.tobytes("png")
        yield (i + 1, png_bytes)
    doc.close()


def ocr_pdf_to_markdown(
    subject: SubjectConfig,
    clients: OpenAIClients,
    pdf_path: Path,
    *,
    start_page: int = 1,
    end_page: Optional[int] = None,
    force: bool = False,
) -> list[OCRResult]:
    """OCR a scanned PDF and write per-page markdown + page images."""
    subject.ensure_dirs()

    pages_dir = subject.pages_dir
    md_dir = subject.ocr_md_dir
    ensure_dir(pages_dir)
    ensure_dir(md_dir)

    ocr_prompt = get_prompt(subject.ocr_prompt_key)

    # Render once to know page count if end_page is None
    doc = fitz.open(pdf_path)
    total_pages = doc.page_count
    doc.close()

    if end_page is None or end_page > total_pages:
        end_page = total_pages

    results: list[OCRResult] = []
    for page_number, png_bytes in tqdm(
        render_pdf_pages(pdf_path, dpi_scale=subject.ocr_dpi_scale),
        total=total_pages,
        desc="Rendering + OCR",
    ):
        if page_number < start_page or page_number > end_page:
            continue

        image_path = pages_dir / f"page_{page_number:04d}.png"
        md_path = md_dir / f"page_{page_number:04d}.md"

        # Save page image
        if force or not image_path.exists():
            image_path.write_bytes(png_bytes)

        # Skip if already OCR'ed
        if md_path.exists() and not force:
            md = md_path.read_text(encoding="utf-8")
            results.append(OCRResult(page_number, md, image_path, md_path))
            continue

        # Call OCR model
        md = clients.ocr_image_to_markdown(png_bytes, ocr_prompt)
        md = normalize_whitespace(md)

        # Light guard: if model returned empty, write placeholder to avoid infinite retries
        if not md:
            md = f"\n\n> [OCR فشل] لم يتم استخراج نص من الصفحة {page_number}.\n\n"

        md_path.write_text(md, encoding="utf-8")
        results.append(OCRResult(page_number, md, image_path, md_path))

    # Build combined book.md
    combined = []
    combined.append(f"# {subject.book_title_ar} (مخرجات OCR)\n")
    combined.append(f"> المصدر: {pdf_path.name}\n")
    combined.append("\n---\n")
    for r in sorted(results, key=lambda x: x.page_number):
        combined.append(f"\n## صفحة {r.page_number}\n")
        combined.append(f"![](pages/page_{r.page_number:04d}.png)\n")
        combined.append("\n")
        combined.append(r.markdown)
        combined.append("\n\n---\n")

    (subject.processed_dir / "book.md").write_text("\n".join(combined), encoding="utf-8")

    # Manifest
    manifest = {
        "pdf": str(pdf_path),
        "effective_dpi": RENDER_BASE_DPI * subject.ocr_dpi_scale,
        "ocr_dpi_scale": subject.ocr_dpi_scale,
        "start_page": start_page,
        "end_page": end_page,
        "pages": [
            {
                "page": r.page_number,
                "image": str(r.page_image_path),
                "md": str(r.md_path),
            }
            for r in results
        ],
    }
    (subject.processed_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return results
