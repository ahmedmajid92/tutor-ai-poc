from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Iterable


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def image_bytes_to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def normalize_whitespace(text: str) -> str:
    # light cleanup for OCR text
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")).strip()


def get_cached_extraction(cache_dir: Path, image_bytes: bytes) -> str | None:
    """Return cached markdown extraction for image, or None if not cached."""
    key = sha1_bytes(image_bytes)
    cache_file = cache_dir / f"{key}.md"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    return None


def save_cached_extraction(cache_dir: Path, image_bytes: bytes, markdown: str) -> None:
    """Persist extracted markdown to disk cache keyed by SHA1."""
    key = sha1_bytes(image_bytes)
    cache_file = cache_dir / f"{key}.md"
    cache_file.write_text(markdown, encoding="utf-8")


def chunk_text(text: str, max_chars: int = 1400, overlap: int = 200) -> list[str]:
    """Simple character-based chunker with overlap. Works OK for Arabic text in a POC."""
    text = text.strip()
    if not text:
        return []
    if max_chars <= 0:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks
