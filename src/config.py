from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present
load_dotenv()


def _env(name: str, default: str | None = None) -> str:
    v = os.getenv(name, default)
    if v is None:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return v


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError as e:
        raise RuntimeError(f"Env var {name} must be float, got: {v}") from e


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError as e:
        raise RuntimeError(f"Env var {name} must be int, got: {v}") from e


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.lower() in ("true", "1", "yes")


@dataclass(frozen=True)
class Settings:
    # API
    openai_api_key: str = _env("OPENAI_API_KEY")

    # Models
    ocr_model: str = _env("OCR_MODEL", "gpt-5.2")
    chat_model: str = _env("CHAT_MODEL", "o3-mini")
    embed_model: str = _env("EMBED_MODEL", "text-embedding-3-small")
    vision_chat_model: str = _env("VISION_CHAT_MODEL", "")

    # OCR
    ocr_image_detail: str = _env("OCR_IMAGE_DETAIL", "high")  # low|high|auto
    ocr_dpi_scale: float = _env_float("OCR_DPI_SCALE", 2.0)

    # RAG
    chroma_dir: Path = Path(_env("CHROMA_DIR", "data/index/chroma_bio6sci"))
    collection_name: str = _env("COLLECTION_NAME", "biology_6_sci")
    top_k: int = _env_int("TOP_K", 6)
    max_context_chars: int = _env_int("MAX_CONTEXT_CHARS", 12000)

    # Paths
    raw_pdf_path: Path = Path(_env("RAW_PDF_PATH", "data/raw/biology_6_sci.pdf"))
    processed_dir: Path = Path(_env("PROCESSED_DIR", "data/processed/biology_6_sci"))

    # Features
    enable_charts: bool = _env_bool("ENABLE_CHARTS", True)
    image_cache_dir: Path = Path(
        _env("IMAGE_CACHE_DIR",
             str(Path(_env("PROCESSED_DIR", "data/processed/biology_6_sci")) / "image_cache"))
    )

    @property
    def effective_vision_model(self) -> str:
        """Return vision_chat_model if set, else fall back to ocr_model."""
        return self.vision_chat_model if self.vision_chat_model else self.ocr_model

    def ensure_dirs(self) -> None:
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        (self.processed_dir / "pages").mkdir(parents=True, exist_ok=True)
        (self.processed_dir / "ocr_md").mkdir(parents=True, exist_ok=True)
        self.image_cache_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
