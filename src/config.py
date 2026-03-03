from __future__ import annotations

import json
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


# ---------------------------------------------------------------------------
# SubjectConfig — per-subject settings loaded from subjects.json
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubjectConfig:
    key: str
    display_name_ar: str
    display_name_en: str
    grade_ar: str
    raw_pdf: Path
    processed_dir: Path
    chroma_dir: Path
    bm25_index_path: Path
    collection_name: str
    ocr_dpi_scale: float
    book_title_ar: str
    source_tag: str
    ocr_prompt_key: str
    tutor_prompt_key: str

    @property
    def pages_dir(self) -> Path:
        return self.processed_dir / "pages"

    @property
    def ocr_md_dir(self) -> Path:
        return self.processed_dir / "ocr_md"

    @property
    def image_cache_dir(self) -> Path:
        return self.processed_dir / "image_cache"

    def ensure_dirs(self) -> None:
        for d in [self.processed_dir, self.pages_dir, self.ocr_md_dir,
                  self.image_cache_dir, self.chroma_dir]:
            d.mkdir(parents=True, exist_ok=True)


def load_subjects(path: Path) -> dict[str, SubjectConfig]:
    """Load subject registry from JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Subject config not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, SubjectConfig] = {}
    for key, cfg in raw.items():
        result[key] = SubjectConfig(
            key=cfg["key"],
            display_name_ar=cfg["display_name_ar"],
            display_name_en=cfg["display_name_en"],
            grade_ar=cfg["grade_ar"],
            raw_pdf=Path(cfg["raw_pdf"]),
            processed_dir=Path(cfg["processed_dir"]),
            chroma_dir=Path(cfg["chroma_dir"]),
            bm25_index_path=Path(cfg["bm25_index_path"]),
            collection_name=cfg["collection_name"],
            ocr_dpi_scale=cfg.get("ocr_dpi_scale", 2.0),
            book_title_ar=cfg["book_title_ar"],
            source_tag=cfg["source_tag"],
            ocr_prompt_key=cfg["ocr_prompt_key"],
            tutor_prompt_key=cfg["tutor_prompt_key"],
        )
    return result


# ---------------------------------------------------------------------------
# Settings — global settings from .env (API keys, models, feature flags)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    # API
    openai_api_key: str = _env("OPENAI_API_KEY")

    # Models
    ocr_model: str = _env("OCR_MODEL", "gpt-5.2")
    chat_model: str = _env("CHAT_MODEL", "o3")
    embed_model: str = _env("EMBED_MODEL", "text-embedding-3-large")
    vision_chat_model: str = _env("VISION_CHAT_MODEL", "o3")

    # OCR
    ocr_image_detail: str = _env("OCR_IMAGE_DETAIL", "high")  # low|high|auto

    # RAG
    top_k: int = _env_int("TOP_K", 6)
    max_context_chars: int = _env_int("MAX_CONTEXT_CHARS", 12000)
    hybrid_vector_weight: float = _env_float("HYBRID_VECTOR_WEIGHT", 0.7)

    # Subject registry
    subjects_json_path: Path = Path(_env("SUBJECTS_JSON", "subjects.json"))

    # Features
    enable_charts: bool = _env_bool("ENABLE_CHARTS", True)

    # Retrieval feature flags
    enable_multi_query: bool = _env_bool("ENABLE_MULTI_QUERY", True)
    enable_llm_rerank: bool = _env_bool("ENABLE_LLM_RERANK", False)
    enable_page_image_rag: bool = _env_bool("ENABLE_PAGE_IMAGE_RAG", False)
    enable_self_check: bool = _env_bool("ENABLE_SELF_CHECK", False)

    # Retrieval tuning
    rerank_top_n: int = _env_int("RERANK_TOP_N", 24)
    max_rag_images: int = _env_int("MAX_RAG_IMAGES", 3)

    @property
    def effective_vision_model(self) -> str:
        """Return vision_chat_model if set, else fall back to ocr_model."""
        return self.vision_chat_model if self.vision_chat_model else self.ocr_model


settings = Settings()
subjects = load_subjects(settings.subjects_json_path)
