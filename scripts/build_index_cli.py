from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings, load_subjects
from src.openai_client import OpenAIClients
from src.rag_store import RagStore

_METADATA_FILENAME = "_metadata.json"


def _check_embed_model(chroma_dir: Path, current_model: str, force: bool) -> None:
    """Warn/abort if the embedding model changed since the last index build."""
    meta_path = chroma_dir / _METADATA_FILENAME
    if not meta_path.exists():
        return  # first build — nothing to check
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return

    stored_model = meta.get("embed_model", "")
    if stored_model and stored_model != current_model:
        if not force:
            print(
                f"ERROR: Embedding model changed ({stored_model} -> {current_model}).\n"
                f"You MUST rebuild the index from scratch.\n"
                f"Re-run with --force to delete and rebuild."
            )
            sys.exit(1)
        else:
            print(
                f"WARNING: Embedding model changed ({stored_model} -> {current_model}). "
                f"Rebuilding from scratch (--force)."
            )


def _save_metadata(chroma_dir: Path, embed_model: str) -> None:
    """Persist build metadata alongside the Chroma index."""
    meta_path = chroma_dir / _METADATA_FILENAME
    meta_path.write_text(
        json.dumps({"embed_model": embed_model}, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    subjects = load_subjects(settings.subjects_json_path)

    parser = argparse.ArgumentParser(description="Build/refresh hybrid index from OCR markdown.")
    parser.add_argument(
        "--subject", type=str, choices=list(subjects.keys()),
        default="biology", help="Subject to build index for (default: biology)",
    )
    parser.add_argument("--force", action="store_true", help="Delete and rebuild index from scratch")
    args = parser.parse_args()

    subject = subjects[args.subject]
    subject.ensure_dirs()

    # Check for embedding model mismatch before building
    _check_embed_model(subject.chroma_dir, settings.embed_model, args.force)

    clients = OpenAIClients.from_settings(settings)
    rag = RagStore(settings, subject, clients)
    rag.build_from_ocr(force_rebuild=args.force)

    # Save metadata for future mismatch detection
    _save_metadata(subject.chroma_dir, settings.embed_model)

    print(f"Index build complete. Subject: {subject.display_name_en}")
    print(f"Chroma dir: {subject.chroma_dir}")
    print(f"BM25 index: {subject.bm25_index_path}")
    print(f"Embed model: {settings.embed_model}")


if __name__ == "__main__":
    main()
