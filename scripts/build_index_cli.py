from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings, load_subjects
from src.openai_client import OpenAIClients
from src.rag_store import RagStore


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

    clients = OpenAIClients.from_settings(settings)
    rag = RagStore(settings, subject, clients)
    rag.build_from_ocr(force_rebuild=args.force)

    print(f"Index build complete. Subject: {subject.display_name_en}")
    print(f"Chroma dir: {subject.chroma_dir}")
    print(f"BM25 index: {subject.bm25_index_path}")


if __name__ == "__main__":
    main()
