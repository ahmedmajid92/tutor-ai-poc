from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings
from src.openai_client import OpenAIClients
from src.rag_store import RagStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/refresh Chroma index from OCR markdown.")
    parser.add_argument("--force", action="store_true", help="Delete and rebuild index from scratch")
    args = parser.parse_args()

    settings.ensure_dirs()
    clients = OpenAIClients.from_settings(settings)
    rag = RagStore(settings, clients)

    rag.build_from_ocr(force_rebuild=args.force)
    print("Index build complete.")
    print(f"Chroma dir: {settings.chroma_dir}")


if __name__ == "__main__":
    main()
