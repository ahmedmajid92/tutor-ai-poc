from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings
from src.openai_client import OpenAIClients
from src.ocr_book import ocr_pdf_to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR a scanned Biology PDF into Markdown pages.")
    parser.add_argument("--pdf", type=str, default=str(settings.raw_pdf_path), help="Path to the PDF file")
    parser.add_argument("--start", type=int, default=1, help="Start page (1-based)")
    parser.add_argument("--end", type=int, default=None, help="End page (inclusive)")
    parser.add_argument("--force", action="store_true", help="Force re-OCR even if outputs exist")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    settings.ensure_dirs()
    clients = OpenAIClients.from_settings(settings)
    ocr_pdf_to_markdown(
        settings,
        clients,
        pdf_path,
        start_page=args.start,
        end_page=args.end,
        force=args.force,
    )

    print("Done.")
    print(f"OCR outputs: {settings.processed_dir}")
    print(f"Combined book: {settings.processed_dir / 'book.md'}")


if __name__ == "__main__":
    main()
