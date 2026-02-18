from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings, load_subjects
from src.openai_client import OpenAIClients
from src.ocr_book import ocr_pdf_to_markdown


def main() -> None:
    subjects = load_subjects(settings.subjects_json_path)

    parser = argparse.ArgumentParser(description="OCR a scanned PDF into Markdown pages.")
    parser.add_argument(
        "--subject", type=str, choices=list(subjects.keys()),
        default="biology", help="Subject to process (default: biology)",
    )
    parser.add_argument("--pdf", type=str, default=None, help="Override PDF path (default: from subjects.json)")
    parser.add_argument("--start", type=int, default=1, help="Start page (1-based)")
    parser.add_argument("--end", type=int, default=None, help="End page (inclusive)")
    parser.add_argument("--force", action="store_true", help="Force re-OCR even if outputs exist")
    args = parser.parse_args()

    subject = subjects[args.subject]
    subject.ensure_dirs()

    pdf_path = Path(args.pdf) if args.pdf else subject.raw_pdf
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    clients = OpenAIClients.from_settings(settings)
    ocr_pdf_to_markdown(
        subject,
        clients,
        pdf_path,
        start_page=args.start,
        end_page=args.end,
        force=args.force,
    )

    print(f"Done. Subject: {subject.display_name_en}")
    print(f"OCR outputs: {subject.processed_dir}")
    print(f"Combined book: {subject.processed_dir / 'book.md'}")


if __name__ == "__main__":
    main()
