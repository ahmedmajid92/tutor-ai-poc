from __future__ import annotations

"""Optional: supervised fine-tuning workflow (SFT)

IMPORTANT:
- Fine-tuning is NOT required for curriculum grounding. Use RAG for knowledge.
- Fine-tuning is useful for: consistent Iraqi tutoring style, grading rubric behavior, structured exam format.
- Use only supported base models for fine-tuning (see OpenAI docs).
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from openai import OpenAI
from src.config import settings


def make_jsonl(input_path: Path, output_path: Path) -> None:
    """Convert a simple JSON list into JSONL for SFT.

    Expected input JSON format:
    [
      {"user": "...", "assistant": "..."},
      ...
    ]
    """
    data = json.loads(input_path.read_text(encoding="utf-8"))
    with output_path.open("w", encoding="utf-8") as f:
        for ex in data:
            user = ex["user"].strip()
            assistant = ex["assistant"].strip()
            row = {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def upload_and_finetune(train_jsonl: Path, base_model: str) -> None:
    client = OpenAI(api_key=settings.openai_api_key)

    uploaded = client.files.create(file=train_jsonl, purpose="fine-tune")
    print("Uploaded:", uploaded.id)

    job = client.fine_tuning.jobs.create(
        model=base_model,
        training_file=uploaded.id,
        method={"type": "supervised"},
    )
    print("Fine-tune job:", job.id)
    print("Status:", job.status)
    print("Poll status with:")
    print(f"  openai api fine_tuning.jobs.retrieve -i {job.id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", type=str, required=True, help="Path to JSON list of {user,assistant}")
    parser.add_argument("--out_jsonl", type=str, default="data/sft_train.jsonl", help="Output JSONL path")
    parser.add_argument("--base_model", type=str, default="gpt-4o-mini", help="Supported base model for SFT")
    parser.add_argument("--run", action="store_true", help="Actually create fine-tuning job after creating JSONL")
    args = parser.parse_args()

    inp = Path(args.input_json)
    outp = Path(args.out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)

    make_jsonl(inp, outp)
    print("Wrote:", outp)

    if args.run:
        upload_and_finetune(outp, args.base_model)


if __name__ == "__main__":
    main()
