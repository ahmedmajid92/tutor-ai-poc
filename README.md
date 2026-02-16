# TutorAI POC — Curriculum-grounded Biology Tutor (6th grade, Scientific)

This is a **Python proof-of-concept** to test a curriculum-grounded tutor agent using:
- **OCR** (for scanned/image-based textbook PDFs)
- **RAG** (retrieve relevant textbook chunks with page citations)
- **Chat UI** (Streamlit) with **image upload** (student can attach a screenshot/photo, the system extracts text from it and answers)

## What this POC does
1. Render each PDF page into an image (PNG).
2. Run OCR with an OpenAI vision-capable model to produce **clean Arabic Markdown** per page.
3. Chunk + embed the OCR output and build a local **Chroma** vector index.
4. Provide a chat UI that answers in **Arabic (Iraqi dialect)** and cites textbook pages.

> Note: This is a POC. It produces a **text-based representation** of the book (Markdown with extracted text, tables, equations, and figure descriptions).
> Fully recreating a *layout-perfect* "new PDF with an invisible OCR text layer placed exactly over the original image" requires positional OCR (bounding boxes).
> If you need that later, use a hybrid pipeline (e.g., `ocrmypdf`/Document AI) and keep this LLM OCR as a quality booster.

---

## 1) Setup

### Prereqs
- Python 3.10+
- An OpenAI API key

### Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure env
Copy `.env.example` to `.env` and set your key:
```bash
cp .env.example .env
```

Put your scanned Biology PDF here:
`data/raw/biology_6_sci.pdf`

---

## 2) Run OCR (one-time)

```bash
python scripts/ocr_book_cli.py --pdf data/raw/biology_6_sci.pdf
```

Outputs:
- `data/processed/biology_6_sci/pages/page_0001.png` (page images)
- `data/processed/biology_6_sci/ocr_md/page_0001.md` (OCR markdown)
- `data/processed/biology_6_sci/book.md` (combined)

---

## 3) Build the RAG index (one-time or after OCR changes)

```bash
python scripts/build_index_cli.py
```

---

## 4) Run the chat UI

```bash
streamlit run app.py
```

---

## 5) Fine-tuning (optional)

This POC uses **RAG** for knowledge. Fine-tuning is optional and mostly useful for:
- consistent tutoring style in Iraqi Arabic
- grading rubric behavior
- structured exam generation format

See `scripts/finetune_sft.py` for a workflow.

---

## Recommended model routing

You can change models in `.env`:
- `OCR_MODEL`: vision + OCR (default: gpt-5.2)
- `CHAT_MODEL`: reasoning tutor (default: o3-mini)
- `EMBED_MODEL`: embeddings (default: text-embedding-3-small)

