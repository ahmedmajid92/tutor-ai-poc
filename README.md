# TutorAI POC — Multi-Subject Curriculum-Grounded AI Tutor

A **Python proof-of-concept** for a curriculum-grounded AI tutoring system targeting Iraqi 6th-grade Scientific branch students. The system processes scanned textbook PDFs through OCR, builds a hybrid retrieval index, and provides an interactive chat interface where students can ask questions in Iraqi Arabic and get answers grounded in their actual textbooks — with page citations.

Currently supports **two subjects**:

| Subject | Arabic Name | Book |
|---------|------------|------|
| Biology | الاحياء | كتاب الاحياء — الصف السادس العلمي |
| Physics | الفيزياء | كتاب الفيزياء — الصف السادس العلمي |

Adding more subjects requires only a new entry in `subjects.json` and the corresponding prompts.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI (app.py)                 │
│  Subject selector │ Chat │ Image upload │ Rich rendering │
└──────────┬──────────────────────────────┬───────────────┘
           │                              │
     ┌─────▼─────┐                 ┌──────▼──────┐
     │ TutorAgent │                 │  render_rich │
     │ (agent.py) │                 │(rendering.py)│
     └─────┬──────┘                 └─────────────┘
           │
     ┌─────▼──────────────────────────────────────┐
     │  4-Stage RAG Pipeline (rag_store.py)        │
     │                                             │
     │  1. Query Expansion (query_expansion.py)    │
     │     Rule-based + LLM morphological variants │
     │                                             │
     │  2. Hybrid Retrieval                        │
     │     ┌────────┐ ┌────────┐                   │
     │     │ Chroma │ │  BM25  │                   │
     │     │ Vector │ │Keyword │                   │
     │     └────────┘ └────────┘                   │
     │     Per-query RRF Fusion                    │
     │                                             │
     │  3. LLM Reranker (reranker.py)              │
     │     Reorders candidates by relevance        │
     │                                             │
     │  4. Cross-page Neighbor Expansion           │
     │     Includes adjacent chunks for context    │
     └────────────────────────────────────────────┘
           │
     ┌─────▼──────────────────┐
     │  Self-Check Verifier    │
     │  (self_check.py)        │
     │  Validates answer       │
     │  against retrieved ctx  │
     └────────────────────────┘
           │
     ┌─────▼──────────────────┐
     │  Arabic NLP Utilities   │
     │  (arabic_utils.py)      │
     │  Normalize + Tokenize   │
     └────────────────────────┘
           │
     ┌─────▼──────────────────┐
     │  OpenAI Responses API   │
     │  (openai_client.py)     │
     │  OCR / Chat / Vision /  │
     │  Embeddings             │
     └────────────────────────┘
```

---

## How It Works: Step by Step

### Step 1: OCR — Converting Scanned PDFs to Markdown

The OCR pipeline (`src/ocr_book.py`) converts each page of a scanned textbook PDF into clean, structured Markdown:

1. **PDF Rendering**: Each page is rendered to a high-resolution PNG image using PyMuPDF (fitz). The DPI scale is configurable per subject — Biology uses `2.0` (400 DPI) while Physics uses `3.0` (600 DPI) for better equation recognition.

2. **Vision-Model OCR**: Each PNG is sent to an OpenAI vision-capable model (default: `gpt-5.2`) along with a subject-specific Arabic prompt that instructs the model to:
   - Extract all Arabic text preserving reading order
   - Convert headings to Markdown hierarchy (`# ## ###`)
   - Reproduce tables as Markdown tables
   - Write all equations in LaTeX (`$$...$$` for display, `$...$` for inline)
   - Extract figure/diagram labels and descriptions
   - Never hallucinate text not present in the image

3. **Caching**: Each page's Markdown is saved to `data/processed/<subject>/ocr_md/page_XXXX.md`. Re-running the CLI skips pages that are already processed (unless `--force` is used).

4. **Combined Output**: A single `book.md` file is generated combining all pages with page-number headers and embedded image references. A `manifest.json` tracks processing metadata.

**Physics-Specific OCR**: The Physics OCR prompt is stricter about LaTeX formatting — it enforces Greek letters (`\alpha`, `\Delta`, `\epsilon`...), vector notation (`\vec{F}`), unit formatting (`\mathrm{m/s^2}`), fractions (`\frac{}{}`), and subscripts/superscripts. This is critical for correct equation rendering.

### Step 2: Indexing — Building the Hybrid Retrieval Index

The indexing pipeline (`src/rag_store.py`) creates two complementary search indices from the OCR Markdown:

#### A) Vector Index (Chroma)

1. **Chunking**: Each page's Markdown is split into chunks of up to 1400 characters with 200-character overlap. This ensures semantic coherence within chunks while maintaining context across boundaries.

2. **Embedding**: Chunks are embedded using OpenAI's `text-embedding-3-small` model in batches of 64.

3. **Storage**: Embeddings are stored in a ChromaDB persistent collection with metadata (page number, chunk index, source tag).

4. **Search**: At query time, the user's question is embedded and compared against all chunks using cosine similarity.

#### B) BM25 Keyword Index (rank-bm25)

1. **Arabic Tokenization**: Each chunk is tokenized using the Arabic-aware tokenizer (`src/arabic_utils.py`) which normalizes text (removes diacritics, normalizes alef/yaa/taa-marbuta variants, converts Eastern Arabic-Indic digits) before extracting tokens via regex.

2. **Index Building**: A BM25Okapi index is built over all tokenized chunks. A version number tracks the tokenizer — when the tokenizer changes, the index is automatically flagged for rebuild.

3. **Persistence**: The tokenized corpus is saved as JSON at `data/index/bm25_<subject>.json` so it doesn't need to rebuild on every app restart.

4. **Search**: At query time, the user's question is tokenized and scored against all documents using BM25 term frequency-inverse document frequency scoring.

#### C) Hybrid Fusion (Reciprocal Rank Fusion)

At search time, both indices are queried and their results are merged using **Reciprocal Rank Fusion (RRF)**:

```
score(doc) = w_vector / (k + rank_vector) + w_bm25 / (k + rank_bm25)
```

- `w_vector = 0.7` (configurable via `HYBRID_VECTOR_WEIGHT`)
- `w_bm25 = 0.3`
- `k = 60` (RRF smoothing constant)
- Each retriever fetches `4 * top_k` candidates for better fusion quality
- RRF scores are computed **per-query-variant** (not on a concatenated list), so documents found by multiple query variants accumulate proper rank contributions
- Results are de-duplicated by document ID and the top candidates are passed to the reranker

**Why hybrid?** Vector search excels at semantic similarity (paraphrased questions, synonyms) while BM25 excels at exact term matching (specific equation symbols, technical terms, proper nouns). The combination provides more robust retrieval, especially for Physics where exact symbols like `C`, `Q`, `ΔV` matter.

### Step 3: Advanced Retrieval Pipeline

Beyond basic hybrid search, the system includes a 4-stage retrieval pipeline:

#### Stage 1: Multi-Query Expansion (`src/query_expansion.py`)

Each student question is expanded into multiple search variants:

- **Rule-based** (zero extra cost): Arabic normalization + stripping common Iraqi question words (شنو, شلون, ليش, etc.) to create keyword-focused variants.
- **LLM-based** (optional, enabled by `ENABLE_MULTI_QUERY`): An LLM generates 2–4 morphological variants of the query. This is critical for Arabic where clitic prefixes (لـ, بـ, الـ) cause BM25 token mismatch — e.g., `للسويداء` won't match `السويداء` without expansion. Results are cached by SHA1 hash to avoid repeated API calls.

#### Stage 2: Batched Retrieval

All query variants are embedded in a **single batched API call** (instead of N sequential calls), then each embedding is used for Chroma vector search. BM25 searches run in-memory with negligible cost. Results from all variants feed into the per-query RRF fusion.

#### Stage 3: LLM Reranker (`src/reranker.py`)

When enabled (`ENABLE_LLM_RERANK`), the top `RERANK_TOP_N` (default: 24) candidates from RRF fusion are sent to an LLM that reorders them by semantic relevance to the original question. This catches cases where RRF scores don't perfectly reflect relevance. Results are cached by query + document IDs.

#### Stage 4: Cross-Page Neighbor Expansion

Each selected chunk is expanded to include its adjacent chunks (chunk ± 1) for richer context. **This works across page boundaries** — if chunk 0 of page 114 is selected, the system also retrieves the last chunk of page 113, ensuring continuous textbook content isn't split by page breaks.

### Step 4: Chat — Interactive Q&A with the Tutor Agent

The TutorAgent (`src/agent.py`) orchestrates the full question-answering pipeline:

1. **Greeting Detection**: Simple greetings (سلام, هلو, hello, etc.) are detected and handled without RAG retrieval — the tutor responds naturally like a teacher instead of dumping academic content.

2. **Image Processing**: If the student uploads images (photos of homework, textbook pages, equations), each image is:
   - Checked against a SHA1-keyed disk cache to avoid re-processing
   - OCR'd using the shared `USER_IMAGE_PROMPT_AR` prompt
   - The extracted Markdown is used for both RAG retrieval and the final prompt

3. **Multi-Question Splitting**: When an uploaded image contains multiple numbered questions (e.g., س1, س2, ..., س6), the system:
   - Splits them into individual questions
   - Searches RAG **in parallel** for each question using `ThreadPoolExecutor`
   - Merges and deduplicates results, ensuring every question gets dedicated retrieval coverage
   - Automatically increases context size and output token limits for multi-question responses

4. **RAG Retrieval**: The 4-stage hybrid search pipeline returns the most relevant textbook chunks with page numbers and relevance scores.

5. **Multimodal Page Image RAG** (optional): When enabled, the system attaches actual page PNG images from the retrieved pages to the LLM prompt, giving the model visual context alongside the text chunks.

6. **Context Assembly**: Retrieved chunks are formatted with page headers (`--- [صفحة X] ---`) and capped at `MAX_CONTEXT_CHARS` (default: 12,000 characters; auto-increased to 18,000 for multi-question inputs).

7. **Prompt Construction**: The agent builds a message sequence:
   - **Developer message**: Subject-specific tutor prompt (Iraqi Arabic, step-by-step, page citations mandatory)
   - **Chat history**: Last 6 messages for conversational context
   - **User message**: Book excerpts + student question + extracted image text

8. **Model Routing**:
   - **With images**: Uses the vision chat model for multimodal understanding
   - **Text only**: Uses the standard chat model (default: `o3-mini`)

9. **Self-Check Verification** (optional): When enabled (`ENABLE_SELF_CHECK`), the generated answer is verified against the retrieved context by an LLM. If unsupported claims are detected, the answer is revised with feedback before being shown to the student.

10. **Post-Processing**: The response is cleaned through a pipeline:
    - Normalize whitespace
    - Convert HTML tags to Markdown (`<em>` to `*...*`, etc.)
    - Normalize LaTeX delimiters (`\(...\)` to `$...$`, `\[...\]` to `$$...$$`)

### Step 5: Rendering — Rich Display in the UI

The rendering module (`src/rendering.py`) handles the display of tutor responses:

1. **ChartJSON Extraction**: If the response contains ` ```chartjson``` ` blocks, they are parsed and rendered as matplotlib bar/line charts.

2. **LaTeX Parsing**: The text is split into alternating Markdown and LaTeX segments. Display math (`$$...$$`) is rendered using `st.latex()` for proper equation display.

3. **Markdown Rendering**: Non-LaTeX segments are rendered as standard Markdown with `st.markdown()`.

4. **RTL Support**: CSS injection ensures Arabic text flows right-to-left while LaTeX equations and code blocks remain left-to-right.

---

## Installation

### Prerequisites

- Python 3.10+ (3.11 recommended)
- An OpenAI API key with access to vision-capable models
- ~2 GB disk space for processed book data and indices

### Option A: Conda (Recommended)

```bash
# Create the environment from the YAML file
conda env create -f environment.yml

# Activate
conda activate tutorai_poc
```

### Option B: Python venv

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Option C: Docker

```bash
# Build the image
docker build -t tutorai-poc .

# Run (pass your API key)
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-your-key tutorai-poc
```

### Configure Environment Variables

```bash
# Copy the example env file
cp .env.example .env
```

Edit `.env` and set your OpenAI API key:

```env
OPENAI_API_KEY=sk-your-key-here
```

All other settings have sensible defaults. See `.env.example` for the full list of configurable options.

---

## Usage

### 1. Place Your PDF Textbooks

```
data/raw/biology_6_sci.pdf     # Biology textbook
data/raw/physics_6_sci.pdf     # Physics textbook
```

### 2. Run OCR (One-Time Per Subject)

This step converts scanned PDF pages into structured Markdown. It calls the OpenAI vision model for each page, so it costs API credits.

```bash
# OCR the Biology textbook (all pages)
python scripts/ocr_book_cli.py --subject biology

# OCR the Physics textbook (all pages)
python scripts/ocr_book_cli.py --subject physics

# OCR a specific page range (useful for testing)
python scripts/ocr_book_cli.py --subject physics --start 1 --end 30

# Force re-OCR pages that are already processed
python scripts/ocr_book_cli.py --subject biology --start 10 --end 20 --force

# Use a custom PDF path
python scripts/ocr_book_cli.py --subject biology --pdf /path/to/custom.pdf
```

**Outputs** (per subject):

| Path | Description |
|------|-------------|
| `data/processed/<subject>/pages/page_XXXX.png` | Rendered page images |
| `data/processed/<subject>/ocr_md/page_XXXX.md` | Per-page OCR Markdown |
| `data/processed/<subject>/book.md` | Combined book Markdown |
| `data/processed/<subject>/manifest.json` | Processing metadata |

**Tips**:
- OCR is **cached** — re-running skips pages that already have `.md` files (unless `--force`)
- Start with a small page range to verify quality before processing the full book
- Physics uses DPI scale 3.0 (vs Biology's 2.0) for better equation recognition

### 3. Build the RAG Index (One-Time or After OCR Changes)

This step chunks the OCR Markdown, computes embeddings, and builds both the vector (Chroma) and keyword (BM25) indices.

```bash
# Build Biology index
python scripts/build_index_cli.py --subject biology

# Build Physics index
python scripts/build_index_cli.py --subject physics

# Force rebuild (deletes existing index first)
python scripts/build_index_cli.py --subject physics --force
```

**Outputs** (per subject):

| Path | Description |
|------|-------------|
| `data/index/chroma_<id>/` | ChromaDB vector database |
| `data/index/bm25_<id>.json` | BM25 keyword index (JSON) |

### 4. Run the Chat UI

```bash
streamlit run app.py
```

The UI provides:
- **Subject selector** in the sidebar (switch between Biology and Physics)
- **Image uploader** in the sidebar (attach photos of homework, equations, textbook pages)
- **Chat input** pinned at the bottom (ask questions in Arabic)
- **Rich responses** with LaTeX equations, Markdown formatting, page citations, and optional charts
- **Sources expander** showing which textbook pages were referenced with thumbnail previews
- **Separate chat histories** per subject (switching subjects preserves each conversation)

---

## Configuration Reference

### Environment Variables (`.env`)

#### Core Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `OCR_MODEL` | `gpt-5.2` | Vision model for OCR extraction |
| `CHAT_MODEL` | `o3-mini` | Text model for tutor responses |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model for vector search |
| `VISION_CHAT_MODEL` | *(empty)* | Vision model for image-attached queries (falls back to `OCR_MODEL`) |
| `OCR_IMAGE_DETAIL` | `high` | Image detail level for OCR (`low`, `high`, `auto`) |
| `SUBJECTS_JSON` | `subjects.json` | Path to the subject registry file |
| `ENABLE_CHARTS` | `true` | Enable chartjson rendering in responses |

#### Retrieval Tuning

| Variable | Default | Description |
|----------|---------|-------------|
| `TOP_K` | `6` | Number of RAG results to retrieve per query |
| `MAX_CONTEXT_CHARS` | `12000` | Maximum characters of book context in the prompt |
| `HYBRID_VECTOR_WEIGHT` | `0.7` | Weight for vector search in RRF fusion (BM25 gets `1 - this`) |
| `RERANK_TOP_N` | `24` | Number of RRF candidates passed to the LLM reranker |

#### Feature Flags

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_MULTI_QUERY` | `true` | Enable multi-query expansion (rule-based + LLM morphological variants) |
| `ENABLE_LLM_RERANK` | `true` | Enable LLM-based reranking of search results |
| `ENABLE_SELF_CHECK` | `true` | Verify answers against context and retry if unsupported claims detected |
| `ENABLE_PAGE_IMAGE_RAG` | `false` | Attach book page PNGs to the LLM prompt for visual context (expensive) |
| `MAX_RAG_IMAGES` | `3` | Maximum page images to attach when multimodal RAG is enabled |

### Subject Registry (`subjects.json`)

Each subject entry contains:

```json
{
  "key": "physics",
  "display_name_ar": "الفيزياء",
  "display_name_en": "Physics",
  "grade_ar": "السادس العلمي",
  "raw_pdf": "data/raw/physics_6_sci.pdf",
  "processed_dir": "data/processed/physics_6_sci",
  "chroma_dir": "data/index/chroma_phy6sci",
  "bm25_index_path": "data/index/bm25_phy6sci.json",
  "collection_name": "physics_6_sci",
  "ocr_dpi_scale": 3.0,
  "book_title_ar": "كتاب الفيزياء — الصف السادس العلمي",
  "source_tag": "physics_6_sci_textbook",
  "ocr_prompt_key": "OCR_PHYSICS",
  "tutor_prompt_key": "TUTOR_PHYSICS"
}
```

To add a new subject: add a new entry here, create the corresponding OCR and tutor prompts in `src/prompts.py`, and register them in `PROMPT_REGISTRY`.

---

## Project Structure

```
tutorai_poc/
├── .env                          # API keys and settings (git-ignored)
├── .env.example                  # Template for .env
├── subjects.json                 # Subject registry (Biology, Physics)
├── requirements.txt              # pip dependencies
├── environment.yml               # Conda environment specification
├── Dockerfile                    # Docker container definition
├── app.py                        # Streamlit web UI
│
├── src/
│   ├── __init__.py
│   ├── config.py                 # Settings + SubjectConfig dataclasses
│   ├── prompts.py                # Arabic system prompts (OCR + tutor per subject)
│   ├── openai_client.py          # OpenAI Responses API wrapper
│   ├── ocr_book.py               # PDF → PNG → Markdown OCR pipeline
│   ├── rag_store.py              # Hybrid RAG (Chroma vector + BM25 keyword + RRF)
│   ├── arabic_utils.py           # Arabic text normalization and tokenization
│   ├── query_expansion.py        # Multi-query expansion (rule-based + LLM)
│   ├── reranker.py               # LLM-based passage reranking with caching
│   ├── self_check.py             # Answer verification against retrieved context
│   ├── agent.py                  # TutorAgent orchestrator
│   ├── rendering.py              # Streamlit rich rendering (LaTeX + charts)
│   └── utils.py                  # Utility functions (caching, chunking, cleanup)
│
├── scripts/
│   ├── ocr_book_cli.py           # CLI: OCR a textbook PDF
│   └── build_index_cli.py        # CLI: Build RAG index from OCR output
│
└── data/
    ├── raw/                      # Source PDFs (place your textbooks here)
    │   ├── biology_6_sci.pdf
    │   └── physics_6_sci.pdf
    │
    ├── processed/                # OCR outputs (auto-generated)
    │   ├── biology_6_sci/
    │   │   ├── pages/            # Rendered PNG images per page
    │   │   ├── ocr_md/           # Extracted Markdown per page
    │   │   ├── image_cache/      # SHA1-keyed cache for student image OCR
    │   │   ├── query_cache/      # Cached LLM query expansion results
    │   │   ├── rerank_cache/     # Cached LLM reranker results
    │   │   ├── book.md           # Combined book Markdown
    │   │   └── manifest.json     # Processing metadata
    │   └── physics_6_sci/
    │       └── (same structure)
    │
    └── index/                    # Search indices (auto-generated)
        ├── chroma_bio6sci/       # ChromaDB vector database (Biology)
        ├── chroma_phy6sci/       # ChromaDB vector database (Physics)
        ├── bm25_bio6sci.json     # BM25 keyword index (Biology)
        └── bm25_phy6sci.json     # BM25 keyword index (Physics)
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `openai` | >=1.40.0 | OpenAI Responses API (OCR, chat, vision, embeddings) |
| `python-dotenv` | >=1.0.1 | Load environment variables from `.env` |
| `streamlit` | >=1.36.0 | Web UI framework |
| `pymupdf` (fitz) | >=1.24.0 | PDF page rendering to PNG |
| `pillow` | >=10.0.0 | Image processing |
| `chromadb` | >=0.5.0 | Vector database for semantic search |
| `rank-bm25` | >=0.2.2 | BM25 keyword search algorithm |
| `numpy` | >=1.26.0 | Numerical operations |
| `tqdm` | >=4.66.0 | Progress bars for CLI scripts |
| `pydantic` | >=2.7.0 | Data validation |
| `matplotlib` | >=3.8.0 | Chart rendering for chartjson blocks |

---

## Validation Checklist

After setup, verify the system works with these tests:

### Biology

1. Ask: **"شنو الميتوكوندريا؟"** — Should define mitochondria and cite the page where it appears
2. Ask: **"قارن بين الخلية النباتية والحيوانية"** — Should produce a comparison table with page citations
3. Ask: **"عدد المجموعة الكروسومية للسويداء"** — Should answer 3n (ثلاثية) and cite pages 113–114

### Physics

1. Ask: **"شنو معنى المتسعة؟"** — Should define capacitance and cite the relevant page
2. Ask: **"اكتبلي قانون السعة C"** — Should output LaTeX like `$$C = \frac{Q}{\Delta V}$$` with page citation
3. Upload an image with a physics problem — Should OCR the image, solve step-by-step with the relevant law, show units, and cite book pages
4. Upload a page with multiple questions — Should answer all questions with correct retrieval for each

### General

- Say **"سلام"** or **"هلو"** — Should respond with a brief teacher-like greeting, not academic content
- Switch between subjects — Chat histories should be separate
- Upload multiple images — All should be processed and shown as attachments

---

## Recommended Model Routing

Configure in `.env`:

| Role | Env Variable | Recommended | Notes |
|------|-------------|-------------|-------|
| OCR | `OCR_MODEL` | `gpt-5.2` | Needs vision capability |
| Tutor chat | `CHAT_MODEL` | `o3-mini` | Reasoning model for step-by-step explanations |
| Embeddings | `EMBED_MODEL` | `text-embedding-3-small` | Cost-effective for Arabic text |
| Vision chat | `VISION_CHAT_MODEL` | *(empty)* | Falls back to `OCR_MODEL`; set separately if you want a different model for image-attached queries |
| Query expansion | — | `gpt-5-mini` | Hardcoded; generates morphological query variants |
| Reranker | — | `gpt-5-mini` | Hardcoded; reorders candidate passages by relevance |

---

## Notes

- This is a **proof of concept**. It produces a text-based Markdown representation of the book, not a layout-perfect PDF with OCR overlay.
- OCR via LLM vision models **costs API credits**. Start with small page ranges to verify quality.
- The BM25 keyword index is optional — if the JSON file doesn't exist, search gracefully falls back to vector-only mode.
- All prompts and tutor responses are in **Iraqi Arabic dialect** with formal terms in parentheses when needed.
- LLM query expansion and reranker results are **cached to disk** — repeated queries incur zero additional API cost.
- The Arabic tokenizer handles orthographic normalization (diacritics, alef variants, taa-marbuta, Eastern Arabic digits) to improve keyword matching.
