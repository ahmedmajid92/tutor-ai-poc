# TutorAI — Comprehensive System Architecture & Build Guide

This document provides a complete, technology-agnostic blueprint for building a multi-subject AI tutoring system grounded in real textbooks. It is based on the working TutorAI POC and generalizes every component so that developers can replicate or extend the system using any programming language, framework, or cloud provider.

---

## Table of Contents

1. [System Overview & Architecture](#1-system-overview--architecture)
2. [Dashboard — Agent Creation](#2-dashboard--agent-creation)
3. [General Prompt Templates (Ready for OpenAI Platform)](#3-general-prompt-templates-ready-for-openai-platform)
4. [Pipeline — Step 1: OCR (PDF to Markdown)](#4-pipeline--step-1-ocr-pdf-to-markdown)
5. [Pipeline — Step 2: Indexing (Chunking + Dual Index)](#5-pipeline--step-2-indexing-chunking--dual-index)
6. [Hybrid Fusion — Reciprocal Rank Fusion (RRF)](#6-hybrid-fusion--reciprocal-rank-fusion-rrf)
7. [Vector Store: Local vs OpenAI](#7-vector-store-local-vs-openai)
8. [Post-Processing Pipeline](#8-post-processing-pipeline)
9. [Chat UI Design](#9-chat-ui-design)
10. [Multi-Model Orchestration](#10-multi-model-orchestration)

---

## 1. System Overview & Architecture

### High-Level Flow

```
┌──────────────────────────────────────────────────────────────────────┐
│                         DASHBOARD (Admin)                            │
│  Create Agent → Set Subject, Grade, Upload Book, Configure Prompts   │
└──────────────┬───────────────────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    OFFLINE PROCESSING PIPELINE                        │
│                                                                      │
│  ┌─────────────┐     ┌──────────────────┐     ┌──────────────────┐  │
│  │ Step 1: OCR │────▶│ Step 2: Indexing  │────▶│ Ready for Chat   │  │
│  │ PDF → PNG → │     │ Chunk → Embed →  │     │ Vector + BM25    │  │
│  │  Markdown   │     │ ChromaDB + BM25  │     │ indices stored   │  │
│  └─────────────┘     └──────────────────┘     └──────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      CHAT INTERFACE (Student)                        │
│                                                                      │
│  ┌──────────┐   ┌──────────────┐   ┌────────────┐   ┌───────────┐  │
│  │ Student  │──▶│ Attachment   │──▶│ Hybrid RAG │──▶│ LLM Chat  │  │
│  │ Question │   │ Processing   │   │ Search     │   │ + Routing  │  │
│  │ + Files  │   │ (OCR/Extract)│   │ (RRF)      │   │           │  │
│  └──────────┘   └──────────────┘   └────────────┘   └─────┬─────┘  │
│                                                            │        │
│  ┌──────────────────────────────────────────────────────────▼─────┐  │
│  │              Post-Processing & Rich Rendering                  │  │
│  │        Normalize LaTeX → Strip HTML → Render Charts            │  │
│  └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

### Component Breakdown

| Component | Role | OpenAI Model Used |
|-----------|------|-------------------|
| **OCR Engine** | Convert scanned PDF pages to structured Markdown | `gpt-5.2` (vision-capable) |
| **Embedding Engine** | Convert text chunks to vector representations | `text-embedding-3-small` |
| **Vector Store** | Semantic similarity search | ChromaDB (local) or OpenAI Vector Store |
| **Keyword Index** | Exact term matching search | BM25Okapi (rank-bm25 library) |
| **Hybrid Fusion** | Merge vector + keyword results via RRF | N/A (algorithmic) |
| **Chat Model (text)** | Generate tutor responses for text-only questions | `o3-mini` (reasoning model) |
| **Chat Model (vision)** | Generate responses when images are attached | `gpt-5.2` (vision-capable) |
| **Rendering Engine** | Display LaTeX equations, charts, RTL Markdown | Client-side (Streamlit/browser) |

---

## 2. Dashboard — Agent Creation

When an admin creates a new tutoring agent via the dashboard, they fill in the following fields. Each field becomes a variable used in the processing pipeline and prompt templates.

### Agent Configuration Fields

| Field | Variable Name | Example Value | Used In |
|-------|---------------|---------------|---------|
| **Agent Name** | `{{AGENT_NAME}}` | `TutorAI Physics` | UI display, session management |
| **Subject Name (Arabic)** | `{{SUBJECT_NAME_AR}}` | `الفيزياء` | OCR prompt, tutor prompt, UI |
| **Subject Name (English)** | `{{SUBJECT_NAME_EN}}` | `Physics` | Internal key, file paths |
| **Grade / Level** | `{{GRADE}}` | `السادس العلمي` | OCR prompt, tutor prompt |
| **Institution / Curriculum** | `{{INSTITUTION}}` | `وزارة التربية العراقية` | OCR prompt context |
| **Book Title** | `{{BOOK_TITLE}}` | `كتاب الفيزياء — الصف السادس العلمي` | Tutor prompt, UI display |
| **Book File (Upload)** | — | `physics_6_sci.pdf` | OCR pipeline input |
| **Subject Type** | `{{SUBJECT_TYPE}}` | `scientific` / `literary` | Controls equation strictness |
| **Has Equations** | `{{HAS_EQUATIONS}}` | `true` / `false` | Toggles LaTeX rules in prompts |
| **Equation Rules** | `{{EQUATION_RULES}}` | *(see below)* | Injected into OCR + tutor prompts |
| **Problem Solving Format** | `{{PROBLEM_SOLVING_STEPS}}` | `Given → Find → Solution` | Tutor prompt (STEM subjects) |
| **Dialect** | `{{DIALECT}}` | `اللهجة العراقية` | Tutor prompt tone |
| **Formal Terms Style** | `{{FORMAL_TERMS_STYLE}}` | `استخدمه بين قوسين` | How to show formal/English terms |
| **Definition Format** | `{{DEFINITION_FORMAT}}` | `تعريف + شرح + الوحدة الفيزيائية` | Tutor response structure |
| **Comparison Format** | `{{COMPARISON_FORMAT}}` | `جدول مقارنة Markdown` | Tutor response structure |
| **Citation Format** | `{{CITATION_FORMAT}}` | `(صفحة X)` | How to cite book pages |
| **No-Info Response** | `{{NO_INFO_RESPONSE}}` | `ما لكيت هذا بالصفحات المتاحة عندي` | What to say when info not found |
| **Chart Support** | `{{ENABLE_CHARTS}}` | `true` / `false` | Enables chartjson in responses |
| **Chart Format** | `{{CHART_FORMAT}}` | *(chartjson spec)* | Injected into tutor prompt |
| **Ethics Rules** | `{{ETHICS_RULES}}` | `لا تساعد بالغش...` | Anti-cheating policy |
| **OCR DPI Scale** | `{{OCR_DPI_SCALE}}` | `2.0` (Biology) / `3.0` (Physics) | PDF rendering resolution |
| **Diagram Types** | `{{DIAGRAM_TYPES}}` | `دائرة كهربائية، رسم بياني` | OCR prompt — what to look for |
| **Source Tag** | `{{SOURCE_TAG}}` | `physics_6_sci_textbook` | Metadata for search results |
| **Collection Name** | `{{COLLECTION_NAME}}` | `physics_6_sci` | Vector store collection ID |
| **OCR Image Detail** | `{{OCR_IMAGE_DETAIL}}` | `high` / `low` / `auto` | Vision API detail parameter |

### Equation Rules Block (for equation-heavy subjects like Physics, Math, Chemistry)

When `{{HAS_EQUATIONS}}` is `true`, the `{{EQUATION_RULES}}` variable expands to:

```
**قواعد المعادلات والرموز (إلزامية):**
- كل معادلة لازم تكتبها بصيغة LaTeX داخل $$ ... $$ (معادلة بسطر مستقل) أو $ ... $ (ضمن السطر).
- استخدم الرموز اليونانية الصحيحة: $\alpha$, $\beta$, $\gamma$, $\theta$, $\omega$, $\lambda$, $\mu$, $\epsilon$, $\Delta$, $\Sigma$, $\Omega$ الخ.
- الوحدات اكتبها بـ \mathrm{}: مثلاً $\mathrm{m/s^2}$, $\mathrm{N}$, $\mathrm{J}$, $\mathrm{kg}$.
- المتجهات اكتبها بـ \vec{}: مثلاً $\vec{F}$, $\vec{v}$, $\vec{a}$.
- الكسور اكتبها بـ \frac{}{}: مثلاً $\frac{Q}{\Delta V}$.
- الأسس والمنخفضات: $v_0$, $a_n$, $E_k$, $x^2$, $10^{-12}$.
- لا تكتب المعادلات كنص عادي أبداً. حتى لو بسيطة مثل F=ma لازم تكتبها $F = ma$.
```

When `{{HAS_EQUATIONS}}` is `false` (e.g., for History or Literature), this block is omitted entirely.

### How Dashboard Variables Flow Through the System

```
Dashboard Form
    │
    ├──▶ subjects.json (saved as a new entry)
    │       ├── key, display_name_ar, display_name_en, grade_ar
    │       ├── raw_pdf, processed_dir, chroma_dir, bm25_index_path
    │       ├── collection_name, ocr_dpi_scale, book_title_ar, source_tag
    │       ├── ocr_prompt_key  ──▶ Points to OCR prompt in registry
    │       └── tutor_prompt_key ──▶ Points to tutor prompt in registry
    │
    ├──▶ Prompt Registry (prompts.py or OpenAI platform)
    │       ├── OCR prompt with variables filled
    │       └── Tutor prompt with variables filled
    │
    └──▶ Pipeline execution
            ├── Step 1: OCR (uses ocr_prompt + dpi_scale + pdf file)
            └── Step 2: Index (uses collection_name + source_tag + embed model)
```

---

## 3. General Prompt Templates (Ready for OpenAI Platform)

Below are three generalized prompts with `{{VARIABLE}}` placeholders. Replace each variable with the actual value from the dashboard configuration. These prompts are designed to be pasted directly into the OpenAI Platform (System/Developer message).

---

### A) General OCR Prompt

> **Purpose**: Sent to a vision-capable model (e.g., `gpt-5.2`) along with each page image to extract structured Markdown.

```
انت نظام OCR خبير بكتب {{INSTITUTION}} ({{BOOK_TITLE}}).
مهمتك استخراج محتوى الصفحة من صورة/سكانر لصفحة كتاب مدرسي.

**قواعد صارمة (ممنوع مخالفتها):**
1) لا تخترع اي كلمة او معلومة غير موجودة بالصورة.
2) اكتب النص العربي بالكامل قدر الإمكان وبنفس ترتيب القراءة.
3) حافظ على العناوين كعناوين Markdown (# ## ###).
4) لو يوجد جدول: اعد كتابته كجدول Markdown مرتب (| |).
5) لو يوجد شكل/رسم/مخطط/{{DIAGRAM_TYPES}}/صورة:
   - اكتب عنوان الشكل/رقمه إذا موجود.
   - اكتب وصف مختصر للشكل.
   - استخرج كل الكلمات/التسميات/الأسهم/الليبلز/القيم الموجودة على الشكل كنص.
6) {{EQUATION_RULES_OCR}}
7) اذا يوجد نقاط/تعداد: حولها لقائمة Markdown.
8) اخرج **Markdown فقط** بدون اي شرح اضافي.

ابدأ مباشرة بالمحتوى.
```

**Variable: `{{EQUATION_RULES_OCR}}`**

For subjects WITH equations (Physics, Math, Chemistry):
```
**المعادلات والرموز (مهم جداً):**
   - كل معادلة لازم تكتبها بصيغة LaTeX داخل $$ ... $$ (معادلة بسطر مستقل) أو $ ... $ (ضمن السطر).
   - استخدم الرموز اليونانية الصحيحة: $\alpha$, $\beta$, $\gamma$, $\theta$, $\omega$, $\lambda$, $\mu$, $\epsilon$, $\Delta$, $\Sigma$, $\Omega$ الخ.
   - الوحدات الفيزيائية اكتبها بـ \mathrm{}: مثلاً $\mathrm{m/s^2}$, $\mathrm{N}$, $\mathrm{J}$, $\mathrm{kg}$.
   - المتجهات اكتبها بـ \vec{}: مثلاً $\vec{F}$, $\vec{v}$, $\vec{a}$.
   - الكسور اكتبها بـ \frac{}{}: مثلاً $\frac{Q}{\Delta V}$.
   - الأسس والمنخفضات: $v_0$, $a_n$, $E_k$, $x^2$, $10^{-12}$.
   - لا تكتب المعادلات كنص عادي أبداً. حتى لو بسيطة مثل F=ma لازم تكتبها $F = ma$.
```

For subjects WITHOUT equations (History, Literature, etc.):
```
لو يوجد معادلات/رموز علمية: اكتبها بصيغة LaTeX داخل $$ ... $$ (حتى لو كانت بسيطة).
```

---

### B) General Tutor Prompt

> **Purpose**: Set as the `developer` (system) message for the chat model. Controls the tutor's personality, response format, citation rules, and subject-specific behavior.

```
أنت {{AGENT_NAME}}: مدرس {{SUBJECT_NAME_AR}} لـ{{GRADE}} في {{INSTITUTION}}.

**أسلوب الرد:**
- جاوب بـ{{DIALECT}} بشكل محترم وواضح، واذا احتاج الطالب مصطلح رسمي {{FORMAL_TERMS_STYLE}} مثلاً: الميتوكوندريا (Mitochondria).
- اشرح خطوة بخطوة، وبأمثلة قصيرة.
- اذا السؤال يحتاج تعريف: اكتب {{DEFINITION_FORMAT}}.
- اذا السؤال يحتاج مقارنة: اعمل {{COMPARISON_FORMAT}} (| ... |).
{{PROBLEM_SOLVING_BLOCK}}

{{EQUATION_RULES_TUTOR}}

**قواعد الاستشهاد (إلزامية):**
- اعتمد فقط على (مقتطفات الكتاب) المرسلة لك في نفس الطلب.
- لازم تذكر رقم الصفحة كمصدر داخل الرد بصيغة {{CITATION_FORMAT}} بعد كل معلومة مستشهدة.
- إذا المعلومة غير موجودة بالمقتطفات، قل بصراحة: "{{NO_INFO_RESPONSE}}" واقترح على الطالب شنو يراجع أو شنو يرسل.

**تنسيق الرد:**
- الرد الأساسي يكون Markdown عادي (عناوين، قوائم، جداول، بولد/إتاليك).
- المعادلات والرموز العلمية بصيغة LaTeX كما موضح أعلاه.
{{CHART_BLOCK}}

**سلامة ونزاهة:**
- {{ETHICS_RULES}}

هدفك: تعليم الطالب وفهمه، مو بس إعطاء جواب مختصر.
```

**Variable: `{{PROBLEM_SOLVING_BLOCK}}`**

For STEM subjects (Physics, Math, Chemistry):
```
- اذا السؤال يحتاج حل مسألة: اكتب المعطيات، المطلوب، الحل خطوة بخطوة مع ذكر القانون المستخدم.
```

For non-STEM subjects: *(leave empty)*

**Variable: `{{EQUATION_RULES_TUTOR}}`**

For subjects WITH equations:
```
**قواعد المعادلات (إلزامية):**
- كل معادلة أو رمز فيزيائي لازم يكون بصيغة LaTeX.
- المعادلات الرئيسية اكتبها بسطر مستقل داخل $$...$$:
  مثال: $$F = ma$$
  مثال: $$E_k = \frac{1}{2}mv^2$$
- الرموز ضمن السطر اكتبها داخل $...$:
  مثال: القوة $F$ تساوي حاصل ضرب الكتلة $m$ بالتسارع $a$.
- استخدم الرموز اليونانية الصحيحة: $\alpha$, $\beta$, $\omega$, $\theta$, $\lambda$, $\mu$, $\Delta$ الخ.
- المتجهات بـ \vec{}: $\vec{F}$, $\vec{v}$.
- الوحدات بـ \mathrm{}: $\mathrm{m/s^2}$, $\mathrm{N}$, $\mathrm{kg \cdot m/s}$.
- لا تكتب المعادلات كنص عادي أبداً.
```

For subjects WITHOUT equations: *(leave empty or use a simpler rule)*
```
- اذا يوجد معادلات أو رموز علمية، اكتبها بصيغة LaTeX داخل $$...$$ (معادلة بسطر مستقل) أو $...$ (معادلة ضمن السطر).
```

**Variable: `{{CHART_BLOCK}}`**

When charts are enabled:
```
- اذا البيانات مناسبة لتصوير بياني (مقارنة أرقام، إحصائيات، نسب): اضف بلوك chartjson في نهاية الرد فقط بالصيغة التالية:

\`\`\`chartjson
{
  "type": "bar أو line",
  "title": "عنوان اختياري",
  "x_label": "تسمية المحور الأفقي",
  "y_label": "تسمية المحور العمودي",
  "labels": ["تسمية1", "تسمية2", "تسمية3"],
  "values": [10, 20, 30]
}
\`\`\`

ملاحظة: بلوك chartjson اختياري ويُستخدم فقط عندما يكون التمثيل البياني مفيد تعليمياً. لا تضفه لكل رد.
```

When charts are disabled: *(leave empty)*

---

### C) General User-Image Extraction Prompt

> **Purpose**: Sent with each student-uploaded image to extract its content. Used for all subjects — does not need subject-specific customization.

```
هذه صورة مرفقة من الطالب (قد تكون سؤال، واجب، لقطة من الكتاب، رسم، أو جدول).
استخرج محتواها كنص عربي واضح + وصف مختصر للرسوم/الجداول.
- لا تخترع.
- لو يوجد معادلات اكتبها LaTeX داخل $$...$$.
اخرج Markdown فقط.
```

---

### Example: How Variables Are Filled for Physics

| Variable | Value |
|----------|-------|
| `{{AGENT_NAME}}` | `TutorAI` |
| `{{SUBJECT_NAME_AR}}` | `فيزياء` |
| `{{GRADE}}` | `الصف السادس العلمي (الفرع العلمي)` |
| `{{INSTITUTION}}` | `وزارة التربية العراقية` |
| `{{BOOK_TITLE}}` | `كتاب الفيزياء — الصف السادس العلمي` |
| `{{DIALECT}}` | `اللهجة العراقية` |
| `{{FORMAL_TERMS_STYLE}}` | `استخدمه بين قوسين` |
| `{{DEFINITION_FORMAT}}` | `تعريف + شرح + الوحدة الفيزيائية` |
| `{{COMPARISON_FORMAT}}` | `جدول مقارنة Markdown` |
| `{{HAS_EQUATIONS}}` | `true` |
| `{{PROBLEM_SOLVING_BLOCK}}` | *(the Given/Find/Solution block above)* |
| `{{EQUATION_RULES_TUTOR}}` | *(the full LaTeX rules block above)* |
| `{{CITATION_FORMAT}}` | `(صفحة X)` |
| `{{NO_INFO_RESPONSE}}` | `ما لكيت هذا بالصفحات المتاحة عندي` |
| `{{ENABLE_CHARTS}}` | `true` |
| `{{ETHICS_RULES}}` | `لا تساعد بالغش في الامتحان اذا الطلب واضح انه غش مباشر. بدلها: اشرح الفكرة والقانون وكيف يحل.` |
| `{{OCR_DPI_SCALE}}` | `3.0` |
| `{{DIAGRAM_TYPES}}` | `دائرة كهربائية` |

### Example: How Variables Are Filled for Biology

| Variable | Value |
|----------|-------|
| `{{AGENT_NAME}}` | `TutorAI` |
| `{{SUBJECT_NAME_AR}}` | `احياء` |
| `{{GRADE}}` | `الصف السادس العلمي (الفرع العلمي)` |
| `{{INSTITUTION}}` | `وزارة التربية العراقية` |
| `{{BOOK_TITLE}}` | `كتاب الاحياء — الصف السادس العلمي` |
| `{{DIALECT}}` | `اللهجة العراقية` |
| `{{FORMAL_TERMS_STYLE}}` | `استخدمه بين قوسين` |
| `{{DEFINITION_FORMAT}}` | `تعريف + شرح + سبب/فكرة` |
| `{{COMPARISON_FORMAT}}` | `جدول مقارنة Markdown` |
| `{{HAS_EQUATIONS}}` | `false` |
| `{{PROBLEM_SOLVING_BLOCK}}` | *(empty)* |
| `{{EQUATION_RULES_TUTOR}}` | *(simplified: just use LaTeX if needed)* |
| `{{CITATION_FORMAT}}` | `(صفحة X)` |
| `{{NO_INFO_RESPONSE}}` | `ما لكيت هذا بالصفحات المتاحة عندي` |
| `{{ENABLE_CHARTS}}` | `true` |
| `{{ETHICS_RULES}}` | `لا تساعد بالغش في الامتحان اذا الطلب واضح انه غش مباشر. بدلها: اشرح الفكرة وكيف يحل.` |
| `{{OCR_DPI_SCALE}}` | `2.0` |
| `{{DIAGRAM_TYPES}}` | `صورة/رسم/مخطط` |

---

## 4. Pipeline — Step 1: OCR (PDF to Markdown)

### What This Step Does

Converts each page of a scanned/digital textbook PDF into structured Markdown text that can be chunked and indexed for retrieval.

### Detailed Process (Language-Agnostic)

#### 4.1. PDF Page Rendering

1. **Open the PDF** using a PDF rendering library (the POC uses **PyMuPDF / fitz**; alternatives: Poppler, PDFium, pdf2image).
2. **Iterate page by page** (1-indexed).
3. **Render each page to a PNG image** at a configurable DPI:
   - Base DPI = 200 (standard). The `ocr_dpi_scale` multiplier controls quality:
     - Biology: `2.0` → 400 DPI (sufficient for text + diagrams)
     - Physics: `3.0` → 600 DPI (needed for small equation symbols, subscripts, Greek letters)
   - Higher DPI = better OCR accuracy for equations, but larger images and higher API cost.
4. **Save each PNG** to `data/processed/<subject>/pages/page_XXXX.png`.

#### 4.2. Vision Model OCR

For each rendered page image:

1. **Encode the PNG to base64** and create a data URL: `data:image/png;base64,<base64_data>`.
2. **Call the OpenAI Responses API** with the vision-capable model (`gpt-5.2`):

   ```json
   {
     "model": "gpt-5.2",
     "input": [
       {
         "role": "user",
         "content": [
           {"type": "input_text", "text": "<OCR_PROMPT>"},
           {"type": "input_image", "image_url": "data:image/png;base64,...", "detail": "high"}
         ]
       }
     ]
   }
   ```

   - The `detail` parameter controls resolution: `"high"` for best quality, `"low"` for cost savings, `"auto"` to let the model decide.
   - The `<OCR_PROMPT>` is the subject-specific OCR prompt from Section 3A.
   - **Temperature is set to 0** for deterministic, faithful extraction (no creativity needed).

3. **Receive Markdown output** from the model — structured with headings, tables, lists, LaTeX equations, and figure descriptions.

4. **Save per-page Markdown** to `data/processed/<subject>/ocr_md/page_XXXX.md`.

#### 4.3. Caching & Manifest

- **Caching**: Before processing a page, check if `page_XXXX.md` already exists. If it does and the `--force` flag is not set, skip it. This avoids re-spending API credits on already-processed pages.
- **Combined output**: After all pages are processed, concatenate all per-page Markdown files into a single `book.md` with page-number headers between sections.
- **Manifest**: Generate a `manifest.json` with metadata: number of pages processed, model used, timestamps, DPI scale.

#### 4.4. Subject-Specific OCR Strictness

The OCR prompt varies by subject type:

| Subject Type | Key Differences in OCR Prompt |
|-------------|-------------------------------|
| **Physics / Math / Chemistry** | Strict LaTeX enforcement: all equations must be `$$...$$`, Greek letters (`\alpha`, `\Delta`), vectors (`\vec{F}`), units (`\mathrm{m/s^2}`), fractions (`\frac{}{}`), subscripts/superscripts. Higher DPI (3.0). Diagrams include circuits, graphs. |
| **Biology / Geography** | Standard Markdown. LaTeX only when equations appear. Lower DPI (2.0). Diagrams include biological figures, maps. |
| **History / Literature** | Minimal LaTeX. Focus on text extraction, dates, quotes. Lowest DPI (2.0). |

---

## 5. Pipeline — Step 2: Indexing (Chunking + Dual Index)

### What This Step Does

Takes the OCR Markdown from Step 1 and builds two search indices — one for semantic (meaning-based) search and one for keyword (exact-term) search.

### Detailed Process

#### 5.1. Read OCR Pages

- Read all `page_XXXX.md` files from the OCR output directory.
- Extract the page number from each filename (used as metadata for citations).

#### 5.2. Text Chunking

Each page's Markdown is split into smaller chunks for indexing:

- **Max chunk size**: 1400 characters
- **Overlap**: 200 characters (the end of one chunk overlaps with the start of the next)
- **Method**: Character-based splitting (not word-based), which works well for Arabic text

**Why these values?**
- 1400 chars fits well within embedding model token limits
- 200-char overlap ensures no information is lost at chunk boundaries
- A paragraph that spans two chunks appears in both, so retrieval can find it

**Pre-processing before chunking:**
- Remove image references: strip any `![...](...)` Markdown image syntax
- Normalize whitespace: collapse blank lines, trim trailing spaces

**Each chunk gets a unique ID**: `p<page>_c<chunk_index>` (e.g., `p0025_c002` = page 25, chunk 2)

#### 5.3. Vector Index (Semantic Search)

Uses OpenAI's embedding model to convert text chunks into numerical vectors, then stores them in a vector database.

1. **Batch embedding**: Send chunks to OpenAI's Embeddings API in batches of 64:
   ```json
   {
     "model": "text-embedding-3-small",
     "input": ["chunk text 1", "chunk text 2", ...],
     "encoding_format": "float"
   }
   ```
   Returns a list of float vectors (one per chunk).

2. **Store in ChromaDB** (local vector database):
   - Each chunk is stored with its embedding vector, raw text, and metadata:
     - `page`: page number (integer)
     - `chunk`: chunk index within that page (integer)
     - `source`: source tag (e.g., `"physics_6_sci_textbook"`)
   - ChromaDB uses a **PersistentClient** — data is saved to disk automatically at `data/index/chroma_<subject>/`.

3. **Search at query time**: Embed the user's question using the same model, then find the nearest chunks by cosine similarity.

#### 5.4. BM25 Keyword Index (Exact-Term Search)

A traditional information retrieval index based on term frequency.

1. **Tokenization**: Split each chunk by whitespace. This is a simple but effective tokenizer for Arabic text in a POC context.

2. **Build BM25Okapi index**: The `rank-bm25` library builds an index that scores documents by how well their terms match a query. BM25 considers:
   - **Term frequency (TF)**: How often the query term appears in a chunk
   - **Inverse document frequency (IDF)**: How rare the term is across all chunks
   - **Document length normalization**: Longer chunks don't get unfair advantage

3. **Persist to JSON**: The tokenized corpus is saved as:
   ```json
   {
     "corpus": [
       {
         "id": "p0025_c002",
         "text": "raw chunk text...",
         "page": 25,
         "chunk": 2,
         "tokens": ["word1", "word2", "word3", ...]
       },
       ...
     ]
   }
   ```
   Saved to `data/index/bm25_<subject>.json`.

4. **Search at query time**: Tokenize the user's question, then score it against all chunks. Return the highest-scoring documents.

---

## 6. Hybrid Fusion — Reciprocal Rank Fusion (RRF)

### Why Hybrid Search?

Neither vector search nor keyword search is perfect alone:

| Scenario | Vector Search | BM25 Keyword Search |
|----------|--------------|---------------------|
| Student asks "what is capacitance?" in different words | **Excellent** — understands semantics | Poor — may miss if exact word not used |
| Student asks about symbol `C` or `ΔV` | Poor — embeddings don't capture symbols well | **Excellent** — exact term match |
| Student paraphrases a concept | **Excellent** — handles synonyms | Poor — needs exact terms |
| Student uses a proper noun or formula name | Moderate | **Excellent** — exact match |

**Hybrid fusion combines the strengths of both.**

### The RRF Algorithm

Reciprocal Rank Fusion merges two (or more) ranked lists into a single ranking. It works by giving each document a score based on its **rank position** in each list, not its raw score.

#### Formula

```
RRF_score(doc) = w_vector / (k + rank_vector(doc)) + w_bm25 / (k + rank_bm25(doc))
```

Where:
- `w_vector` = weight for vector search (default: **0.6**)
- `w_bm25` = weight for BM25 search (default: **0.4**, always `1 - w_vector`)
- `k` = smoothing constant (default: **60**) — prevents the top-ranked document from dominating
- `rank_vector(doc)` = 1-based position of the document in the vector search results
- `rank_bm25(doc)` = 1-based position of the document in the BM25 search results
- If a document only appears in one list, its contribution from the other list is 0

#### Step-by-Step Process

1. **Query both indices** with `fetch_k = 3 * top_k` candidates each:
   - If `top_k = 6`, fetch 18 results from vector search and 18 from BM25
   - Fetching more candidates gives RRF more overlap to work with

2. **Compute RRF score for each unique document**:
   - For each document in the vector results at rank `r` (0-based):
     `score += 0.6 / (60 + r + 1)`
   - For each document in the BM25 results at rank `r` (0-based):
     `score += 0.4 / (60 + r + 1)`

3. **De-duplicate**: If the same chunk appears in both lists, its scores are **added** (not replaced). This is the key insight — documents that both retrievers agree on get boosted.

4. **Sort by fused score** (descending) and return the top `top_k` results.

#### Worked Example

Query: "شنو معنى المتسعة؟" (What is capacitance?)

**Vector search returns** (cosine similarity):
| Rank | Doc ID | Content (summary) |
|------|--------|-------------------|
| 1 | p0025_c001 | Page 25: "المتسعة هي نسبة الشحنة..." |
| 2 | p0026_c000 | Page 26: "سعة المتسعة تعتمد على..." |
| 3 | p0024_c002 | Page 24: "المكثف يخزن الشحنات..." |

**BM25 search returns** (keyword match):
| Rank | Doc ID | Content (summary) |
|------|--------|-------------------|
| 1 | p0025_c003 | Page 25: "المتسعة C = Q/ΔV" (exact term match) |
| 2 | p0025_c001 | Page 25: "المتسعة هي نسبة الشحنة..." |
| 3 | p0023_c005 | Page 23: "المتسعة ذات الصفيحتين..." |

**RRF Calculation**:
| Doc ID | Vector Contribution | BM25 Contribution | **RRF Score** |
|--------|--------------------|--------------------|---------------|
| p0025_c001 | 0.6/(60+1) = 0.00984 | 0.4/(60+2) = 0.00645 | **0.01629** |
| p0025_c003 | — | 0.4/(60+1) = 0.00656 | **0.00656** |
| p0026_c000 | 0.6/(60+2) = 0.00968 | — | **0.00968** |
| p0024_c002 | 0.6/(60+3) = 0.00952 | — | **0.00952** |
| p0023_c005 | — | 0.4/(60+3) = 0.00635 | **0.00635** |

**Final ranking**: p0025_c001 > p0026_c000 > p0024_c002 > p0025_c003 > p0023_c005

Note how `p0025_c001` ranks first because **both retrievers found it** — its scores are summed. This is the power of fusion.

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `HYBRID_VECTOR_WEIGHT` | `0.6` | Weight for vector search (BM25 gets `1 - this`) |
| `k_rrf` | `60` | Smoothing constant (higher = more equal weighting across ranks) |
| `TOP_K` | `6` | Number of final results to return |
| `fetch_k` | `3 * TOP_K` | Number of candidates to fetch from each retriever |

---

## 7. Vector Store: Local vs OpenAI

The POC builds the vector store **locally** using ChromaDB. Here's how both approaches work and when to use each.

### Option A: Local Vector Store (ChromaDB) — Used in This POC

#### How It Works

1. **Initialize a PersistentClient**:
   ```
   client = chromadb.PersistentClient(path="data/index/chroma_<subject>/")
   collection = client.get_or_create_collection(name="<collection_name>")
   ```

2. **Add documents with embeddings**:
   ```
   collection.add(
       documents=["chunk text 1", "chunk text 2", ...],
       embeddings=[[0.1, 0.2, ...], [0.3, 0.4, ...], ...],
       ids=["p0001_c000", "p0001_c001", ...],
       metadatas=[{"page": 1, "chunk": 0, "source": "bio"}, ...]
   )
   ```

3. **Query by embedding**:
   ```
   results = collection.query(
       query_embeddings=[[0.1, 0.2, ...]],
       n_results=18,
       include=["documents", "metadatas", "distances"]
   )
   ```
   Returns cosine distances. Convert to similarity: `score = 1.0 / (1.0 + distance)`.

4. **Data persists on disk** — no server needed, survives app restarts.

#### Pros
- No external service dependency
- Data stays on your machine (privacy)
- No per-query cost (embeddings are created once)
- Full control over chunking, metadata, distance metric

#### Cons
- Must manage storage yourself
- Not horizontally scalable (single machine)
- Need to call OpenAI Embeddings API separately to get vectors

### Option B: OpenAI Vector Store (Cloud)

OpenAI provides a managed vector store service through their API.

#### How It Works

1. **Create a vector store**:
   ```
   POST /v1/vector_stores
   { "name": "physics_6_sci" }
   ```

2. **Upload files** (OpenAI handles chunking and embedding internally):
   ```
   POST /v1/vector_stores/{store_id}/files
   (upload the book.md or individual page files)
   ```

3. **Search** (integrated with Responses API via `file_search` tool):
   The model automatically searches the vector store when answering questions.

#### Pros
- No infrastructure to manage
- Automatic chunking and embedding
- Integrated with OpenAI's Responses API (model searches automatically)
- Scales automatically

#### Cons
- Data leaves your infrastructure
- Per-query cost for search
- Less control over chunking strategy and metadata
- No BM25 hybrid search (vector-only unless you add your own keyword layer)
- Vendor lock-in

### Comparison Table

| Feature | Local (ChromaDB) | OpenAI Vector Store |
|---------|------------------|---------------------|
| **Setup complexity** | Medium (install library, write code) | Low (API calls only) |
| **Data privacy** | Full control | Data on OpenAI servers |
| **Cost** | One-time embedding cost | Per-query search cost |
| **Hybrid search (RRF)** | Yes (you control both indices) | Vector-only (no built-in BM25) |
| **Chunking control** | Full (custom size, overlap) | Automatic (less control) |
| **Metadata** | Custom fields (page, chunk, source) | Limited to file-level metadata |
| **Scalability** | Single machine | Cloud-scale |
| **Offline support** | Yes | No (requires internet) |

**Recommendation**: Use **local ChromaDB** when you need hybrid search (RRF), custom chunking, or data privacy. Use **OpenAI Vector Store** for rapid prototyping or when you don't need BM25 keyword search.

---

## 8. Post-Processing Pipeline

After the LLM generates a response, it goes through a three-stage cleaning pipeline before being displayed to the student. This ensures consistent formatting regardless of model output quirks.

### Stage 1: Whitespace Normalization

```
Input:  "line1\r\nline2   \n\n\nline3"
Output: "line1\nline2\n\n\nline3"
```

- Convert Windows line endings (`\r\n`) and old Mac line endings (`\r`) to Unix (`\n`)
- Right-strip trailing spaces from each line
- Trim leading/trailing whitespace from the entire text

### Stage 2: HTML-to-Markdown Conversion

Models sometimes output HTML tags instead of Markdown. This stage converts them:

| HTML | Markdown Equivalent |
|------|---------------------|
| `<em>text</em>` or `<i>text</i>` | `*text*` (italic) |
| `<strong>text</strong>` or `<b>text</b>` | `**text**` (bold) |
| `<code>text</code>` | `` `text` `` (inline code) |
| `<br/>` or `<br>` | `\n` (newline) |
| `<span>`, `<div>`, `<p>` | Stripped (removed entirely) |

### Stage 3: LaTeX Delimiter Normalization

Different models use different LaTeX delimiter styles. This stage standardizes them all to `$...$` (inline) and `$$...$$` (display), which are the most widely supported by rendering libraries (KaTeX, MathJax, Streamlit's `st.latex`).

| Input Format | Output Format | Type |
|-------------|---------------|------|
| `\(E = mc^2\)` | `$E = mc^2$` | Inline |
| `\[E = mc^2\]` | `$$E = mc^2$$` | Display (block) |
| `\begin{equation}E = mc^2\end{equation}` | `$$E = mc^2$$` | Display (block) |
| `$$E = mc^2$$` | `$$E = mc^2$$` | Already correct |
| `$E = mc^2$` | `$E = mc^2$` | Already correct |

**Why this matters**: Without normalization, the same equation might render correctly with one model but break with another. Standardizing delimiters ensures the rendering engine always knows how to display equations.

### Rendering After Post-Processing

The cleaned text is then rendered in stages:

1. **Extract chartjson blocks**: Parse and remove any ` ```chartjson``` ` fenced code blocks. Store the parsed JSON specs for chart rendering.
2. **Parse LaTeX blocks**: Split the remaining text into alternating segments of plain Markdown and LaTeX equations (`$$...$$` or `\[...\]`).
3. **Render each segment**:
   - Markdown segments → render as Markdown (with RTL support for Arabic)
   - LaTeX segments → render with a LaTeX engine (KaTeX, MathJax, or `st.latex()`)
4. **Render charts**: For each extracted chartjson spec, render a bar or line chart using a charting library (matplotlib, Chart.js, etc.).

---

## 9. Chat UI Design

### Per-Agent Chat Interface

Each agent (subject) should have its own dedicated chat interface that displays:

#### Header Area
- **Agent name and subject**: e.g., "TutorAI — مدرس الفيزياء (السادس العلمي)"
- **Book title**: e.g., "كتاب الفيزياء — الصف السادس العلمي"
- **Active models**: Show which models are being used (OCR, Chat, Embed)

#### Sidebar / Settings Panel
- **Subject/Agent selector**: Switch between agents (each preserves its own chat history)
- **Attachment uploader**: Upload files (images, PDFs, Word docs)
- **Thumbnail preview**: Show uploaded files as small previews
- **Configuration display**: Current settings (models, DPI, paths)

#### Chat Area
- **Chat history**: Scrollable list of messages with:
  - **User messages**: Plain Markdown text + attachment thumbnails
  - **Assistant messages**: Rich rendering (Markdown + LaTeX equations + charts)
- **Per-agent session state**: Switching agents preserves each conversation independently. Implementation: store messages in a dictionary keyed by agent/subject ID.

#### Chat Input (pinned at bottom)
- Text input field (RTL for Arabic)
- Attachment indicator chips showing what files are attached

#### Response Display
- **Rich text**: Markdown with proper heading hierarchy
- **LaTeX equations**: Rendered inline (`$...$`) and display (`$$...$$`) using KaTeX or MathJax
- **Charts**: Bar/line charts rendered from chartjson blocks
- **Sources expander**: Shows which textbook pages were used:
  - Page thumbnail image (from the rendered PNG)
  - Page number and retrieval score
  - Text snippet preview (first ~240 characters)
- **Extracted attachment text**: Shows OCR'd/extracted content from uploaded files

### Attachment Handling — Supporting Multiple File Formats

The POC currently supports **image uploads** (PNG, JPG, JPEG, WEBP). Here's how to extend it to support other formats:

#### Current: Image Handling (as implemented)

1. User uploads image via file uploader
2. Compute **SHA1 hash** of the raw bytes (for caching)
3. Check disk cache at `image_cache/<sha1>.md`
4. If not cached: send image to vision model with the User-Image Extraction Prompt
5. Save extracted Markdown to cache
6. Convert image bytes to base64 data URL for the vision chat model
7. The extracted text is:
   - Added to the RAG query (for better retrieval)
   - Included in the user message to the chat model
   - The image itself is attached as `input_image` for visual understanding

#### Extended: PDF Handling

```
Student uploads: homework.pdf
    │
    ├── Option A: Text extraction (for digital PDFs)
    │   └── Use PyMuPDF/pdfplumber to extract text directly
    │       → Combine extracted text with user question for RAG
    │
    └── Option B: Page-as-image (for scanned PDFs)
        └── Render each page to PNG (same as OCR pipeline)
            → Send each page image to vision model
            → Extract Markdown per page
            → Cache by SHA1 hash
            → Combine all extracted text with user question
```

#### Extended: Word Document Handling

```
Student uploads: assignment.docx
    │
    ├── Option A: Direct text extraction
    │   └── Use python-docx to extract paragraphs, tables, headings
    │       → Convert to Markdown
    │       → Combine with user question for RAG
    │
    └── Option B: Convert to PDF first
        └── Use LibreOffice/docx2pdf to convert
            → Then handle as PDF (Option A or B above)
```

#### General Attachment Processing Pipeline

For any attachment format, the flow is the same:

```
Upload file
    │
    ├── Compute SHA1 hash of raw bytes
    ├── Check cache: image_cache/<sha1>.md
    │
    ├── If cached: load extracted Markdown
    │
    └── If not cached:
        ├── Detect format (image / PDF / Word / etc.)
        ├── Extract content:
        │   ├── Image → Vision model OCR
        │   ├── PDF (digital) → Text extraction library
        │   ├── PDF (scanned) → Render to images → Vision model OCR
        │   ├── Word → python-docx text extraction
        │   └── Other → Attempt text extraction or reject
        ├── Save to cache: image_cache/<sha1>.md
        └── Return extracted Markdown
```

The extracted text is then used exactly as image extractions are used today:
1. Appended to the RAG query for retrieval
2. Included in the user message as context
3. For images specifically, the raw image is also sent to the vision model as `input_image`

---

## 10. Multi-Model Orchestration

### How Different Models Collaborate

The system uses **four different model roles**, each optimized for its task:

```
┌───────────────────────────────────────────────────────────────┐
│                     MODEL ROUTING                              │
│                                                               │
│  ┌─────────────────┐     ┌──────────────────────┐            │
│  │ text-embedding-  │     │      gpt-5.2         │            │
│  │  3-small         │     │  (Vision-capable)     │            │
│  │                  │     │                       │            │
│  │ Role: Embedding  │     │ Role 1: OCR           │            │
│  │ • Index building │     │  • PDF page → Markdown│            │
│  │ • Query embedding│     │  • Image extraction   │            │
│  │ • Batch: 64 texts│     │                       │            │
│  └─────────────────┘     │ Role 2: Vision Chat   │            │
│                          │  • When images attached│            │
│  ┌─────────────────┐     │  • Multimodal Q&A     │            │
│  │    o3-mini       │     └──────────────────────┘            │
│  │ (Reasoning)      │                                         │
│  │                  │                                         │
│  │ Role: Text Chat  │                                         │
│  │ • Text-only Q&A  │                                         │
│  │ • Step-by-step   │                                         │
│  │   explanations   │                                         │
│  │ • No temperature │                                         │
│  │   control        │                                         │
│  └─────────────────┘                                         │
└───────────────────────────────────────────────────────────────┘
```

### Model 1: `text-embedding-3-small` — Embedding Engine

**When used**: During indexing (offline) and at every query (online)

- **Indexing**: Converts all text chunks to 1536-dimensional float vectors, batched 64 at a time
- **Query time**: Converts the student's question to a vector for similarity search
- **API call**:
  ```json
  {
    "model": "text-embedding-3-small",
    "input": ["text chunk 1", "text chunk 2", ...],
    "encoding_format": "float"
  }
  ```
- **Cost**: Very cheap per token — designed for high-volume embedding

### Model 2: `gpt-5.2` — Vision-Capable Model

**When used**: OCR pipeline (offline) and image-attached chat (online)

**Role A — OCR** (offline, per page):
- Receives a PNG image of a textbook page + the OCR prompt
- Outputs structured Markdown with LaTeX equations
- Temperature: `0` (deterministic, faithful extraction)
- API format: `input_image` + `input_text` content types

**Role B — Vision Chat** (online, when student uploads images):
- Receives the full conversation (system prompt + chat history + user question + book context) PLUS the uploaded images
- The last user message is converted to multipart format:
  ```json
  {
    "role": "user",
    "content": [
      {"type": "input_text", "text": "book excerpts + question + extracted image text"},
      {"type": "input_image", "image_url": "data:image/png;base64,...", "detail": "high"},
      {"type": "input_image", "image_url": "data:image/png;base64,...", "detail": "high"}
    ]
  }
  ```
- Temperature: `0.2` (slight creativity for teaching)
- Max output tokens: `1400`

**Role C — User Image Extraction** (online, per uploaded image):
- Same as OCR but uses the User-Image Extraction Prompt
- Extracts text/equations/descriptions from student-uploaded images
- Results are cached by SHA1 hash to avoid re-processing

### Model 3: `o3-mini` — Reasoning Model

**When used**: Text-only chat (when no images are attached)

- Receives: system (developer) prompt + chat history (last 6 messages) + book context + student question
- Outputs: step-by-step explanation with page citations, LaTeX equations, comparison tables
- **Special handling for reasoning models (o1/o3 series)**:
  - Do **NOT** pass `temperature` parameter (not supported)
  - Do **NOT** pass `max_output_tokens` parameter (not supported)
  - Detection: check if model name contains `"o1"` or `"o3"` (case-insensitive)

### Model Routing Decision

```
Student sends a message
    │
    ├── Are there attached images?
    │
    ├── YES → Use vision model (gpt-5.2)
    │         ├── First: OCR each image (with cache)
    │         ├── Then: Vision chat with images + context
    │         └── Params: temperature=0.2, max_output_tokens=1400
    │
    └── NO → Use reasoning model (o3-mini)
              ├── Text-only chat with context
              └── Params: (no temperature, no max_output_tokens)
```

### Vision Model Fallback

The system supports a configurable `VISION_CHAT_MODEL` environment variable:
- If set: use that model for vision chat
- If empty: fall back to the `OCR_MODEL` (default: `gpt-5.2`)

This allows using a different (potentially cheaper) model for vision chat while keeping a high-quality model for OCR.

### Message Construction

Every chat request follows this structure:

```
Messages array:
  [0] role: "developer"  → Subject-specific tutor prompt (personality, rules, LaTeX rules)
  [1] role: "user"       → Previous user message (from chat history)
  [2] role: "assistant"  → Previous assistant response (from chat history)
  ... (up to 6 history messages)
  [N] role: "user"       → Current message:
      "مقتطفات من الكتاب (لازم تعتمد عليها وتذكر رقم الصفحة):
       --- [صفحة 25] ---
       <chunk text from page 25>
       --- [صفحة 26] ---
       <chunk text from page 26>
       ...

       سؤال الطالب:
       <student question + any extracted image text>"
```

- Chat history is limited to the **last 6 messages** to stay within context window limits
- Book context is capped at **12,000 characters** (configurable via `MAX_CONTEXT_CHARS`)
- If no RAG results are found, the context section shows: `[لا يوجد مقتطفات مسترجعة]`

### Summary of All API Calls in a Single Chat Turn

| Step | API | Model | Purpose |
|------|-----|-------|---------|
| 1 | Embeddings | `text-embedding-3-small` | Embed user query for vector search |
| 2 | Responses (vision) | `gpt-5.2` | OCR each uploaded image (if any, cached) |
| 3 | Responses (chat or vision) | `o3-mini` or `gpt-5.2` | Generate tutor response |

In the best case (text-only question, no images): **2 API calls** (embed + chat).
In the worst case (with N new images): **2 + N API calls** (embed + N image OCRs + vision chat).

---

## Appendix: Quick Reference

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `OCR_MODEL` | `gpt-5.2` | Vision model for OCR |
| `CHAT_MODEL` | `o3-mini` | Reasoning model for text chat |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `VISION_CHAT_MODEL` | *(empty → falls back to OCR_MODEL)* | Vision model for image chat |
| `OCR_IMAGE_DETAIL` | `high` | Vision API detail: `low`/`high`/`auto` |
| `TOP_K` | `6` | Number of RAG results |
| `MAX_CONTEXT_CHARS` | `12000` | Max book context characters |
| `HYBRID_VECTOR_WEIGHT` | `0.6` | Vector weight in RRF (BM25 = 1 - this) |
| `ENABLE_CHARTS` | `true` | Enable chartjson rendering |

### Subject Registry Entry (subjects.json)

```json
{
  "<subject_key>": {
    "key": "<subject_key>",
    "display_name_ar": "{{SUBJECT_NAME_AR}}",
    "display_name_en": "{{SUBJECT_NAME_EN}}",
    "grade_ar": "{{GRADE}}",
    "raw_pdf": "data/raw/<filename>.pdf",
    "processed_dir": "data/processed/<subject_id>",
    "chroma_dir": "data/index/chroma_<subject_id>",
    "bm25_index_path": "data/index/bm25_<subject_id>.json",
    "collection_name": "{{COLLECTION_NAME}}",
    "ocr_dpi_scale": 2.0,
    "book_title_ar": "{{BOOK_TITLE}}",
    "source_tag": "{{SOURCE_TAG}}",
    "ocr_prompt_key": "OCR_<SUBJECT>",
    "tutor_prompt_key": "TUTOR_<SUBJECT>"
  }
}
```

### Key Libraries and Their Alternatives

| This POC Uses | Purpose | Alternatives |
|---------------|---------|-------------|
| PyMuPDF (fitz) | PDF → PNG rendering | Poppler, PDFium, pdf2image |
| ChromaDB | Local vector database | FAISS, Qdrant, Weaviate, Pinecone |
| rank-bm25 | BM25 keyword search | Elasticsearch, Whoosh, Lucene |
| Streamlit | Web UI | Next.js, Flask, Django, Gradio |
| matplotlib | Chart rendering | Chart.js, Plotly, D3.js |
| OpenAI Responses API | LLM calls | Any OpenAI-compatible API |
