from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import settings
from src.openai_client import OpenAIClients
from src.ocr_book import ocr_pdf_to_markdown
from src.rag_store import RagStore
from src.agent import TutorAgent
from src.rendering import render_rich


# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(page_title="TutorAI POC — Biology (6th Sci)", layout="wide")

# ── RTL CSS injection ────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── RTL for main content area only ── */
.main .block-container {
    direction: rtl;
}

/* Chat messages */
.stChatMessage {
    direction: rtl;
    text-align: right;
}

/* Chat message content - mixed bidirectional text support */
.stChatMessage .stMarkdown {
    direction: rtl;
}

.stChatMessage .stMarkdown p,
.stChatMessage .stMarkdown li,
.stChatMessage .stMarkdown h1,
.stChatMessage .stMarkdown h2,
.stChatMessage .stMarkdown h3,
.stChatMessage .stMarkdown h4 {
    unicode-bidi: plaintext;
    text-align: start;
}

/* Code blocks stay LTR */
.stMarkdown pre,
.stMarkdown code,
code {
    direction: ltr !important;
    text-align: left !important;
    unicode-bidi: embed;
}

/* Chat input */
.stChatInput textarea {
    direction: rtl;
    text-align: right;
}

/* Sidebar stays RTL but lightweight */
[data-testid="stSidebar"] .stMarkdown {
    direction: rtl;
}

/* File uploader */
.stFileUploader label {
    direction: rtl;
    text-align: right;
}

/* Expanders */
.streamlit-expanderHeader {
    direction: rtl;
    text-align: right;
}

/* Title and captions */
h1, .stTitle {
    direction: rtl;
    text-align: right;
}

.stCaption {
    direction: rtl;
    text-align: right;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("TutorAI POC — مدرس احياء (سادس علمي)")
st.caption("POC: OCR للكتاب المصوّر + RAG + شات باللهجة العراقية مع رفع صور.")

# ── Initialize clients ───────────────────────────────────────────────────
settings.ensure_dirs()
clients = OpenAIClients.from_settings(settings)
rag = RagStore(settings, clients)
agent = TutorAgent(settings, clients, rag)

# ── Session state ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # each: {role, content, images?}

if "index_ready" not in st.session_state:
    st.session_state.index_ready = settings.chroma_dir.exists() and any(
        settings.chroma_dir.iterdir()
    )

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("إعدادات الـ POC")
    st.write("**PDF:**", str(settings.raw_pdf_path))
    st.write("**Processed:**", str(settings.processed_dir))
    st.write("**Chroma:**", str(settings.chroma_dir))
    st.write("**Models**")
    st.code(
        f"OCR_MODEL={settings.ocr_model}\n"
        f"CHAT_MODEL={settings.chat_model}\n"
        f"EMBED_MODEL={settings.embed_model}\n"
        f"VISION_CHAT_MODEL={settings.effective_vision_model}\n"
        f"ENABLE_CHARTS={settings.enable_charts}",
        language="bash",
    )

    st.divider()
    st.subheader("خطوات التجهيز (مرة وحدة)")
    st.warning("OCR عبر LLM مكلف. جرّب أولاً عدد صفحات صغير.")

    col1, col2 = st.columns(2)
    with col1:
        start_page = st.number_input("Start page", min_value=1, value=1, step=1)
    with col2:
        end_page = st.number_input("End page", min_value=1, value=25, step=1)

    if st.button("1) Run OCR على PDF"):
        pdf_path = settings.raw_pdf_path
        if not pdf_path.exists():
            st.error(f"PDF not found at: {pdf_path}")
        else:
            with st.spinner("Running OCR..."):
                ocr_pdf_to_markdown(
                    settings,
                    clients,
                    pdf_path,
                    start_page=int(start_page),
                    end_page=int(end_page),
                    force=False,
                )
            st.success("OCR done. Generated book.md + per-page markdown.")

    if st.button("2) Build/Refresh RAG index"):
        with st.spinner("Building index..."):
            rag.build_from_ocr(force_rebuild=True)
        st.session_state.index_ready = True
        st.success("Index built.")


# ── Image upload (main area, above chat input) ───────────────────────────
uploaded_images = st.file_uploader(
    "ارفع صور (سؤال/واجب/لقطة من الكتاب)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
    key="chat_images",
)


# ── Helper: render image thumbnails ──────────────────────────────────────
def _show_image_thumbs(images: list[tuple[str, bytes]]) -> None:
    """Display image thumbnails in a row of columns."""
    if not images:
        return
    cols = st.columns(min(len(images), 4))
    for i, (fname, img_b) in enumerate(images):
        with cols[i % 4]:
            st.image(img_b, caption=fname, width=120)


# ── Show chat history ────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_rich(msg["content"], enable_charts=settings.enable_charts)
        else:
            st.markdown(msg["content"])
        if msg.get("images"):
            _show_image_thumbs(msg["images"])


# ── Chat input ───────────────────────────────────────────────────────────
user_text = st.chat_input("اكتب سؤالك هنا...")

if user_text:
    if not st.session_state.index_ready:
        st.error("لازم تبني الـ RAG index أولاً (من السايدبار).")
        st.stop()

    # Build image_list from uploaded files
    image_list: list[tuple[bytes, str]] = []
    image_thumbs: list[tuple[str, bytes]] = []  # (filename, bytes) for UI
    if uploaded_images:
        for uf in uploaded_images:
            raw = uf.getvalue()
            image_list.append((raw, uf.name))
            image_thumbs.append((uf.name, raw))

    # Add user message to history
    st.session_state.messages.append(
        {"role": "user", "content": user_text, "images": image_thumbs}
    )
    with st.chat_message("user"):
        st.markdown(user_text)
        _show_image_thumbs(image_thumbs)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("أفكر..."):
            ans = agent.answer(
                user_text,
                chat_history=st.session_state.messages,
                image_list=image_list,
            )

        # Rich rendering (markdown + LaTeX + charts)
        render_rich(ans.text, enable_charts=settings.enable_charts)

        # Sources with page thumbnails
        if ans.sources:
            with st.expander("المصادر (صفحات من الكتاب)"):
                for s in ans.sources:
                    page_num = s["page"]
                    page_img = (
                        settings.processed_dir / "pages" / f"page_{page_num:04d}.png"
                    )
                    col_thumb, col_text = st.columns([1, 3])
                    with col_thumb:
                        if page_img.exists():
                            st.image(
                                str(page_img),
                                width=100,
                                caption=f"صفحة {page_num}",
                            )
                        else:
                            st.write(f"صفحة {page_num}")
                    with col_text:
                        st.write(f"**صفحة {page_num}** — score={s['score']}")
                        st.caption(s["snippet"])

        # Extracted image text
        if ans.image_extracted_markdowns:
            with st.expander("نص مستخرج من الصور المرفقة"):
                for i, md in enumerate(ans.image_extracted_markdowns):
                    st.markdown(f"**صورة {i + 1}:**")
                    st.markdown(md)

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": ans.text})
