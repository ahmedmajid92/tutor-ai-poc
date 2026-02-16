from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.config import settings
from src.openai_client import OpenAIClients
from src.ocr_book import ocr_pdf_to_markdown
from src.rag_store import RagStore
from src.agent import TutorAgent


st.set_page_config(page_title="TutorAI POC — Biology (6th Sci)", layout="wide")

st.title("TutorAI POC — مدرس احياء (سادس علمي) 📘🧠")
st.caption("POC: OCR للكتاب المصوّر + RAG + شات باللهجة العراقية مع رفع صور.")

# Initialize clients
settings.ensure_dirs()
clients = OpenAIClients.from_settings(settings)
rag = RagStore(settings, clients)
agent = TutorAgent(settings, clients, rag)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []  # each: {role, content}

if "index_ready" not in st.session_state:
    # crude heuristic: if chroma dir has content, assume ready
    st.session_state.index_ready = settings.chroma_dir.exists() and any(settings.chroma_dir.iterdir())


with st.sidebar:
    st.header("إعدادات الـ POC")
    st.write("**PDF:**", str(settings.raw_pdf_path))
    st.write("**Processed:**", str(settings.processed_dir))
    st.write("**Chroma:**", str(settings.chroma_dir))
    st.write("**Models**")
    st.code(
        f"OCR_MODEL={settings.ocr_model}\nCHAT_MODEL={settings.chat_model}\nEMBED_MODEL={settings.embed_model}",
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

    st.divider()
    st.subheader("مرفق صورة (اختياري)")
    uploaded_image = st.file_uploader(
        "ارفع صورة (سؤال/واجب/لقطة من الكتاب)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )
    st.caption("الصورة تُفهم عبر OCR/vision ثم تُستخدم للإجابة + RAG.")


# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


user_text = st.chat_input("اكتب سؤالك هنا...")

if user_text:
    if not st.session_state.index_ready:
        st.error("لازم تبني الـ RAG index أولاً (من السايدبار).")
        st.stop()

    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Read image bytes if provided
    img_bytes = uploaded_image.getvalue() if uploaded_image else None

    with st.chat_message("assistant"):
        with st.spinner("أفكر..."):
            ans = agent.answer(
                user_text,
                chat_history=st.session_state.messages,
                image_bytes=img_bytes,
            )

        st.markdown(ans.text)

        if ans.sources:
            with st.expander("المصادر (صفحات من الكتاب)"):
                for s in ans.sources:
                    st.write(f"صفحة {s['page']} — score={s['score']} — {s['snippet']}")
        if ans.image_extracted_markdown:
            with st.expander("نص مستخرج من الصورة المرفقة"):
                st.markdown(ans.image_extracted_markdown)

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": ans.text})
