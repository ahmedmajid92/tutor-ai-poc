from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import settings, subjects, SubjectConfig
from src.openai_client import OpenAIClients
from src.rag_store import RagStore
from src.agent import TutorAgent
from src.rendering import render_rich


# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(page_title="TutorAI POC — Multi-Subject", layout="wide")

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

/* LaTeX / KaTeX equations stay LTR */
.katex,
.katex-display,
.stLatex,
[data-testid="stLatex"] {
    direction: ltr !important;
    text-align: center !important;
    unicode-bidi: embed;
}

/* Inline KaTeX within markdown text */
.stMarkdown .katex {
    direction: ltr !important;
    unicode-bidi: embed;
    display: inline-block;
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

/* Attachment bar pinned just above the fixed chat input */
.attached-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding: 0.4rem 0;
    direction: rtl;
}
.attached-bar .att-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(128,128,128,0.15);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 0.6rem;
    padding: 0.2rem 0.6rem 0.2rem 0.3rem;
    font-size: 0.82rem;
    direction: ltr;
}
.attached-bar .att-chip img {
    height: 36px;
    width: 36px;
    object-fit: cover;
    border-radius: 5px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Subject selector helpers ─────────────────────────────────────────────

def _sk(subject_key: str, field: str) -> str:
    """Build a per-subject session state key."""
    return f"{subject_key}_{field}"


def _ensure_subject_state(subj: SubjectConfig) -> None:
    """Initialize per-subject session state entries if they don't exist."""
    msg_key = _sk(subj.key, "messages")
    idx_key = _sk(subj.key, "index_ready")
    if msg_key not in st.session_state:
        st.session_state[msg_key] = []
    if idx_key not in st.session_state:
        st.session_state[idx_key] = (
            subj.chroma_dir.exists() and any(subj.chroma_dir.iterdir())
        )


# ── Sidebar: subject selector ───────────────────────────────────────────
subject_keys = list(subjects.keys())

# Track the confirmed (active) subject separately from the radio widget value
if "confirmed_subject_key" not in st.session_state:
    st.session_state["confirmed_subject_key"] = subject_keys[0]

# Counter used to reset the file uploader widget when switching subjects
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0


@st.dialog("تأكيد تغيير المادة")
def _confirm_subject_switch(new_key: str) -> None:
    """Modal dialog shown when the user selects a different subject."""
    new_subj = subjects[new_key]
    st.write(f"هل تريد الانتقال إلى **مدرس {new_subj.display_name_ar}**؟")
    st.caption("سيتم مسح المحادثة الحالية وبدء محادثة جديدة.")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("تأكيد ✓", type="primary", use_container_width=True):
            st.session_state[_sk(new_key, "messages")] = []  # clear chat for new subject
            st.session_state["confirmed_subject_key"] = new_key
            st.session_state["uploader_key"] += 1  # force file uploader to reset
            st.rerun()
    with col2:
        if st.button("إلغاء", use_container_width=True):
            # Revert the radio widget back to the previously confirmed subject
            st.session_state["subject_selector"] = st.session_state["confirmed_subject_key"]
            st.rerun()


with st.sidebar:
    st.header("اختر المادة")
    st.radio(
        "المدرس",
        options=subject_keys,
        format_func=lambda k: f"مدرس {subjects[k].display_name_ar} — {subjects[k].grade_ar}",
        key="subject_selector",
        label_visibility="collapsed",
    )

# Detect a subject change — show the confirmation dialog instead of switching immediately
_selected_key = st.session_state.get("subject_selector", subject_keys[0])
_confirmed_key = st.session_state.get("confirmed_subject_key", subject_keys[0])
if _selected_key != _confirmed_key:
    _confirm_subject_switch(_selected_key)

# Always derive the active subject from the confirmed key, not the raw radio value
current_subject: SubjectConfig = subjects[_confirmed_key]
_ensure_subject_state(current_subject)

messages_key = _sk(current_subject.key, "messages")
index_ready_key = _sk(current_subject.key, "index_ready")

# ── Sidebar: image uploader (always visible) ─────────────────────────────
with st.sidebar:
    st.divider()
    uploaded_images = st.file_uploader(
        "📎 ارفع صور (سؤال / واجب / لقطة من الكتاب)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key=f"chat_images_{st.session_state['uploader_key']}",
    )
    if uploaded_images:
        cols = st.columns(min(len(uploaded_images), 3))
        for i, uf in enumerate(uploaded_images):
            with cols[i % 3]:
                st.image(uf, caption=uf.name, width=70)

# ── Title ────────────────────────────────────────────────────────────────
st.title(f"TutorAI POC — مدرس {current_subject.display_name_ar} ({current_subject.grade_ar})")
st.caption("POC: OCR + RAG + Agent capabilities in a multi-subject TutorAI app")

# ── Initialize clients & subject resources ───────────────────────────────
current_subject.ensure_dirs()
clients = OpenAIClients.from_settings(settings)
rag = RagStore(settings, current_subject, clients)
agent = TutorAgent(settings, current_subject, clients, rag)

# ── Sidebar: settings & setup ────────────────────────────────────────────
with st.sidebar:
    st.divider()
    st.header("POC إعدادات")
    st.write("**PDF:**", str(current_subject.raw_pdf))
    st.write("**Processed:**", str(current_subject.processed_dir))
    st.write("**Chroma:**", str(current_subject.chroma_dir))
    st.write("**Models**")
    st.code(
        f"OCR_MODEL={settings.ocr_model}\n"
        f"CHAT_MODEL={settings.chat_model}\n"
        f"EMBED_MODEL={settings.embed_model}\n"
        f"VISION_CHAT_MODEL={settings.effective_vision_model}\n"
        f"ENABLE_CHARTS={settings.enable_charts}\n"
        f"OCR_DPI_SCALE={current_subject.ocr_dpi_scale}",
        language="bash",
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
for msg in st.session_state[messages_key]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_rich(msg["content"], enable_charts=settings.enable_charts)
        else:
            st.markdown(msg["content"])
        if msg.get("images"):
            _show_image_thumbs(msg["images"])


# ── Attachment chips (show what's attached above the chat input) ──────────
if uploaded_images:
    import base64 as _b64
    chips_html = '<div class="attached-bar">'
    for uf in uploaded_images:
        b64 = _b64.b64encode(uf.getvalue()).decode()
        chips_html += (
            f'<span class="att-chip">'
            f'<img src="data:image/png;base64,{b64}"/>'
            f'{uf.name}'
            f'</span>'
        )
    chips_html += '</div>'
    st.markdown(chips_html, unsafe_allow_html=True)

# ── Chat input (Streamlit pins this to the bottom automatically) ─────────
user_text = st.chat_input("اكتب سؤالك هنا...")

if user_text:
    if not st.session_state[index_ready_key]:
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
    st.session_state[messages_key].append(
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
                chat_history=st.session_state[messages_key],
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
                        current_subject.pages_dir / f"page_{page_num:04d}.png"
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
    st.session_state[messages_key].append({"role": "assistant", "content": ans.text})
