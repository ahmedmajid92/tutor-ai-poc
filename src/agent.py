from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .config import Settings, SubjectConfig
from .openai_client import OpenAIClients
from .prompts import get_prompt, USER_IMAGE_PROMPT_AR
from .rag_store import RagStore, RagHit
from .utils import (
    normalize_whitespace,
    normalize_latex_delimiters,
    strip_html_tags,
    image_bytes_to_data_url,
    get_cached_extraction,
    save_cached_extraction,
)

logger = logging.getLogger(__name__)

# Short greetings / non-academic patterns (Arabic + English)
_GREETING_RE = re.compile(
    r"^\s*("
    r"سلام|السلام عليكم|مرحبا|هلو|اهلا|شلونك|شلون|هاي|صباح الخير|مساء الخير"
    r"|hi|hello|hey|good morning|good evening"
    r")[\s!?.,:]*$",
    re.IGNORECASE,
)


def _is_non_academic(text: str) -> bool:
    """Return True if the message is clearly non-academic (greeting, etc.)."""
    stripped = text.strip()
    if len(stripped) < 5:
        return True
    return bool(_GREETING_RE.match(stripped))


# Pattern to split numbered questions (س1, س2, س 1, 1-, etc.)
_QUESTION_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?:س\s*\d+|س\d+|\d+\s*[-.)]\s)",
    re.MULTILINE,
)


def _split_questions(text: str) -> list[str]:
    """Split text containing multiple numbered questions into individual questions.

    Returns individual question strings if 2+ questions detected, else [text].
    """
    splits = _QUESTION_SPLIT_RE.split(text)
    # Filter out empty/whitespace-only parts
    questions = [s.strip() for s in splits if s and s.strip() and len(s.strip()) > 10]
    if len(questions) >= 2:
        return questions
    return [text]


def _build_context_block(hits: list[RagHit], max_chars: int) -> tuple[str, list[dict[str, Any]]]:
    """Build a context string with page citations and a structured sources list."""
    parts: list[str] = []
    sources: list[dict[str, Any]] = []

    total = 0
    for h in hits:
        chunk = normalize_whitespace(h.text)
        header = f"\n--- [صفحة {h.page}] ---\n"
        block = header + chunk + "\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
        sources.append({"page": h.page, "score": round(h.score, 4), "snippet": chunk[:240]})
    ctx = "\n".join(parts).strip()
    return ctx, sources


@dataclass
class TutorAnswer:
    text: str
    sources: list[dict[str, Any]]
    image_extracted_markdowns: list[str] = field(default_factory=list)


class TutorAgent:
    def __init__(self, settings: Settings, subject: SubjectConfig, clients: OpenAIClients, rag: RagStore):
        self.settings = settings
        self.subject = subject
        self.clients = clients
        self.rag = rag

    def answer(
        self,
        user_text: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        image_list: list[tuple[bytes, str]] | None = None,
    ) -> TutorAnswer:
        """Generate a tutor answer for *user_text* with optional images.

        Parameters
        ----------
        image_list:
            List of ``(image_bytes, filename)`` tuples.  Each image is
            OCR'd (with SHA1 disk cache) and the extracted text is used
            for both RAG retrieval and the final prompt.  When images are
            present the vision chat model is used instead of the text-only
            chat model.
        """
        chat_history = chat_history or []
        image_list = image_list or []

        # ------------------------------------------------------------------
        # 1) Extract text from each image (cached by SHA1)
        # ------------------------------------------------------------------
        image_markdowns: list[str] = []
        image_data_urls: list[str] = []

        for img_bytes, _filename in image_list:
            cached = get_cached_extraction(self.subject.image_cache_dir, img_bytes)
            if cached is not None:
                md = cached
            else:
                md = self.clients.ocr_image_to_markdown(img_bytes, USER_IMAGE_PROMPT_AR)
                md = normalize_whitespace(md)
                save_cached_extraction(self.subject.image_cache_dir, img_bytes, md)
            image_markdowns.append(md)
            image_data_urls.append(image_bytes_to_data_url(img_bytes))

        # ------------------------------------------------------------------
        # 2) Build combined query for RAG (user text + all extracted text)
        # ------------------------------------------------------------------
        combined_question = user_text.strip()
        if image_markdowns:
            all_img_text = "\n\n".join(
                f"[محتوى الصورة {i + 1}]\n{md}" for i, md in enumerate(image_markdowns)
            )
            combined_question += "\n\n" + all_img_text

        # ------------------------------------------------------------------
        # 3) RAG retrieval — skip for non-academic messages
        # ------------------------------------------------------------------
        n_questions = 1
        if _is_non_academic(user_text) and not image_list:
            hits = []
        else:
            # Split multi-question text and search each question separately
            sub_questions = _split_questions(combined_question)
            n_questions = len(sub_questions)
            if n_questions >= 2:
                per_q_k = max(2, self.settings.top_k // len(sub_questions) + 1)
                # Search all questions in parallel
                with ThreadPoolExecutor(max_workers=min(n_questions, 4)) as pool:
                    futures = [
                        pool.submit(self.rag.search, sq, top_k=per_q_k)
                        for sq in sub_questions
                    ]
                    all_results = [f.result() for f in futures]
                seen_ids: set[str] = set()
                hits = []
                for sq_hits in all_results:
                    for h in sq_hits:
                        if h.doc_id not in seen_ids:
                            seen_ids.add(h.doc_id)
                            hits.append(h)
                logger.debug(
                    "Multi-question RAG: %d questions, %d total unique hits",
                    len(sub_questions), len(hits),
                )
            else:
                hits = self.rag.search(combined_question, top_k=self.settings.top_k)
        ctx_chars = self.settings.max_context_chars
        if n_questions >= 3:
            ctx_chars = int(ctx_chars * 1.5)  # more context for multi-question
        context, sources = _build_context_block(hits, max_chars=ctx_chars)

        # ------------------------------------------------------------------
        # 3.5) Multimodal RAG — attach page images from retrieved pages
        # ------------------------------------------------------------------
        page_image_urls: list[str] = []
        page_image_labels: list[int] = []

        if self.settings.enable_page_image_rag:
            seen_pages: set[int] = set()
            max_images = self.settings.max_rag_images
            for h in hits:
                if h.page in seen_pages or len(seen_pages) >= max_images:
                    continue
                img_path = self.subject.pages_dir / f"page_{h.page:04d}.png"
                if img_path.exists():
                    seen_pages.add(h.page)
                    page_image_labels.append(h.page)
                    page_image_urls.append(image_bytes_to_data_url(img_path.read_bytes()))
            if page_image_labels:
                logger.debug(
                    "Multimodal RAG: attaching %d page images (%s)",
                    len(page_image_labels), page_image_labels,
                )

        # ------------------------------------------------------------------
        # 4) Build messages for the Responses API
        # ------------------------------------------------------------------
        if page_image_labels:
            pages_note = "صور الصفحات المرفقة: " + "، ".join(
                f"صفحة {p}" for p in page_image_labels
            )
            user_payload = f"""{pages_note}

مقتطفات من الكتاب (لازم تعتمد عليها وتذكر رقم الصفحة):
{context if context else "[لا يوجد مقتطفات مسترجعة]"}

سؤال الطالب:
{combined_question}
"""
        else:
            user_payload = f"""مقتطفات من الكتاب (لازم تعتمد عليها وتذكر رقم الصفحة):
{context if context else "[لا يوجد مقتطفات مسترجعة]"}

سؤال الطالب:
{combined_question}
"""

        tutor_prompt = get_prompt(self.subject.tutor_prompt_key)
        messages: list[dict[str, Any]] = [{"role": "developer", "content": tutor_prompt}]

        # Add short history (last 6 messages)
        for m in chat_history[-6:]:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role not in ("user", "assistant"):
                role = "user"
            messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_payload})

        # ------------------------------------------------------------------
        # 5) Model routing + self-check retry loop
        # ------------------------------------------------------------------
        all_image_urls = image_data_urls + page_image_urls
        max_attempts = 2 if self.settings.enable_self_check else 1

        # Allow more output tokens for multi-question inputs
        output_tokens = 1400 if n_questions <= 2 else min(4096, 700 * n_questions)

        answer_text = ""
        for attempt in range(max_attempts):
            if all_image_urls:
                answer_text = self.clients.vision_chat(
                    messages,
                    all_image_urls,
                    model=self.settings.effective_vision_model,
                    temperature=0.2,
                    max_output_tokens=output_tokens,
                )
            else:
                answer_text = self.clients.chat(
                    messages,
                    model=self.settings.chat_model,
                    temperature=0.2,
                    max_output_tokens=output_tokens,
                )

            # Self-check (only on first attempt, only if enabled and context exists)
            if attempt == 0 and self.settings.enable_self_check and context:
                from .self_check import check_answer
                is_supported, feedback = check_answer(answer_text, context, self.clients)
                if is_supported:
                    logger.debug("Self-check passed on first attempt")
                    break
                logger.info("Self-check failed (attempt %d): %s", attempt + 1, feedback[:200])
                # Append feedback and retry
                messages.append({"role": "assistant", "content": answer_text})
                messages.append({"role": "user", "content": (
                    f"المدقق لقى ادعاءات غير مدعومة: {feedback}\n"
                    f"رجاءً عدّل الجواب واعتمد فقط على المقتطفات المرسلة."
                )})
                continue
            break

        answer_text = normalize_latex_delimiters(strip_html_tags(normalize_whitespace(answer_text)))

        return TutorAnswer(
            text=answer_text,
            sources=sources,
            image_extracted_markdowns=image_markdowns,
        )
