from __future__ import annotations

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
        # 3) RAG retrieval
        # ------------------------------------------------------------------
        hits = self.rag.search(combined_question, top_k=self.settings.top_k)
        context, sources = _build_context_block(hits, max_chars=self.settings.max_context_chars)

        # ------------------------------------------------------------------
        # 4) Build messages for the Responses API
        # ------------------------------------------------------------------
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
        # 5) Model routing: images → vision model, otherwise text-only
        # ------------------------------------------------------------------
        if image_data_urls:
            answer_text = self.clients.vision_chat(
                messages,
                image_data_urls,
                model=self.settings.effective_vision_model,
                temperature=0.2,
                max_output_tokens=1400,
            )
        else:
            answer_text = self.clients.chat(
                messages,
                model=self.settings.chat_model,
                temperature=0.2,
                max_output_tokens=1400,
            )

        answer_text = normalize_latex_delimiters(strip_html_tags(normalize_whitespace(answer_text)))

        return TutorAnswer(
            text=answer_text,
            sources=sources,
            image_extracted_markdowns=image_markdowns,
        )
