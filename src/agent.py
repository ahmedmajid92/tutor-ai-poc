from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Settings
from .openai_client import OpenAIClients
from .prompts import TUTOR_DEVELOPER_PROMPT_AR, USER_IMAGE_PROMPT_AR
from .rag_store import RagStore, RagHit
from .utils import normalize_whitespace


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
    image_extracted_markdown: str | None = None


class TutorAgent:
    def __init__(self, settings: Settings, clients: OpenAIClients, rag: RagStore):
        self.settings = settings
        self.clients = clients
        self.rag = rag

    def answer(
        self,
        user_text: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        image_bytes: bytes | None = None,
    ) -> TutorAnswer:
        chat_history = chat_history or []

        image_md: str | None = None
        combined_question = user_text.strip()

        if image_bytes:
            image_md = self.clients.ocr_image_to_markdown(image_bytes, USER_IMAGE_PROMPT_AR)
            image_md = normalize_whitespace(image_md)
            combined_question = combined_question + "\n\n[محتوى الصورة المرفقة]\n" + image_md

        # Retrieve textbook context
        hits = self.rag.search(combined_question, top_k=self.settings.top_k)
        context, sources = _build_context_block(hits, max_chars=self.settings.max_context_chars)

        user_payload = f"""مقتطفات من الكتاب (لازم تعتمد عليها وتذكر رقم الصفحة):
{context if context else "[لا يوجد مقتطفات مسترجعة]"}

سؤال الطالب:
{combined_question}
"""

        # Build messages for Responses API
        messages: list[dict[str, Any]] = [{"role": "developer", "content": TUTOR_DEVELOPER_PROMPT_AR}]

        # Add short history (last 6 messages)
        for m in chat_history[-6:]:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role not in ("user", "assistant"):
                role = "user"
            messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_payload})

        answer_text = self.clients.chat(messages, model=self.settings.chat_model, temperature=0.2, max_output_tokens=1400)
        answer_text = normalize_whitespace(answer_text)

        return TutorAnswer(text=answer_text, sources=sources, image_extracted_markdown=image_md)
