"""Self-check: verify that a tutor answer is supported by provided excerpts."""
from __future__ import annotations

import logging

from .openai_client import OpenAIClients

logger = logging.getLogger(__name__)

_SELF_CHECK_PROMPT = """أنت مدقق جودة. راجع هل الجواب التالي مدعوم بالمقتطفات المرفقة.

المقتطفات:
{context}

الجواب:
{answer}

اذا الجواب مدعوم بالكامل (معلومات مباشرة أو استنتاجات منطقية واضحة من المقتطفات)، رد بسطر واحد فقط: SUPPORTED
اذا يوجد ادعاءات غير مدعومة، رد بـ: UNSUPPORTED
ثم اكتب بسطر جديد الادعاءات غير المدعومة بشكل مختصر.
"""


def check_answer(
    answer_text: str,
    context: str,
    clients: OpenAIClients,
) -> tuple[bool, str]:
    """Check whether *answer_text* is supported by *context*.

    Returns ``(is_supported, feedback)``.  When supported, feedback is empty.
    """
    prompt = _SELF_CHECK_PROMPT.format(context=context, answer=answer_text)
    try:
        resp = clients.chat(
            [{"role": "user", "content": prompt}],
            model="o3-mini",
            temperature=0.0,
        )
    except Exception:
        logger.warning("Self-check LLM call failed, assuming supported", exc_info=True)
        return True, ""

    first_line = resp.strip().split("\n")[0].strip()
    if "SUPPORTED" in first_line and "UNSUPPORTED" not in first_line:
        return True, ""
    return False, resp
