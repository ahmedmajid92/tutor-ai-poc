"""Multi-query expansion: rule-based + optional LLM rewriting."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from .arabic_utils import normalize_arabic

logger = logging.getLogger(__name__)

# Common Iraqi/Arabic question words to strip for keyword-focused variants.
_QUESTION_WORDS = [
    "شنو", "شلون", "ليش", "ماكو", "اكو", "شني", "منو",
    "هل", "كيف", "لماذا", "ماذا", "أين", "وين", "متى",
]


def _rule_based_variants(query: str) -> list[str]:
    """Generate query variants via deterministic rules (zero LLM cost)."""
    variants = [query]

    # Variant: Arabic-normalized form
    normalized = normalize_arabic(query)
    if normalized != query:
        variants.append(normalized)

    # Variant: question-word-stripped (keyword focus)
    stripped = query
    for w in _QUESTION_WORDS:
        stripped = stripped.replace(w, "").strip()
    # Collapse extra whitespace
    stripped = " ".join(stripped.split())
    if stripped and stripped != query and len(stripped) > 3:
        variants.append(stripped)

    # Deduplicate preserving order
    return list(dict.fromkeys(variants))


def _llm_variants(query: str, clients: "OpenAIClients", cache_dir: Path) -> list[str]:
    """Use LLM to generate 2-3 rephrasings of the query. Results are cached."""
    cache_key = hashlib.sha1(f"multiquery_v3:{query}".encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"mq_{cache_key}.json"

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, list):
                return cached[:4]
        except (json.JSONDecodeError, ValueError):
            pass

    prompt = (
        "أنت مساعد بحث. مهمتك توليد صياغات بحث مختلفة للسؤال التالي تساعد بالبحث في كتاب مدرسي عراقي.\n"
        "مهم جداً: غيّر شكل الكلمات المفتاحية (بدون حروف جر، بدون ال التعريف، مع ال التعريف، بصيغة مختلفة).\n"
        "مثال: اذا السؤال فيه 'للسويداء' → وّلد صياغات فيها 'السويداء' و 'سويداء' و 'نسيج السويداء'.\n"
        "مثال: اذا السؤال فيه 'بالميتوكوندريا' → وّلد 'الميتوكوندريا' و 'ميتوكوندريا'.\n"
        "أعط 4 صياغات مختلفة. رد بصيغة JSON array فقط (بدون شرح).\n"
        f"السؤال: {query}"
    )
    try:
        resp = clients.chat(
            [{"role": "user", "content": prompt}],
            model="gpt-5-mini",
            temperature=0.3,
        )
        # Robustly extract JSON array from response
        resp_clean = resp.strip()
        m = re.search(r"\[[\s\S]*?\]", resp_clean)
        if m:
            resp_clean = m.group(0)
        variants = json.loads(resp_clean)
        if isinstance(variants, list):
            result = [str(v) for v in variants[:4]]
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(result, ensure_ascii=False), encoding="utf-8"
            )
            return result
    except (json.JSONDecodeError, ValueError, Exception):
        logger.warning("Failed to parse LLM query variants, skipping", exc_info=True)

    return []


def expand_query(
    query: str,
    *,
    clients: "OpenAIClients | None" = None,
    cache_dir: Path | None = None,
    use_llm: bool = False,
) -> list[str]:
    """Return a list of query variants (always includes the original).

    Parameters
    ----------
    query : str
        The original student question.
    clients : OpenAIClients, optional
        Required only when *use_llm* is True.
    cache_dir : Path, optional
        Directory for caching LLM-generated variants.
    use_llm : bool
        Whether to call an LLM for additional rephrasings.
    """
    variants = _rule_based_variants(query)

    if use_llm and clients is not None and cache_dir is not None:
        llm_vars = _llm_variants(query, clients, cache_dir)
        variants.extend(llm_vars)

    # Final dedup
    return list(dict.fromkeys(variants))
