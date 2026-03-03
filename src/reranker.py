"""LLM-based reranker with deterministic fallback."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from .rag_store import RagHit

logger = logging.getLogger(__name__)

_MAX_SNIPPET = 500  # chars per passage sent to reranker


def _deterministic_rerank(hits: list[RagHit], top_k: int) -> list[RagHit]:
    """Fallback: return hits in existing RRF score order (already sorted)."""
    return hits[:top_k]


def _extract_json_array(text: str) -> list[int] | None:
    """Robustly extract a JSON int array from LLM output."""
    if not text or not text.strip():
        return None
    # Try to find a JSON array anywhere in the text
    m = re.search(r"\[[\d,\s]+\]", text)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
        if isinstance(arr, list) and all(isinstance(x, int) for x in arr):
            return arr
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _llm_rerank(
    hits: list[RagHit],
    query: str,
    clients: "OpenAIClients",
    cache_dir: Path,
    top_k: int,
) -> list[RagHit]:
    """Use an LLM to score relevance of each candidate hit to the query."""
    if not hits:
        return hits

    # Build cache key from query + hit doc_ids
    key_material = query + "|" + ",".join(h.doc_id for h in hits)
    cache_key = hashlib.sha1(key_material.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"rerank_{cache_key}.json"

    if cache_file.exists():
        try:
            order = json.loads(cache_file.read_text(encoding="utf-8"))
            id_to_hit = {h.doc_id: h for h in hits}
            return [id_to_hit[did] for did in order if did in id_to_hit][:top_k]
        except (json.JSONDecodeError, ValueError, KeyError):
            pass

    # Build compact prompt with numbered passages (truncated)
    passages = "\n".join(
        f"[{i}] (ص{h.page}): {h.text[:_MAX_SNIPPET]}"
        for i, h in enumerate(hits)
    )
    prompt = (
        f"سؤال الطالب: \"{query}\"\n\n"
        f"رتّب المقتطفات التالية حسب الأهمية للسؤال (الأهم أولاً).\n"
        f"رد فقط بـ JSON array من أرقام المقتطفات. مثال: [2,0,5,1,3,4]\n\n"
        f"{passages}"
    )
    try:
        resp = clients.chat(
            [{"role": "user", "content": prompt}],
            model="gpt-5-mini",
            temperature=0.0,
        )
        indices = _extract_json_array(resp)
        if indices is not None:
            reranked = [hits[i] for i in indices if 0 <= i < len(hits)]
            # Cache the result
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps([h.doc_id for h in reranked], ensure_ascii=False),
                encoding="utf-8",
            )
            logger.debug("LLM reranker: reordered %d -> %d hits", len(hits), len(reranked))
            return reranked[:top_k]
        else:
            logger.warning("LLM reranker: no valid JSON array in response: %.200s", resp)
    except Exception:
        logger.warning("LLM rerank failed, falling back to deterministic", exc_info=True)

    return _deterministic_rerank(hits, top_k)


def rerank(
    hits: list[RagHit],
    query: str,
    *,
    use_llm: bool = False,
    clients: "OpenAIClients | None" = None,
    cache_dir: Path | None = None,
    top_k: int = 6,
) -> list[RagHit]:
    """Rerank candidate hits by relevance to *query*.

    When *use_llm* is True, uses an LLM to judge passage relevance (cached).
    Otherwise, returns hits in their existing score order.
    """
    if use_llm and clients is not None and cache_dir is not None:
        return _llm_rerank(hits, query, clients, cache_dir, top_k)
    return _deterministic_rerank(hits, top_k)
