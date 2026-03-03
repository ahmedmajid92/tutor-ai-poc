from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from .arabic_utils import tokenize_arabic
from .config import Settings, SubjectConfig
from .openai_client import OpenAIClients
from .utils import chunk_text, normalize_whitespace

logger = logging.getLogger(__name__)

# Bump this whenever the tokenizer changes to force BM25 index rebuild.
BM25_INDEX_VERSION = 4


def _read_page_md_files(md_dir: Path) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    for p in sorted(md_dir.glob("page_*.md")):
        m = re.search(r"page_(\d+)", p.stem)
        if not m:
            continue
        page_num = int(m.group(1))
        text = p.read_text(encoding="utf-8")
        pages.append((page_num, text))
    return pages


@dataclass
class RagHit:
    text: str
    page: int
    score: float
    doc_id: str = ""
    chunk_index: int = -1


class RagStore:
    def __init__(self, settings: Settings, subject: SubjectConfig, clients: OpenAIClients):
        self.settings = settings
        self.subject = subject
        self.clients = clients
        self._client = chromadb.PersistentClient(path=str(subject.chroma_dir))
        self._collection = self._client.get_or_create_collection(name=subject.collection_name)

        # BM25 index (lazy loaded)
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[dict[str, Any]] = []
        self._load_bm25_if_exists()

        # Lazy chunk lookup for neighbor expansion
        self._chunk_lookup_cache: dict[str, dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    # BM25 persistence
    # ------------------------------------------------------------------

    def _load_bm25_if_exists(self) -> None:
        """Load persisted BM25 index from disk if available."""
        bm25_path = self.subject.bm25_index_path
        if bm25_path.exists():
            try:
                data = json.loads(bm25_path.read_text(encoding="utf-8"))
                stored_version = data.get("version", 1)
                if stored_version != BM25_INDEX_VERSION:
                    logger.warning(
                        "BM25 index version mismatch (got %s, need %s). "
                        "Rebuild required with --force.",
                        stored_version, BM25_INDEX_VERSION,
                    )
                    self._bm25 = None
                    self._bm25_corpus = []
                    return
                self._bm25_corpus = data.get("corpus", [])
                tokenized = [doc["tokens"] for doc in self._bm25_corpus]
                if tokenized:
                    self._bm25 = BM25Okapi(tokenized)
            except (json.JSONDecodeError, KeyError):
                self._bm25 = None
                self._bm25_corpus = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Arabic-aware tokenizer with normalization."""
        return tokenize_arabic(text)

    def _save_bm25(self) -> None:
        """Persist BM25 corpus to JSON."""
        self.subject.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": BM25_INDEX_VERSION, "corpus": self._bm25_corpus}
        self.subject.bm25_index_path.write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Chunk lookup for neighbor expansion
    # ------------------------------------------------------------------

    @property
    def _chunk_lookup(self) -> dict[str, dict[str, Any]]:
        """Lazily build a lookup from doc_id → BM25 corpus entry."""
        if self._chunk_lookup_cache is None:
            self._chunk_lookup_cache = {
                entry["id"]: entry for entry in self._bm25_corpus
            }
        return self._chunk_lookup_cache

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Dangerous: deletes all vectors in the collection."""
        self._client.delete_collection(name=self.subject.collection_name)
        self._collection = self._client.get_or_create_collection(name=self.subject.collection_name)
        self._bm25 = None
        self._bm25_corpus = []
        self._chunk_lookup_cache = None
        if self.subject.bm25_index_path.exists():
            self.subject.bm25_index_path.unlink()

    def build_from_ocr(self, *, force_rebuild: bool = False) -> None:
        """Build both vector (Chroma) and BM25 indices from OCR markdown pages."""
        md_dir = self.subject.ocr_md_dir
        if not md_dir.exists():
            raise FileNotFoundError(f"OCR markdown directory not found: {md_dir}")

        if force_rebuild:
            self.reset()

        pages = _read_page_md_files(md_dir)
        if not pages:
            raise RuntimeError(f"No OCR page md files found in: {md_dir}")

        # Create chunks
        docs: list[str] = []
        metadatas: list[dict[str, Any]] = []
        ids: list[str] = []
        bm25_corpus: list[dict[str, Any]] = []

        for page_num, md in pages:
            md = normalize_whitespace(md)
            md_text_only = re.sub(r"!\[\]\([^\)]*\)", "", md)
            chunks = chunk_text(md_text_only, max_chars=1400, overlap=200)
            for idx, ch in enumerate(chunks):
                ch = ch.strip()
                if not ch:
                    continue
                doc_id = f"p{page_num:04d}_c{idx:03d}"
                ids.append(doc_id)
                docs.append(ch)
                metadatas.append({
                    "page": page_num,
                    "chunk": idx,
                    "source": self.subject.source_tag,
                })
                bm25_corpus.append({
                    "id": doc_id,
                    "text": ch,
                    "page": page_num,
                    "chunk": idx,
                    "tokens": self._tokenize(ch),
                })

        # Vector index (Chroma) — batch embed and add
        batch_size = 64
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            embeds = self.clients.embed(batch_docs)
            self._collection.add(
                documents=batch_docs,
                embeddings=embeds,
                ids=batch_ids,
                metadatas=batch_meta,
            )

        # BM25 index
        self._bm25_corpus = bm25_corpus
        self._chunk_lookup_cache = None  # invalidate
        tokenized = [doc["tokens"] for doc in bm25_corpus]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._save_bm25()

    # ------------------------------------------------------------------
    # Search methods
    # ------------------------------------------------------------------

    def _search_vector(self, query: str, top_k: int, *, embedding: list[float] | None = None) -> list[tuple[str, RagHit]]:
        """Vector search via Chroma. Returns list of (doc_id, RagHit).

        If *embedding* is provided, uses it directly instead of calling the API.
        """
        q_embed = embedding or self.clients.embed([query])[0]
        res = self._collection.query(
            query_embeddings=[q_embed],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[tuple[str, RagHit]] = []
        for doc, meta, dist in zip(
            res.get("documents", [[]])[0],
            res.get("metadatas", [[]])[0],
            res.get("distances", [[]])[0],
        ):
            score = float(1.0 / (1.0 + dist)) if dist is not None else 0.0
            page = int(meta.get("page", -1))
            chunk_idx = int(meta.get("chunk", 0))
            doc_id = f"p{page:04d}_c{chunk_idx:03d}"
            hits.append((doc_id, RagHit(
                text=doc, page=page, score=score,
                doc_id=doc_id, chunk_index=chunk_idx,
            )))
        return hits

    def _search_bm25(self, query: str, top_k: int) -> list[tuple[str, RagHit]]:
        """BM25 keyword search. Returns list of (doc_id, RagHit)."""
        if self._bm25 is None or not self._bm25_corpus:
            return []
        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        hits: list[tuple[str, RagHit]] = []
        for rank_idx in ranked:
            if scores[rank_idx] <= 0:
                continue
            entry = self._bm25_corpus[rank_idx]
            hits.append((
                entry["id"],
                RagHit(
                    text=entry["text"], page=entry["page"],
                    score=float(scores[rank_idx]),
                    doc_id=entry["id"], chunk_index=entry["chunk"],
                ),
            ))
        return hits

    # ------------------------------------------------------------------
    # Neighbor expansion
    # ------------------------------------------------------------------

    def _find_last_chunk_of_page(self, page: int) -> str | None:
        """Find the last chunk ID of a given page, or None."""
        best_id: str | None = None
        best_chunk = -1
        for entry in self._bm25_corpus:
            if entry["page"] == page and entry["chunk"] > best_chunk:
                best_chunk = entry["chunk"]
                best_id = entry["id"]
        return best_id

    def _expand_neighbors(self, hits: list[RagHit], *, window: int = 1) -> list[RagHit]:
        """Include adjacent chunks for each hit. Crosses page boundaries."""
        if not self._chunk_lookup:
            return hits

        seen: set[str] = set()
        expanded: list[RagHit] = []

        for hit in hits:
            group: list[RagHit] = []
            for offset in range(-window, window + 1):
                neighbor_chunk = hit.chunk_index + offset
                if neighbor_chunk < 0:
                    # Cross page boundary: get last chunk of previous page
                    prev_page_id = self._find_last_chunk_of_page(hit.page - 1)
                    if prev_page_id and prev_page_id not in seen:
                        seen.add(prev_page_id)
                        entry = self._chunk_lookup[prev_page_id]
                        group.append(RagHit(
                            text=entry["text"],
                            page=entry["page"],
                            score=hit.score * 0.5,
                            doc_id=prev_page_id,
                            chunk_index=entry["chunk"],
                        ))
                    continue
                neighbor_id = f"p{hit.page:04d}_c{neighbor_chunk:03d}"
                if neighbor_id in seen:
                    continue
                seen.add(neighbor_id)
                if offset == 0:
                    group.append(hit)
                elif neighbor_id in self._chunk_lookup:
                    entry = self._chunk_lookup[neighbor_id]
                    group.append(RagHit(
                        text=entry["text"],
                        page=entry["page"],
                        score=hit.score * 0.5,
                        doc_id=neighbor_id,
                        chunk_index=entry["chunk"],
                    ))
                elif offset > 0:
                    # Cross page boundary: get first chunk of next page
                    next_page_id = f"p{hit.page + 1:04d}_c000"
                    if next_page_id in self._chunk_lookup and next_page_id not in seen:
                        seen.add(next_page_id)
                        entry = self._chunk_lookup[next_page_id]
                        group.append(RagHit(
                            text=entry["text"],
                            page=entry["page"],
                            score=hit.score * 0.5,
                            doc_id=next_page_id,
                            chunk_index=entry["chunk"],
                        ))
            # Sort group by (page, chunk_index) so text reads in order
            group.sort(key=lambda h: (h.page, h.chunk_index))
            expanded.extend(group)

        return expanded

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _rrf_fuse(
        self,
        vector_hit_lists: list[list[tuple[str, RagHit]]],
        bm25_hit_lists: list[list[tuple[str, RagHit]]],
        top_k: int,
    ) -> list[RagHit]:
        """Reciprocal Rank Fusion of per-query vector + BM25 hit lists.

        Each inner list is one query variant's results with proper per-query ranks.
        """
        w_vec = self.settings.hybrid_vector_weight   # default 0.7
        w_bm25 = 1.0 - w_vec                         # default 0.3
        k_rrf = 60  # RRF constant

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, RagHit] = {}

        for hits in vector_hit_lists:
            for rank, (doc_id, hit) in enumerate(hits):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + w_vec / (k_rrf + rank + 1)
                doc_map[doc_id] = hit

        for hits in bm25_hit_lists:
            for rank, (doc_id, hit) in enumerate(hits):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + w_bm25 / (k_rrf + rank + 1)
                if doc_id not in doc_map:
                    doc_map[doc_id] = hit

        sorted_ids = sorted(rrf_scores, key=lambda d: rrf_scores[d], reverse=True)[:top_k]
        results: list[RagHit] = []
        for doc_id in sorted_ids:
            hit = doc_map[doc_id]
            hit.score = rrf_scores[doc_id]
            results.append(hit)
        return results

    # ------------------------------------------------------------------
    # Public search — 3-stage pipeline
    # ------------------------------------------------------------------

    def search(self, query: str, *, top_k: int | None = None) -> list[RagHit]:
        """Hybrid search with optional multi-query expansion, reranking, and neighbor expansion."""
        top_k = top_k or self.settings.top_k
        fetch_k = top_k * 4  # fetch more candidates for fusion

        # Stage 1: Multi-query expansion
        if self.settings.enable_multi_query:
            from .query_expansion import expand_query
            queries = expand_query(
                query,
                clients=self.clients,
                cache_dir=self.subject.processed_dir / "query_cache",
                use_llm=True,
            )
            logger.debug("Multi-query expansion: %d variants", len(queries))
        else:
            queries = [query]

        # Stage 2: High-recall candidate retrieval across all variants
        # Batch all embeddings in a single API call (N queries → 1 embed call)
        all_embeddings = self.clients.embed(queries)

        vector_hit_lists: list[list[tuple[str, RagHit]]] = []
        bm25_hit_lists: list[list[tuple[str, RagHit]]] = []

        for q, emb in zip(queries, all_embeddings):
            vector_hit_lists.append(self._search_vector(q, fetch_k, embedding=emb))
            bm25_hit_lists.append(self._search_bm25(q, fetch_k))

        total_vec = sum(len(h) for h in vector_hit_lists)
        total_bm25 = sum(len(h) for h in bm25_hit_lists)
        logger.debug(
            "Candidates: %d vector, %d BM25 (across %d queries)",
            total_vec, total_bm25, len(queries),
        )

        # RRF fusion — pass more candidates to reranker
        rerank_pool_size = self.settings.rerank_top_n if self.settings.enable_llm_rerank else top_k
        fused = self._rrf_fuse(vector_hit_lists, bm25_hit_lists, rerank_pool_size)

        # Stage 3: Rerank
        if self.settings.enable_llm_rerank and len(fused) > top_k:
            from .reranker import rerank
            fused = rerank(
                fused, query,
                use_llm=True,
                clients=self.clients,
                cache_dir=self.subject.processed_dir / "rerank_cache",
                top_k=top_k,
            )
            logger.debug("LLM reranker selected %d hits", len(fused))
        else:
            fused = fused[:top_k]

        # Stage 4: Neighbor expansion
        expanded = self._expand_neighbors(fused, window=1)
        logger.debug("After neighbor expansion: %d hits", len(expanded))

        return expanded
