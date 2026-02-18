from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from .config import Settings, SubjectConfig
from .openai_client import OpenAIClients
from .utils import chunk_text, normalize_whitespace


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

    def _load_bm25_if_exists(self) -> None:
        """Load persisted BM25 index from disk if available."""
        bm25_path = self.subject.bm25_index_path
        if bm25_path.exists():
            try:
                data = json.loads(bm25_path.read_text(encoding="utf-8"))
                self._bm25_corpus = data.get("corpus", [])
                tokenized = [doc["tokens"] for doc in self._bm25_corpus]
                if tokenized:
                    self._bm25 = BM25Okapi(tokenized)
            except (json.JSONDecodeError, KeyError):
                self._bm25 = None
                self._bm25_corpus = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace tokenizer suitable for Arabic text in a POC."""
        return text.strip().split()

    def _save_bm25(self) -> None:
        """Persist BM25 corpus to JSON."""
        self.subject.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"corpus": self._bm25_corpus}
        self.subject.bm25_index_path.write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )

    def reset(self) -> None:
        """Dangerous: deletes all vectors in the collection."""
        self._client.delete_collection(name=self.subject.collection_name)
        self._collection = self._client.get_or_create_collection(name=self.subject.collection_name)
        self._bm25 = None
        self._bm25_corpus = []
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
        tokenized = [doc["tokens"] for doc in bm25_corpus]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._save_bm25()

    # ------------------------------------------------------------------
    # Search methods
    # ------------------------------------------------------------------

    def _search_vector(self, query: str, top_k: int) -> list[tuple[str, RagHit]]:
        """Vector search via Chroma. Returns list of (doc_id, RagHit)."""
        q_embed = self.clients.embed([query])[0]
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
            doc_id = f"p{meta.get('page', 0):04d}_c{meta.get('chunk', 0):03d}"
            hits.append((doc_id, RagHit(text=doc, page=int(meta.get("page", -1)), score=score)))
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
                RagHit(text=entry["text"], page=entry["page"], score=float(scores[rank_idx])),
            ))
        return hits

    def search(self, query: str, *, top_k: int | None = None) -> list[RagHit]:
        """Hybrid search: Reciprocal Rank Fusion of vector + BM25."""
        top_k = top_k or self.settings.top_k
        fetch_k = top_k * 3  # fetch more candidates for fusion

        vector_hits = self._search_vector(query, fetch_k)
        bm25_hits = self._search_bm25(query, fetch_k)

        w_vec = self.settings.hybrid_vector_weight   # default 0.6
        w_bm25 = 1.0 - w_vec                         # default 0.4
        k_rrf = 60  # RRF constant

        # Reciprocal Rank Fusion
        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, RagHit] = {}

        for rank, (doc_id, hit) in enumerate(vector_hits):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + w_vec / (k_rrf + rank + 1)
            doc_map[doc_id] = hit

        for rank, (doc_id, hit) in enumerate(bm25_hits):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + w_bm25 / (k_rrf + rank + 1)
            if doc_id not in doc_map:
                doc_map[doc_id] = hit

        # Sort by fused score, return top_k
        sorted_ids = sorted(rrf_scores, key=lambda d: rrf_scores[d], reverse=True)[:top_k]
        results: list[RagHit] = []
        for doc_id in sorted_ids:
            hit = doc_map[doc_id]
            hit.score = rrf_scores[doc_id]
            results.append(hit)
        return results
