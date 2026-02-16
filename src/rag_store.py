from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from .config import Settings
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
    def __init__(self, settings: Settings, clients: OpenAIClients):
        self.settings = settings
        self.clients = clients
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = self._client.get_or_create_collection(name=settings.collection_name)

    def reset(self) -> None:
        """Dangerous: deletes all vectors in the collection."""
        self._client.delete_collection(name=self.settings.collection_name)
        self._collection = self._client.get_or_create_collection(name=self.settings.collection_name)

    def build_from_ocr(self, *, force_rebuild: bool = False) -> None:
        """Build/refresh index from OCR markdown pages in processed_dir/ocr_md."""
        md_dir = self.settings.processed_dir / "ocr_md"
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

        for page_num, md in pages:
            md = normalize_whitespace(md)

            # Remove the embedded image markdown if any (we keep text for embeddings)
            md_text_only = re.sub(r"!\[\]\([^\)]*\)", "", md)

            # Chunk the page text
            chunks = chunk_text(md_text_only, max_chars=1400, overlap=200)
            for idx, ch in enumerate(chunks):
                ch = ch.strip()
                if not ch:
                    continue
                doc_id = f"p{page_num:04d}_c{idx:03d}"
                ids.append(doc_id)
                docs.append(ch)
                metadatas.append(
                    {
                        "page": page_num,
                        "chunk": idx,
                        "source": "biology_6_sci_textbook",
                    }
                )

        # Compute embeddings in batches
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

    def search(self, query: str, *, top_k: int | None = None) -> list[RagHit]:
        top_k = top_k or self.settings.top_k
        q_embed = self.clients.embed([query])[0]
        res = self._collection.query(
            query_embeddings=[q_embed],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[RagHit] = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            # Chroma uses distance; convert to similarity-ish score
            score = float(1.0 / (1.0 + dist)) if dist is not None else 0.0
            hits.append(RagHit(text=doc, page=int(meta.get("page", -1)), score=score))

        # Sort best-first
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits
