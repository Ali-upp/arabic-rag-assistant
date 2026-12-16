"""فهرس FAISS لاسترجاع أقرب المقاطع للسؤال."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import faiss

from .loader import Chunk

if TYPE_CHECKING:
    from .embeddings import Embedder


@dataclass(frozen=True)
class Result:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None

    def add(self, chunks: list[Chunk]) -> None:
        """يضيف مقاطع جديدة للفهرس."""
        if not chunks:
            return
        vectors = self.embedder.embed_passages([c.text for c in chunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[Result]:
        """يرجع أقرب k مقاطع للسؤال، من الأقرب للأبعد."""
        if self.index is None or not self.chunks:
            return []
        k = min(k, len(self.chunks))
        query_vec = self.embedder.embed_query(query)
        scores, ids = self.index.search(query_vec, k)
        return [
            Result(chunk=self.chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]
