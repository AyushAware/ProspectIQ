"""Hybrid retriever: BM25 + dense (Qdrant), fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from prospectiq.config import Settings, get_settings
from prospectiq.ingest.models import Chunk
from prospectiq.logging_utils import get_logger
from prospectiq.retrieval.embed import Embedder, Reranker, get_embedder, get_reranker

log = get_logger(__name__)
Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
RRF_K = 60
_TOKEN = re.compile(r"\w+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "will",
        "with",
        "we",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion over ranked lists of ids."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        collection: str = "chunks",
        use_reranker: bool = True,
    ):
        self.settings = settings or get_settings()
        s = self.settings
        self.embedder = embedder or get_embedder(s.embedding_backend, s.embedding_model)
        self.reranker = (
            reranker
            if reranker is not None
            else (get_reranker(s.reranker_backend, s.reranker_model) if use_reranker else None)
        )
        if s.qdrant_url:
            self.client = QdrantClient(url=s.qdrant_url)
        else:
            self.client = QdrantClient(location=":memory:")
        self.collection = f"{collection}_{self.embedder.dim}"
        self.chunks: dict[str, Chunk] = {}
        self._bm25: dict[str, tuple[BM25Okapi, list[str]]] = {}
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            )

    # ---- indexing -------------------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed_documents([c.index_text for c in chunks])
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)),
                vector=[float(x) for x in vec],
                payload={"chunk_id": c.id, "doc_id": c.doc_id, "section": c.section},
            )
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)
        for c in chunks:
            self.chunks[c.id] = c
        for doc_id in {c.doc_id for c in chunks}:
            self._bm25.pop(doc_id, None)

    def _bm25_for(self, doc_id: str) -> tuple[BM25Okapi, list[str]]:
        if doc_id not in self._bm25:
            ids = [cid for cid, c in self.chunks.items() if c.doc_id == doc_id]
            corpus = [tokenize(self.chunks[cid].index_text) or ["_"] for cid in ids]
            self._bm25[doc_id] = (BM25Okapi(corpus), ids)
        return self._bm25[doc_id]

    # ---- search ---------------------------------------------------------------------
    def _filter(self, doc_id: str, section: str | None) -> Filter:
        must = [FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        if section:
            must.append(FieldCondition(key="section", match=MatchValue(value=section)))
        return Filter(must=must)

    def dense(self, query: str, doc_id: str, n: int, section: str | None = None) -> list[str]:
        result = self.client.query_points(
            self.collection,
            query=[float(x) for x in self.embedder.embed_query(query)],
            query_filter=self._filter(doc_id, section),
            limit=n,
            with_payload=True,
        )
        return [p.payload["chunk_id"] for p in result.points]

    def bm25(self, query: str, doc_id: str, n: int, section: str | None = None) -> list[str]:
        index, ids = self._bm25_for(doc_id)
        if not ids:
            return []
        scores = index.get_scores(tokenize(query))
        ranked = sorted(zip(ids, scores, strict=True), key=lambda x: -x[1])
        if section:
            ranked = [r for r in ranked if self.chunks[r[0]].section == section]
        return [cid for cid, score in ranked[:n] if score > 0]

    def search(
        self,
        query: str,
        doc_id: str,
        k: int | None = None,
        section: str | None = None,
        mode: Mode = "hybrid_rerank",
    ) -> list[Hit]:
        k = k or self.settings.top_k
        n = self.settings.hybrid_candidates
        ranks: dict[str, dict[str, int]] = {}
        lists: list[list[str]] = []
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            lists.append(self.dense(query, doc_id, n, section))
            for r, cid in enumerate(lists[-1], 1):
                ranks.setdefault(cid, {})["dense"] = r
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            lists.append(self.bm25(query, doc_id, n, section))
            for r, cid in enumerate(lists[-1], 1):
                ranks.setdefault(cid, {})["bm25"] = r
        fused = sorted(rrf(lists).items(), key=lambda x: -x[1])[:n]
        hits = [Hit(self.chunks[cid], score, ranks.get(cid, {})) for cid, score in fused]
        if mode == "hybrid_rerank" and self.reranker is not None and hits:
            scores = self.reranker.score(query, [h.chunk.text[:2000] for h in hits])
            for h, s in zip(hits, scores, strict=True):
                h.score = s
            hits.sort(key=lambda h: -h.score)
        return hits[:k]
