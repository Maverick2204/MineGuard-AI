"""Hybrid retrieval over regulation chunks: pgvector similarity + BM25, merged with reciprocal rank fusion."""

import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.db import connect

# BGE models are trained with this instruction prefix on queries (not on passages).
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
RRF_K = 60  # standard RRF constant (Cormack et al. 2009): damps the weight of the very top ranks
CANDIDATES = 20  # how many hits each retriever contributes before fusion


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Local sentence-transformers embedding model (no API cost)."""
    return HuggingFaceEmbeddings(
        model_name=get_settings().embedding_model,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": BGE_QUERY_PROMPT},
    )


@lru_cache
def get_vector_store() -> PGVector:
    """PGVector store holding the document chunks (JSONB metadata)."""
    s = get_settings()
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=s.collection_name,
        connection=s.sqlalchemy_url,
        use_jsonb=True,
    )


def tokenize(text: str) -> list[str]:
    """Lower-case word/number tokens for BM25; keeps decimals like 1.25 and chemical names like ch4."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


@dataclass
class Hit:
    """One retrieved chunk with its fused rank score."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge ranked id lists: score(id) = sum over lists of 1 / (k + rank). Highest score first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class BM25Index:
    """In-memory BM25 over every chunk in the collection, rebuilt when the chunk count changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: list[str] = []
        self._docs: dict[str, tuple[str, dict[str, Any]]] = {}
        self._bm25: BM25Okapi | None = None

    def _load(self) -> None:
        with connect() as conn:
            rows = conn.execute(
                "SELECT e.id, e.document, e.cmetadata FROM langchain_pg_embedding e "
                "JOIN langchain_pg_collection c ON c.uuid = e.collection_id WHERE c.name = %s ORDER BY e.id",
                (get_settings().collection_name,),
            ).fetchall()
        self._ids = [r[0] for r in rows]
        self._docs = {r[0]: (r[1], r[2]) for r in rows}
        self._bm25 = BM25Okapi([tokenize(r[1]) for r in rows]) if rows else None

    def refresh(self) -> None:
        """Force a reload (call after ingestion)."""
        with self._lock:
            self._load()

    def search(self, query: str, n: int) -> list[str]:
        """Top-n chunk ids by BM25 score (only chunks sharing at least one term)."""
        with self._lock:
            if self._bm25 is None:
                self._load()
            if self._bm25 is None:
                return []
            scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [self._ids[i] for i in order if scores[i] > 0]

    def get(self, chunk_id: str) -> tuple[str, dict[str, Any]]:
        """Text and metadata of one chunk."""
        return self._docs[chunk_id]


@lru_cache
def get_bm25() -> BM25Index:
    """Process-wide BM25 index."""
    return BM25Index()


def retrieve(query: str, k: int | None = None, mode: str | None = None) -> list[Hit]:
    """Return the top-k chunks for ``query``. mode 'vector' = pgvector only, 'hybrid' = vector + BM25 + RRF."""
    s = get_settings()
    k = k or s.retrieval_top_k
    mode = mode or s.retrieval_mode
    vec: list[tuple[Document, float]] = get_vector_store().similarity_search_with_score(query, k=CANDIDATES)
    if mode == "vector":
        return [Hit(str(d.id), d.page_content, d.metadata, 1.0 - dist) for d, dist in vec[:k]]

    bm25 = get_bm25()
    by_id = {str(d.id): (d.page_content, d.metadata) for d, _ in vec}
    fused = reciprocal_rank_fusion([list(by_id), bm25.search(query, CANDIDATES)])[:k]
    hits = []
    for chunk_id, score in fused:
        text, meta = by_id[chunk_id] if chunk_id in by_id else bm25.get(chunk_id)
        hits.append(Hit(chunk_id, text, meta, score))
    return hits
