"""
Part 3: Advanced Retrieval Engine — Dense, BM25 Keyword, and Hybrid RRF
=======================================================================
Implements:
  1. Dense Vector Search (Azure `text-embedding-3-large` cosine similarity)
  2. BM25 Keyword Search (`rank_bm25.BM25Okapi` with code-preserving tokenizer)
  3. Hybrid Search using Reciprocal Rank Fusion (RRF, k=60)

Security & Filtering Guarantees:
  - Role-Based Access Control (RBAC) is ALWAYS enforced BEFORE retrieval/scoring.
  - Supports metadata filtering: `category`, `file_format`, `status`, `doc_id`.
  - Supports configurable `top_k` and `min_relevance_threshold`.
  - Calibrated relevance score in [0, 1] across all three modes so irrelevant
    or out-of-domain queries cleanly fail the relevance threshold.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from backend.app.config import get_allowed_roles, settings
from backend.app.vector_store import PersistentVectorStore

RetrievalMode = Literal["dense", "bm25", "hybrid"]

# Preserve hyphenated policy/service codes (e.g. MGH-CLN-001, DIFF-NGT, ADM-202)
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
        "to", "was", "were", "will", "with", "what", "which", "who", "how",
        "does", "do", "can", "should", "must", "this", "these", "those",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Domain-aware tokenizer that preserves alphanumeric codes (DIFF-NGT, ADM-202,
    MGH-CLN-001, N95) AND also indexes split sub-tokens so both exact codes and
    partial terms match cleanly.
    """
    raw_tokens = _TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def _normalize_bm25_score(raw_score: float, k_sat: float = 4.0) -> float:
    """Monotonically map non-negative BM25 score into [0, 1) without min-max inflation."""
    if raw_score <= 0.0:
        return 0.0
    return float(raw_score / (raw_score + k_sat))


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    document: Document
    relevance_score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    retrieval_mode: str = "hybrid"

    def to_dict(self) -> dict[str, Any]:
        meta = self.document.metadata
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": meta.get("filename"),
            "title": meta.get("title"),
            "source": meta.get("source"),
            "category": meta.get("category"),
            "file_format": meta.get("file_format"),
            "version": meta.get("version"),
            "effective_date": meta.get("effective_date"),
            "status": meta.get("status"),
            "access_role": meta.get("access_role"),
            "relevance_score": round(self.relevance_score, 4),
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 6),
            "snippet": self.document.page_content[:360],
        }


@dataclass
class RetrievalResponse:
    query: str
    mode: RetrievalMode
    user_role: str
    top_k: int
    min_relevance_threshold: float
    filters_applied: dict[str, Any]
    latency_ms: float
    results: list[RetrievedChunk] = field(default_factory=list)
    total_candidates_before_threshold: int = 0


class HospitalRetriever:
    """Unified Dense, BM25, and Hybrid (RRF) retriever with pre-retrieval RBAC."""

    def __init__(
        self,
        vector_store: PersistentVectorStore,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def _build_filters(
        self,
        user_role: str,
        category: Optional[str] = None,
        file_format: Optional[str] = None,
        status: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> dict[str, Any]:
        allowed_roles = get_allowed_roles(user_role)
        filters: dict[str, Any] = {"allowed_roles": allowed_roles}
        if category:
            filters["category"] = category
        if file_format:
            filters["file_format"] = file_format.lower().lstrip(".")
        if status:
            filters["status"] = status.lower()
        if doc_id:
            filters["doc_id"] = doc_id
        return filters

    # -------------------------------------------------------------------------
    # 1. Dense Vector Search
    # -------------------------------------------------------------------------

    def _dense_search(
        self,
        query: str,
        k: int,
        filters: dict[str, Any],
        query_vector: Optional[list[float]] = None,
    ) -> list[tuple[Document, float]]:
        if query_vector is not None:
            return self.vector_store.similarity_search_with_score_by_vector(
                query_vector, k=k, filter=filters
            )
        return self.vector_store.similarity_search_with_relevance_scores(
            query, k=k, filter=filters
        )

    # -------------------------------------------------------------------------
    # 2. BM25 Keyword Search (Pre-filtered by RBAC + Metadata)
    # -------------------------------------------------------------------------

    def _bm25_search(
        self,
        query: str,
        k: int,
        filters: dict[str, Any],
    ) -> list[tuple[Document, float, float]]:
        """Return list of (Document, normalized_score, raw_bm25_score)."""
        authorized_docs = self.vector_store.get_filtered_documents(filters)
        if not authorized_docs:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        corpus_tokens = [
            tokenize_for_bm25(
                f"{d.metadata.get('title', '')} {d.metadata.get('doc_id', '')} {d.page_content}"
            )
            for d in authorized_docs
        ]
        bm25 = BM25Okapi(corpus_tokens)
        raw_scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(authorized_docs)),
            key=lambda i: float(raw_scores[i]),
            reverse=True,
        )[:k]

        results: list[tuple[Document, float, float]] = []
        for idx in ranked_indices:
            raw = float(raw_scores[idx])
            if raw <= 0.0:
                continue
            norm = _normalize_bm25_score(raw)
            results.append((authorized_docs[idx], norm, raw))
        return results

    # -------------------------------------------------------------------------
    # 3. Unified Retrieve API (Dense | BM25 | Hybrid RRF)
    # -------------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = settings.default_top_k,
        user_role: str = "public",
        category: Optional[str] = None,
        file_format: Optional[str] = None,
        status: Optional[str] = None,
        doc_id: Optional[str] = None,
        min_relevance_threshold: float = settings.min_relevance_threshold,
        query_vector: Optional[list[float]] = None,
    ) -> RetrievalResponse:
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(
                f"Invalid retrieval mode '{mode}'. Must be 'dense', 'bm25', or 'hybrid'."
            )
        if top_k < 1 or top_k > 20:
            raise ValueError("top_k must be between 1 and 20.")

        t0 = time.perf_counter()
        filters = self._build_filters(
            user_role=user_role,
            category=category,
            file_format=file_format,
            status=status,
            doc_id=doc_id,
        )

        candidates: list[RetrievedChunk] = []

        if mode == "dense":
            dense_hits = self._dense_search(
                query, k=top_k, filters=filters, query_vector=query_vector
            )
            for doc, score in dense_hits:
                candidates.append(
                    RetrievedChunk(
                        chunk_id=str(doc.metadata["chunk_id"]),
                        doc_id=str(doc.metadata.get("doc_id", "")),
                        document=doc,
                        relevance_score=score,
                        dense_score=score,
                        retrieval_mode="dense",
                    )
                )

        elif mode == "bm25":
            bm25_hits = self._bm25_search(query, k=top_k, filters=filters)
            for doc, norm_score, raw_score in bm25_hits:
                candidates.append(
                    RetrievedChunk(
                        chunk_id=str(doc.metadata["chunk_id"]),
                        doc_id=str(doc.metadata.get("doc_id", "")),
                        document=doc,
                        relevance_score=norm_score,
                        bm25_score=raw_score,
                        retrieval_mode="bm25",
                    )
                )

        else:  # hybrid (Reciprocal Rank Fusion)
            pool_k = max(top_k * 3, 15)
            dense_hits = self._dense_search(
                query, k=pool_k, filters=filters, query_vector=query_vector
            )
            bm25_hits = self._bm25_search(query, k=pool_k, filters=filters)

            fused: dict[str, RetrievedChunk] = {}

            for rank, (doc, d_score) in enumerate(dense_hits, start=1):
                cid = str(doc.metadata["chunk_id"])
                rrf_contrib = self.dense_weight / (self.rrf_k + rank)
                fused[cid] = RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(doc.metadata.get("doc_id", "")),
                    document=doc,
                    relevance_score=d_score,
                    dense_score=d_score,
                    bm25_score=0.0,
                    rrf_score=rrf_contrib,
                    retrieval_mode="hybrid",
                )

            for rank, (doc, bm25_norm, bm25_raw) in enumerate(bm25_hits, start=1):
                cid = str(doc.metadata["chunk_id"])
                rrf_contrib = self.bm25_weight / (self.rrf_k + rank)
                if cid in fused:
                    entry = fused[cid]
                    entry.bm25_score = bm25_raw
                    entry.rrf_score += rrf_contrib
                    # Calibrated relevance combines semantic + lexical evidence
                    entry.relevance_score = max(entry.dense_score, bm25_norm)
                else:
                    fused[cid] = RetrievedChunk(
                        chunk_id=cid,
                        doc_id=str(doc.metadata.get("doc_id", "")),
                        document=doc,
                        relevance_score=bm25_norm,
                        dense_score=0.0,
                        bm25_score=bm25_raw,
                        rrf_score=rrf_contrib,
                        retrieval_mode="hybrid",
                    )

            candidates = sorted(
                fused.values(),
                key=lambda item: (item.rrf_score, item.relevance_score),
                reverse=True,
            )[:top_k]

        total_before = len(candidates)
        filtered_results = [
            c for c in candidates if c.relevance_score >= min_relevance_threshold
        ]
        latency_ms = (time.perf_counter() - t0) * 1000

        serializable_filters = {
            k: sorted(v) if isinstance(v, set) else v for k, v in filters.items()
        }

        return RetrievalResponse(
            query=query,
            mode=mode,
            user_role=user_role,
            top_k=top_k,
            min_relevance_threshold=min_relevance_threshold,
            filters_applied=serializable_filters,
            latency_ms=round(latency_ms, 2),
            results=filtered_results,
            total_candidates_before_threshold=total_before,
        )
