"""
Pydantic v2 Request & Response Schemas for the FastAPI RAG Backend.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    organization: str
    model_provider: str
    chat_model: str
    embedding_model: str
    indexed_documents: int
    indexed_chunks: int
    chunk_size: int
    chunk_overlap: int
    supported_roles: list[str]
    supported_retrieval_modes: list[str]


class AskRequest(BaseModel):
    question: str = Field(..., description="Natural-language hospital policy question.")
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = Field(
        default="hybrid", description="Retrieval strategy: dense, bm25, or hybrid (RRF)."
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve.")
    category: Optional[str] = Field(default=None, description="Optional category filter.")
    file_format: Optional[str] = Field(
        default=None, description="Optional file format filter (pdf, docx, md, csv)."
    )
    status: Optional[Literal["active", "superseded"]] = Field(
        default=None, description="Optional policy status filter."
    )
    min_relevance_threshold: float = Field(
        default=0.25, ge=0.0, le=1.0, description="Minimum relevance score cutoff."
    )
    user_role: Optional[Literal["public", "staff", "admin"]] = Field(
        default=None,
        description="Optional role override (X-User-Role header takes precedence when supplied).",
    )


class CitationResponse(BaseModel):
    label: str
    chunk_id: str
    doc_id: str
    filename: str
    title: str
    category: str
    version: str
    effective_date: str
    status: str
    access_role: str
    relevance_score: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    blocked: bool
    blocked_reason: Optional[str] = None
    citation_valid: bool
    citation_validation_note: str
    cited_labels: list[str]
    citations: list[CitationResponse]
    retrieved_chunks: list[dict[str, Any]]
    retrieval_mode: str
    user_role: str
    top_k: int
    latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    model: str
    error: Optional[str] = None


class SourceItem(BaseModel):
    doc_id: str
    title: str
    filename: str
    source: str
    category: str
    file_format: str
    version: str
    effective_date: str
    status: str
    supersedes: Optional[str] = None
    access_role: str
    owner_department: str
    summary: str


class SourcesResponse(BaseModel):
    user_role: str
    allowed_access_roles: list[str]
    total_authorized_sources: int
    categories: list[str]
    file_formats: list[str]
    sources: list[SourceItem]


class UploadResponse(BaseModel):
    status: str
    doc_id: str
    filename: str
    category: str
    access_role: str
    version: str
    effective_date: str
    chunks_indexed: int
    total_chunks_in_store: int
    message: str


class MetricsResponse(BaseModel):
    status: str
    runtime_stats: dict[str, Any]
    chunking_experiment: Optional[dict[str, Any]] = None
    retrieval_comparison: Optional[dict[str, Any]] = None
    full_evaluation: Optional[dict[str, Any]] = None
