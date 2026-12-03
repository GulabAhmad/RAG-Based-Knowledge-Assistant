"""
Part 5: FastAPI Backend for MedCore General Hospital RAG Knowledge Assistant
============================================================================
Exposes all 5 required endpoints with Pydantic validation, RBAC enforcement,
structured error handling, and CORS for Next.js frontend integration:
  - GET  /health   : Application & vector store status
  - POST /ask      : Submit question (dense / bm25 / hybrid, filters, citations, latency)
  - GET  /sources  : List authorized sources filtered by caller's RBAC role
  - POST /upload   : Admin-only authorized document upload & incremental indexing
  - GET  /metrics  : View chunking, retrieval, evaluation, and runtime metrics

Run locally:
    .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import PROJECT_ROOT, ROLE_HIERARCHY, get_allowed_roles, settings
from backend.app.embeddings import AzureFoundryEmbeddings
from backend.app.ingestion import (
    chunk_documents,
    load_metadata_manifest,
    load_single_document,
)
from backend.app.rag_pipeline import HospitalRAGPipeline
from backend.app.retriever import HospitalRetriever
from backend.app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    MetricsResponse,
    SourceItem,
    SourcesResponse,
    UploadResponse,
)
from backend.app.security import validate_user_role
from backend.app.vector_store import PersistentVectorStore


ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".md", ".txt", ".csv"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(
    title="MedCore General Hospital — RAG Knowledge Assistant API",
    description=(
        "Domain-specific Retrieval-Augmented Generation (RAG) API with Dense, BM25, "
        "and Hybrid RRF retrieval, chunk-level citation validation, abstention, and "
        "backend-enforced Role-Based Access Control (RBAC)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins) + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# APPLICATION STATE (Lazy Singleton Initialization)
# =============================================================================

class AppServices:
    def __init__(self) -> None:
        self.embedder = AzureFoundryEmbeddings()
        self.vector_store = PersistentVectorStore(
            persist_dir=settings.vector_store_dir,
            embedding_function=self.embedder,
        )
        self.retriever = HospitalRetriever(self.vector_store)
        self.rag_pipeline = HospitalRAGPipeline(self.retriever)
        self.runtime_stats: dict[str, Any] = {
            "total_queries": 0,
            "answered_queries": 0,
            "abstained_queries": 0,
            "blocked_queries": 0,
            "total_latency_ms": 0.0,
            "avg_latency_ms": 0.0,
            "uploaded_documents": 0,
        }


_services: Optional[AppServices] = None


def get_services() -> AppServices:
    global _services
    if _services is None:
        _services = AppServices()
    return _services


def _resolve_role(
    header_role: Optional[str],
    fallback_role: Optional[str] = None,
) -> str:
    raw = header_role or fallback_role or "public"
    try:
        return validate_user_role(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _load_json_if_exists(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# =============================================================================
# GLOBAL EXCEPTION HANDLER
# =============================================================================

@app.exception_handler(Exception)
async def unhandled_exception_handler(_request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error while processing your request.",
            "error_type": type(exc).__name__,
        },
    )


# =============================================================================
# 1. GET /health
# =============================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    svc = get_services()
    return HealthResponse(
        status="healthy",
        organization="MedCore General Hospital",
        model_provider="Azure AI Foundry",
        chat_model=settings.chat_deployment,
        embedding_model=settings.embedding_deployment,
        indexed_documents=svc.vector_store.total_documents,
        indexed_chunks=svc.vector_store.total_chunks,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        supported_roles=sorted(ROLE_HIERARCHY.keys()),
        supported_retrieval_modes=["dense", "bm25", "hybrid"],
    )


# =============================================================================
# 2. POST /ask
# =============================================================================

@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask_question(
    payload: AskRequest,
    x_user_role: Optional[str] = Header(default=None, alias="X-User-Role"),
) -> AskResponse:
    svc = get_services()
    effective_role = _resolve_role(x_user_role, payload.user_role)

    rag_result = svc.rag_pipeline.ask(
        question=payload.question,
        user_role=effective_role,
        retrieval_mode=payload.retrieval_mode,
        top_k=payload.top_k,
        category=payload.category,
        file_format=payload.file_format,
        status=payload.status,
        min_relevance_threshold=payload.min_relevance_threshold,
    )

    # Update runtime telemetry
    stats = svc.runtime_stats
    stats["total_queries"] += 1
    stats["total_latency_ms"] += rag_result.latency_ms
    stats["avg_latency_ms"] = round(
        stats["total_latency_ms"] / stats["total_queries"], 2
    )
    if rag_result.blocked:
        stats["blocked_queries"] += 1
    elif rag_result.abstained:
        stats["abstained_queries"] += 1
    else:
        stats["answered_queries"] += 1

    return AskResponse(**rag_result.to_dict())


# =============================================================================
# 3. GET /sources
# =============================================================================

@app.get("/sources", response_model=SourcesResponse, tags=["Documents"])
def list_authorized_sources(
    x_user_role: Optional[str] = Header(default=None, alias="X-User-Role"),
    user_role: Optional[str] = Query(default=None, description="Caller role if header omitted."),
    category: Optional[str] = Query(default=None),
    file_format: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
) -> SourcesResponse:
    effective_role = _resolve_role(x_user_role, user_role)
    allowed = get_allowed_roles(effective_role)

    manifest = load_metadata_manifest()
    authorized_items: list[SourceItem] = []

    for doc in manifest.get("documents", []):
        if str(doc.get("access_role", "public")).lower() not in allowed:
            continue
        if category and doc.get("category") != category:
            continue
        if file_format and doc.get("file_format") != file_format.lower().lstrip("."):
            continue
        if status and doc.get("status") != status.lower():
            continue
        authorized_items.append(SourceItem(**doc))

    return SourcesResponse(
        user_role=effective_role,
        allowed_access_roles=sorted(allowed),
        total_authorized_sources=len(authorized_items),
        categories=sorted({item.category for item in authorized_items}),
        file_formats=sorted({item.file_format for item in authorized_items}),
        sources=authorized_items,
    )


# =============================================================================
# 4. POST /upload (Admin-Only Authorized Document Upload & Incremental Indexing)
# =============================================================================

@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    category: str = Form(...),
    version: str = Form(default="1.0"),
    effective_date: str = Form(default="2026-03-01"),
    access_role: str = Form(default="staff"),
    owner_department: str = Form(default="Hospital Administration"),
    summary: str = Form(default="Uploaded hospital policy document."),
    x_user_role: Optional[str] = Header(default=None, alias="X-User-Role"),
) -> UploadResponse:
    # Enforce backend RBAC: ONLY admin may upload & index new documents
    effective_role = _resolve_role(x_user_role)
    if effective_role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Only users with 'admin' role are authorized to upload and index documents.",
        )

    # Validate target document access_role
    doc_access_role = _resolve_role(access_role)

    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(file.filename).name)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
        )

    safe_category = re.sub(r"[^a-zA-Z0-9_-]", "_", category.strip().lower())
    if not safe_category:
        raise HTTPException(status_code=400, detail="Category cannot be empty.")

    content_bytes = await file.read()
    if not content_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # Save uploaded document under data/documents/<category>/<safe_name>
    target_dir = settings.documents_dir / safe_category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name
    target_path.write_bytes(content_bytes)

    # Generate deterministic doc_id and update metadata manifest
    manifest = load_metadata_manifest()
    existing_ids = {d["doc_id"] for d in manifest.get("documents", [])}
    seq = len(existing_ids) + 1
    doc_id = f"MGH-UPL-{seq:03d}"
    while doc_id in existing_ids:
        seq += 1
        doc_id = f"MGH-UPL-{seq:03d}"

    rel_source = target_path.relative_to(PROJECT_ROOT).as_posix()
    new_entry = {
        "doc_id": doc_id,
        "title": title.strip(),
        "filename": safe_name,
        "source": rel_source,
        "category": safe_category,
        "file_format": ext.lstrip("."),
        "version": version.strip(),
        "effective_date": effective_date.strip(),
        "status": "active",
        "supersedes": None,
        "access_role": doc_access_role,
        "owner_department": owner_department.strip(),
        "summary": summary.strip(),
    }

    # Load, chunk, and incrementally index ONLY this new document
    svc = get_services()
    try:
        loaded_docs = load_single_document(target_path, new_entry)
        chunks = chunk_documents(
            loaded_docs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        sync_stats = svc.vector_store.sync_chunks(
            chunks,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except Exception as exc:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process or index uploaded document: {exc}",
        ) from exc

    # Persist manifest update only after indexing succeeds
    manifest["documents"].append(new_entry)
    manifest["total_documents"] = len(manifest["documents"])
    manifest["categories"] = sorted({d["category"] for d in manifest["documents"]})
    manifest["file_formats"] = sorted({d["file_format"] for d in manifest["documents"]})
    settings.metadata_manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    svc.runtime_stats["uploaded_documents"] += 1

    return UploadResponse(
        status="indexed",
        doc_id=doc_id,
        filename=safe_name,
        category=safe_category,
        access_role=doc_access_role,
        version=new_entry["version"],
        effective_date=new_entry["effective_date"],
        chunks_indexed=sync_stats["embedded_chunks"],
        total_chunks_in_store=sync_stats["total_chunks_in_store"],
        message=f"Successfully uploaded and indexed '{safe_name}' as {doc_id}.",
    )


# =============================================================================
# 5. GET /metrics
# =============================================================================

@app.get("/metrics", response_model=MetricsResponse, tags=["Evaluation"])
def get_metrics() -> MetricsResponse:
    svc = get_services()
    eval_dir = settings.evaluation_dir
    return MetricsResponse(
        status="ok",
        runtime_stats=dict(svc.runtime_stats),
        chunking_experiment=_load_json_if_exists(
            eval_dir / "chunking_experiment_results.json"
        ),
        retrieval_comparison=_load_json_if_exists(
            eval_dir / "retrieval_comparison_dev.json"
        ),
        full_evaluation=_load_json_if_exists(
            eval_dir / "full_evaluation_report.json"
        ),
    )
