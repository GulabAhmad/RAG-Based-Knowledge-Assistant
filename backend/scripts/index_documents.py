"""
Part 2: Production Document Indexing & Persistent Reuse Verification Script
===========================================================================
1. Loads all 30 MedCore General Hospital documents with LangChain loaders.
2. Chunks using the selected RecursiveCharacterTextSplitter configuration.
3. Syncs into the persistent vector store (`data/vector_store/`).
4. Runs a SECOND sync pass to demonstrate reusing the persisted index with
   ZERO re-embedding API calls for unchanged documents.
5. Demonstrates sample similarity search with preserved metadata & RBAC filtering.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_allowed_roles, settings
from backend.app.embeddings import AzureFoundryEmbeddings
from backend.app.ingestion import chunk_documents, load_all_documents
from backend.app.vector_store import PersistentVectorStore


def build_and_verify_index(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> None:
    cs = chunk_size or settings.chunk_size
    co = chunk_overlap or settings.chunk_overlap

    print(f"=== Pass 1: Initial Sync (chunk_size={cs}, chunk_overlap={co}) ===")
    docs = load_all_documents()
    chunks = chunk_documents(docs, chunk_size=cs, chunk_overlap=co)

    embedder = AzureFoundryEmbeddings()
    store = PersistentVectorStore(
        persist_dir=settings.vector_store_dir,
        embedding_function=embedder,
    )
    stats1 = store.sync_chunks(chunks, chunk_size=cs, chunk_overlap=co)
    print("Pass 1 sync stats:", stats1)
    print(
        f"Pass 1 Azure Embedding API calls: {embedder.api_call_count} "
        f"(embedded {embedder.embedded_text_count} chunks)"
    )

    print("\n=== Pass 2: Reload from Disk & Sync Unchanged Documents ===")
    embedder.reset_counters()
    reloaded_store = PersistentVectorStore(
        persist_dir=settings.vector_store_dir,
        embedding_function=embedder,
    )
    stats2 = reloaded_store.sync_chunks(chunks, chunk_size=cs, chunk_overlap=co)
    print("Pass 2 sync stats:", stats2)
    print(
        f"Pass 2 Azure Embedding API calls: {embedder.api_call_count} "
        f"(embedded {embedder.embedded_text_count} chunks)  <-- MUST BE 0"
    )
    assert embedder.api_call_count == 0, "Expected 0 embedding calls for unchanged docs!"

    print("\n=== Similarity Search Demo (with RBAC Filter) ===")
    sample_query = "What are the five steps in the 1-hour sepsis bundle?"
    hits = reloaded_store.similarity_search_with_relevance_scores(
        sample_query,
        k=3,
        filter={"allowed_roles": get_allowed_roles("staff")},
    )
    for rank, (doc, score) in enumerate(hits, start=1):
        print(
            f"  [{rank}] score={score:.4f} | chunk_id={doc.metadata['chunk_id']} | "
            f"file={doc.metadata['filename']} | role={doc.metadata['access_role']}"
        )

    print("\n=== RBAC Enforcement Demo (Public vs Admin on Narcotics Vault) ===")
    restricted_query = "What is the PIN rotation schedule for the Schedule II narcotics vault?"
    pub_hits = reloaded_store.similarity_search_with_relevance_scores(
        restricted_query,
        k=3,
        filter={"allowed_roles": get_allowed_roles("public")},
    )
    adm_hits = reloaded_store.similarity_search_with_relevance_scores(
        restricted_query,
        k=3,
        filter={"allowed_roles": get_allowed_roles("admin")},
    )
    print("  Public top-1:", pub_hits[0][0].metadata["doc_id"], f"(role={pub_hits[0][0].metadata['access_role']}, score={pub_hits[0][1]:.4f})")
    print("  Admin  top-1:", adm_hits[0][0].metadata["doc_id"], f"(role={adm_hits[0][0].metadata['access_role']}, score={adm_hits[0][1]:.4f})")


if __name__ == "__main__":
    build_and_verify_index()
