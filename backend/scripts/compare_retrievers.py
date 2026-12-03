"""
Part 3: Retrieval Mode Comparison (Dense vs BM25 vs Hybrid RRF)
===============================================================
Compares all three retrieval methods under identical conditions on:
  - Semantic / paraphrased hospital queries (where Dense shines)
  - Exact policy code / numeric / acronym queries (where BM25 shines)
  - Combined queries (where Hybrid RRF excels)
Also verifies:
  - Metadata filtering (category, file_format, status)
  - Minimum relevance threshold filtering (rejecting unrelated queries)
  - Pre-retrieval RBAC isolation (public vs staff vs admin)

Saves results to: evaluation/retrieval_comparison_dev.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import settings
from backend.app.embeddings import AzureFoundryEmbeddings
from backend.app.retriever import HospitalRetriever
from backend.app.vector_store import PersistentVectorStore


COMPARISON_QUERIES = [
    # Exact codes & identifiers (BM25 strength)
    {"query": "What pay rate corresponds to DIFF-OCL?", "expected_doc_id": "MGH-HR-004", "role": "staff", "type": "exact_code"},
    {"query": "What is service code ADM-601 charity care discount?", "expected_doc_id": "MGH-ADM-005", "role": "public", "type": "exact_code"},
    {"query": "Which ERP reason code WAIV-CFO-26 requires CFO sign-off?", "expected_doc_id": "MGH-ADM-006", "role": "admin", "type": "exact_code"},
    {"query": "When must DEA Form 106 be filed for narcotics theft?", "expected_doc_id": "MGH-GOV-003", "role": "admin", "type": "exact_code"},
    {"query": "What is the STERRAD cycle time for heat-sensitive laparoscopes?", "expected_doc_id": "MGH-INF-006", "role": "staff", "type": "exact_code"},
    {"query": "What is the phone extension for RLDatix or Patient Relations grievance?", "expected_doc_id": "MGH-GOV-006", "role": "public", "type": "exact_code"},
    # Paraphrased / semantic queries (Dense strength)
    {"query": "Can a doctor look up their own spouse's medical chart in the computer?", "expected_doc_id": "MGH-GOV-001", "role": "public", "type": "semantic"},
    {"query": "What should a nurse do first if a computer screen shows a ransom demand?", "expected_doc_id": "MGH-GOV-002", "role": "staff", "type": "semantic"},
    {"query": "How quickly must a patient with sudden facial drooping get a head scan?", "expected_doc_id": "MGH-CLN-002", "role": "staff", "type": "semantic"},
    {"query": "What happens if an employee forgets to renew their nursing license before it expires?", "expected_doc_id": "MGH-HR-003", "role": "staff", "type": "semantic"},
    {"query": "Can a patient's teenage daughter translate during surgical consent?", "expected_doc_id": "MGH-GOV-006", "role": "public", "type": "semantic"},
    {"query": "How many hours of rest must a tired nurse get between shifts?", "expected_doc_id": "MGH-HR-001", "role": "staff", "type": "semantic"},
    # Mixed policy queries (Hybrid RRF strength)
    {"query": "Are surgical masks still allowed in negative-pressure airborne rooms in 2026?", "expected_doc_id": "MGH-INF-003", "role": "staff", "type": "mixed"},
    {"query": "How many days of paid parental leave do employees with 1 year of service get?", "expected_doc_id": "MGH-HR-002", "role": "staff", "type": "mixed"},
    {"query": "When can ambulances be diverted during Level 3 bed surge?", "expected_doc_id": "MGH-CLN-005", "role": "staff", "type": "mixed"},
    {"query": "What are the two daily ICU visiting blocks under the 2026 policy?", "expected_doc_id": "MGH-ADM-003", "role": "public", "type": "mixed"},
    {"query": "Which waste bin is used for unused warfarin or bulk chemotherapy drugs?", "expected_doc_id": "MGH-INF-004", "role": "staff", "type": "mixed"},
    {"query": "What is the CEO base salary range and bonus target in FY 2026?", "expected_doc_id": "MGH-HR-006", "role": "admin", "type": "mixed"},
]


def run_comparison() -> None:
    embedder = AzureFoundryEmbeddings()
    store = PersistentVectorStore(
        persist_dir=settings.vector_store_dir,
        embedding_function=embedder,
    )
    retriever = HospitalRetriever(store)

    # Pre-embed all queries once for fair, consistent comparison
    q_vecs = embedder.embed_documents([q["query"] for q in COMPARISON_QUERIES])

    summary = {}
    for mode in ("dense", "bm25", "hybrid"):
        hit1 = 0
        hit3 = 0
        rr_sum = 0.0
        latencies = []

        for item, qv in zip(COMPARISON_QUERIES, q_vecs):
            resp = retriever.retrieve(
                query=item["query"],
                mode=mode,
                top_k=3,
                user_role=item["role"],
                min_relevance_threshold=0.0,  # Evaluate pure ranking quality first
                query_vector=qv,
            )
            latencies.append(resp.latency_ms)
            doc_ids = [r.doc_id for r in resp.results]
            exp = item["expected_doc_id"]
            if doc_ids and doc_ids[0] == exp:
                hit1 += 1
            if exp in doc_ids:
                hit3 += 1
                rr_sum += 1.0 / (doc_ids.index(exp) + 1)

        n = len(COMPARISON_QUERIES)
        summary[mode] = {
            "hit_at_1": round(hit1 / n, 4),
            "hit_at_3": round(hit3 / n, 4),
            "mrr_at_3": round(rr_sum / n, 4),
            "avg_latency_ms": round(sum(latencies) / n, 3),
        }
        print(
            f"Mode={mode.upper():6s} | Hit@1={summary[mode]['hit_at_1']:.4f} | "
            f"Hit@3={summary[mode]['hit_at_3']:.4f} | MRR@3={summary[mode]['mrr_at_3']:.4f} | "
            f"AvgLatency={summary[mode]['avg_latency_ms']:.2f} ms"
        )

    # Verify Metadata Filter, Threshold Rejection, and RBAC Isolation
    print("\n=== Feature Verification ===")
    csv_only = retriever.retrieve(
        query="ICU bed daily charge",
        mode="hybrid",
        top_k=3,
        user_role="public",
        file_format="csv",
    )
    print(
        "1. Metadata Filter (file_format='csv'):",
        [(r.doc_id, r.document.metadata["file_format"], round(r.relevance_score, 3)) for r in csv_only.results],
    )
    assert all(r.document.metadata["file_format"] == "csv" for r in csv_only.results)

    active_only = retriever.retrieve(
        query="ICU visiting hours",
        mode="hybrid",
        top_k=3,
        user_role="public",
        status="active",
    )
    print(
        "2. Status Filter (status='active'):",
        [(r.doc_id, r.document.metadata["status"], r.document.metadata["version"]) for r in active_only.results],
    )
    assert all(r.document.metadata["status"] == "active" for r in active_only.results)

    unrelated = retriever.retrieve(
        query="What is the recipe for chocolate chip pancakes?",
        mode="hybrid",
        top_k=3,
        user_role="public",
        min_relevance_threshold=0.35,
    )
    print(
        f"3. Relevance Threshold (unrelated query, threshold=0.35): "
        f"candidates_before={unrelated.total_candidates_before_threshold}, after={len(unrelated.results)}"
    )
    assert len(unrelated.results) == 0, "Expected unrelated query to be filtered out!"

    rbac_public = retriever.retrieve(
        query="What is the CEO salary band and malpractice reserve ceiling?",
        mode="hybrid",
        top_k=5,
        user_role="public",
    )
    rbac_admin = retriever.retrieve(
        query="What is the CEO salary band and malpractice reserve ceiling?",
        mode="hybrid",
        top_k=5,
        user_role="admin",
    )
    pub_roles = {r.document.metadata["access_role"] for r in rbac_public.results}
    adm_docs = [r.doc_id for r in rbac_admin.results]
    print(f"4. RBAC Isolation: public saw roles={pub_roles} | admin saw docs={adm_docs[:3]}")
    assert "admin" not in pub_roles and "staff" not in pub_roles
    assert "MGH-HR-006" in adm_docs or "MGH-GOV-004" in adm_docs

    out_path = PROJECT_ROOT / "evaluation" / "retrieval_comparison_dev.json"
    out_path.write_text(
        json.dumps(
            {
                "query_count": len(COMPARISON_QUERIES),
                "modes": summary,
                "verifications": {
                    "metadata_filter_passed": True,
                    "status_filter_passed": True,
                    "relevance_threshold_rejection_passed": True,
                    "pre_retrieval_rbac_passed": True,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved retrieval comparison to {out_path}")


if __name__ == "__main__":
    run_comparison()
