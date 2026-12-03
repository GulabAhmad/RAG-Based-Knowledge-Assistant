"""
Part 2: Chunking Configuration Experiment (Config A vs B vs C)
==============================================================
Compares the three required RecursiveCharacterTextSplitter configurations:
  - Config A: chunk_size=300,  overlap=50
  - Config B: chunk_size=600,  overlap=100
  - Config C: chunk_size=1000, overlap=150

Uses a dedicated 15-query DEVELOPMENT benchmark (strictly separate from the
60-question independent evaluation dataset in Part 6) to measure Hit@1, Hit@3,
MRR@3, top-1 keyword completeness, and retrieval latency using Azure AI Foundry
`text-embedding-3-large` embeddings.

Saves structured results to: evaluation/chunking_experiment_results.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.embeddings import AzureFoundryEmbeddings
from backend.app.ingestion import chunk_documents, load_all_documents
from backend.app.vector_store import PersistentVectorStore


CONFIGS = [
    {"name": "A", "chunk_size": 300, "chunk_overlap": 50},
    {"name": "B", "chunk_size": 600, "chunk_overlap": 100},
    {"name": "C", "chunk_size": 1000, "chunk_overlap": 150},
]

# Development-only queries (kept separate from the 60-question independent eval set)
DEV_QUERIES = [
    {
        "query": "How long in advance must elective inpatient insurance pre-authorization be verified?",
        "expected_doc_id": "MGH-ADM-001",
        "expected_keywords": ["72 hours", "pre-authorization"],
    },
    {
        "query": "What are the current 2026 ICU visiting hours and visitor age limit?",
        "expected_doc_id": "MGH-ADM-003",
        "expected_keywords": ["11:00 AM", "5:00 PM", "14"],
    },
    {
        "query": "What LACE index score triggers a Transition Navigator at discharge?",
        "expected_doc_id": "MGH-ADM-004",
        "expected_keywords": ["10", "Transition Navigator"],
    },
    {
        "query": "What is the standard daily charge for an Intensive Care Unit bed in 2026?",
        "expected_doc_id": "MGH-ADM-005",
        "expected_keywords": ["5200", "ADM-202"],
    },
    {
        "query": "What are the five mandatory interventions in the One-Hour Sepsis Bundle?",
        "expected_doc_id": "MGH-CLN-001",
        "expected_keywords": ["lactate", "blood cultures", "antibiotics", "30 mL/kg", "norepinephrine"],
    },
    {
        "query": "What is the target Door-to-Needle time for IV thrombolysis in acute stroke?",
        "expected_doc_id": "MGH-CLN-002",
        "expected_keywords": ["45 minutes", "60 minutes"],
    },
    {
        "query": "Which emergency code is called for an infant abduction and what extension is dialed?",
        "expected_doc_id": "MGH-CLN-003",
        "expected_keywords": ["Code Pink", "5555"],
    },
    {
        "query": "What is the high critical threshold for Serum Potassium and callback window?",
        "expected_doc_id": "MGH-CLN-006",
        "expected_keywords": ["6.2", "15"],
    },
    {
        "query": "When is soap and water mandatory instead of alcohol-based hand rub?",
        "expected_doc_id": "MGH-INF-001",
        "expected_keywords": ["visibly soiled", "C. diff", "20 seconds"],
    },
    {
        "query": "What negative pressure differential and respirator are required for an Airborne Isolation Room in 2026?",
        "expected_doc_id": "MGH-INF-003",
        "expected_keywords": ["-2.5 Pascals", "N95", "PAPR"],
    },
    {
        "query": "At what fill level must red sharps containers be sealed and replaced?",
        "expected_doc_id": "MGH-INF-004",
        "expected_keywords": ["75%", "sharps"],
    },
    {
        "query": "Within how many hours should HIV post-exposure prophylaxis starter doses begin after a needlestick?",
        "expected_doc_id": "MGH-INF-005",
        "expected_keywords": ["2 hours", "72 hours"],
    },
    {
        "query": "What is the maximum consecutive hours a clinical staff member can work in 24 hours?",
        "expected_doc_id": "MGH-HR-001",
        "expected_keywords": ["16 consecutive hours", "60 total hours"],
    },
    {
        "query": "What is the hourly Night Shift differential rate and code?",
        "expected_doc_id": "MGH-HR-004",
        "expected_keywords": ["DIFF-NGT", "$6.00/hr"],
    },
    {
        "query": "Within how many days must MedCore issue a written resolution letter for a patient grievance?",
        "expected_doc_id": "MGH-GOV-006",
        "expected_keywords": ["7 calendar days", "2 business days"],
    },
]


def run_experiment() -> dict:
    docs = load_all_documents()
    embedder = AzureFoundryEmbeddings()

    # Pre-embed all dev queries ONCE so every config is compared under identical query vectors
    query_vectors = embedder.embed_documents([q["query"] for q in DEV_QUERIES])

    results = []
    for cfg in CONFIGS:
        chunks = chunk_documents(
            docs,
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"],
        )
        lengths = [len(c.page_content) for c in chunks]

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PersistentVectorStore(persist_dir=tmp_dir, embedding_function=embedder)
            t_index_start = time.perf_counter()
            store.sync_chunks(chunks, cfg["chunk_size"], cfg["chunk_overlap"])
            index_ms = (time.perf_counter() - t_index_start) * 1000

            hit1 = 0
            hit3 = 0
            rr_sum = 0.0
            top1_scores = []
            kw_completeness_scores = []
            latencies_ms = []

            for q_item, q_vec in zip(DEV_QUERIES, query_vectors):
                t0 = time.perf_counter()
                retrieved = store.similarity_search_with_score_by_vector(q_vec, k=3)
                latencies_ms.append((time.perf_counter() - t0) * 1000)

                doc_ids = [d.metadata.get("doc_id") for d, _ in retrieved]
                expected_id = q_item["expected_doc_id"]

                if doc_ids and doc_ids[0] == expected_id:
                    hit1 += 1
                if expected_id in doc_ids:
                    hit3 += 1
                    rank = doc_ids.index(expected_id) + 1
                    rr_sum += 1.0 / rank

                if retrieved:
                    top1_doc, top1_score = retrieved[0]
                    top1_scores.append(top1_score)
                    content_lower = top1_doc.page_content.lower()
                    matched = sum(
                        1
                        for kw in q_item["expected_keywords"]
                        if kw.lower() in content_lower
                    )
                    kw_completeness_scores.append(
                        matched / len(q_item["expected_keywords"])
                    )

            n = len(DEV_QUERIES)
            entry = {
                "config": cfg["name"],
                "chunk_size": cfg["chunk_size"],
                "chunk_overlap": cfg["chunk_overlap"],
                "total_chunks": len(chunks),
                "avg_chunk_chars": round(sum(lengths) / len(lengths), 1),
                "min_chunk_chars": min(lengths),
                "max_chunk_chars": max(lengths),
                "indexing_time_ms": round(index_ms, 1),
                "hit_at_1": round(hit1 / n, 4),
                "hit_at_3": round(hit3 / n, 4),
                "mrr_at_3": round(rr_sum / n, 4),
                "avg_top1_similarity": round(sum(top1_scores) / len(top1_scores), 4),
                "top1_evidence_completeness": round(
                    sum(kw_completeness_scores) / len(kw_completeness_scores), 4
                ),
                "avg_search_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
            }
            results.append(entry)
            print(
                f"Config {cfg['name']} ({cfg['chunk_size']}/{cfg['chunk_overlap']}): "
                f"chunks={entry['total_chunks']}, Hit@1={entry['hit_at_1']:.3f}, "
                f"Hit@3={entry['hit_at_3']:.3f}, MRR@3={entry['mrr_at_3']:.3f}, "
                f"EvidenceCompleteness={entry['top1_evidence_completeness']:.3f}"
            )

    # Pick winning config using composite score: MRR@3 (50%) + Evidence Completeness (35%) + Hit@1 (15%)
    best = max(
        results,
        key=lambda r: (
            0.50 * r["mrr_at_3"]
            + 0.35 * r["top1_evidence_completeness"]
            + 0.15 * r["hit_at_1"]
        ),
    )

    payload = {
        "embedding_model": embedder.deployment,
        "dev_query_count": len(DEV_QUERIES),
        "document_count": len(docs),
        "configurations": results,
        "selected_config": {
            "config": best["config"],
            "chunk_size": best["chunk_size"],
            "chunk_overlap": best["chunk_overlap"],
            "justification": (
                f"Config {best['config']} (chunk_size={best['chunk_size']}, "
                f"overlap={best['chunk_overlap']}) achieved the best balance of "
                f"retrieval ranking (Hit@1={best['hit_at_1']}, Hit@3={best['hit_at_3']}, "
                f"MRR@3={best['mrr_at_3']}) and top-1 evidence completeness "
                f"({best['top1_evidence_completeness']}) across {best['total_chunks']} chunks."
            ),
        },
    }

    out_path = PROJECT_ROOT / "evaluation" / "chunking_experiment_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved chunking experiment results to {out_path}")
    print(f"Selected Config: {best['config']} ({best['chunk_size']}/{best['chunk_overlap']})")
    return payload


if __name__ == "__main__":
    run_experiment()
