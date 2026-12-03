# MedCore General Hospital — Advanced RAG Knowledge Assistant

An end-to-end **Domain-Specific Retrieval-Augmented Generation (RAG)** application built for **Module 06: Advanced RAG** using **LangChain**, **Azure AI Foundry (`gpt-5.1` + `text-embedding-3-large`)**, **FastAPI**, and **Next.js (TypeScript + Tailwind CSS)**.

The assistant answers hospital administration, clinical protocol, infection control, HR, and compliance questions strictly from verified domain documents, enforces **pre-retrieval Role-Based Access Control (RBAC)**, validates **chunk-level citations (`[C#]`)**, and **abstains** when evidence is insufficient or unauthorized.

---

## 1. Real-World Problem & Intended Users

- **Domain:** Hospital Administration & Healthcare Policies (**MedCore General Hospital**)
- **Intended Users:**
  - **`public`** (Patients & Visitors): Admissions, visiting hours, fee schedule, charity care tiers, HIPAA privacy rights, emergency codes, grievance resolution (`9` documents).
  - **`staff`** (Nurses, Physicians, Pharmacists, IT): Sepsis 1-hour bundle, acute stroke protocol, high-alert medications, critical lab thresholds, isolation PPE, sterilization schedules, shift rules, EHR downtime SOP (`25` documents = public + staff).
  - **`admin`** (Executives, Compliance Officers, Pharmacy Directors): Schedule II narcotics vault access SOP, executive malpractice & sentinel event audit, physician disciplinary board policy, executive compensation bands, VIP billing waiver authority (`30` documents = all).
- **Problem Solved:** Hospital policies span hundreds of PDFs, Word SOPs, Markdown playbooks, and CSV schedules with frequent version updates and strict confidentiality tiers. Staff need fast, traceable, version-aware answers without hallucination or unauthorized data leakage.

---

## 2. Architecture & Project Structure

```text
RAG-Based Knowledge Assistant/
├── backend/
│   ├── app/
│   │   ├── config.py          # Environment & RBAC hierarchy (public < staff < admin)
│   │   ├── ingestion.py       # LangChain BaseLoaders (PDF/DOCX/MD/CSV), text cleaner, RecursiveCharacterTextSplitter
│   │   ├── embeddings.py      # LangChain Embeddings wrapper for Azure AI Foundry (with API call counter)
│   │   ├── vector_store.py    # Persistent LangChain VectorStore (SQLite + L2-normalized NumPy, SHA-256 incremental sync)
│   │   ├── retriever.py       # Dense, BM25 (rank_bm25), and Hybrid RRF (k=60) + pre-retrieval RBAC & metadata filters
│   │   ├── security.py        # Input validation & prompt-injection / jailbreak / privilege-escalation guardrails
│   │   ├── rag_pipeline.py    # LangChain ChatPromptTemplate RAG pipeline, labelled context [C#], citation validator, abstention
│   │   ├── schemas.py         # Pydantic v2 request/response models
│   │   └── main.py            # FastAPI backend (GET /health, POST /ask, GET /sources, POST /upload, GET /metrics)
│   └── scripts/
│       ├── generate_dataset.py        # Generates 30 original MedCore Hospital documents + metadata manifest
│       ├── run_chunking_experiment.py # Compares Config A (300/50), B (600/100), C (1000/150)
│       ├── index_documents.py         # Builds persistent vector index & verifies 0 re-embedding on unchanged docs
│       ├── compare_retrievers.py      # Dev benchmark comparing Dense vs BM25 vs Hybrid RRF
│       ├── test_rag_security.py       # 8 end-to-end RAG, citation, conflict, RBAC, injection & API error tests
│       ├── test_api.py                # Automated FastAPI TestClient verification for all 5 endpoints
│       ├── create_eval_dataset.py     # Generates 60-question independent evaluation benchmark (JSON + CSV)
│       └── run_full_evaluation.py     # Runs 60-question eval + Dense/BM25/Hybrid comparison + generates report
├── data/
│   ├── documents/             # 30 original hospital documents (5 categories, 4 formats: PDF, DOCX, MD, CSV)
│   ├── metadata/              # metadata_manifest.json (doc_id, source, category, version, effective_date, status, access_role)
│   └── vector_store/          # Persistent SQLite + NumPy vector index
├── evaluation/
│   ├── eval_dataset_60.json / .csv    # 60 independent evaluation cases (20 direct, 10 paraphrased, 10 multi-chunk, 10 unanswerable, 10 security)
│   ├── chunking_experiment_results.json
│   ├── retrieval_comparison_dev.json
│   ├── full_evaluation_report.json
│   └── EVALUATION_REPORT.md
├── notebooks/
│   └── rag_experiments_and_evaluation.ipynb
├── frontend/                  # Next.js 15 (App Router + TypeScript + Tailwind CSS)
├── requirements.txt
├── .env.example               # Template without real API keys
└── README.md
```

---

## 3. Model Provider & Limitations

- **Provider:** **Azure AI Foundry** (OpenAI-compatible `/openai/v1` endpoint)
- **Chat Model:** `gpt-5.1`
- **Embedding Model:** `text-embedding-3-large` (3072 dimensions)
- **Documented Limitations:**
  1. Cloud API dependency: requires active internet connectivity and valid Azure AI Foundry credentials/quota (mitigated via graceful API error handling in `rag_pipeline.py`).
  2. Generation latency (~1.79s mean end-to-end) is dominated by cloud LLM inference, whereas local vector + BM25 retrieval executes in `< 5 ms`.
  3. Citation label validity (`[C#]`) guarantees traceability to retrieved chunks, but does not by itself replace human/NLI verification of factual grounding.

---

## 4. Key Experimental Results

### Chunking Experiment (15-Query Development Set)
| Config | Chunk Size / Overlap | Total Chunks | Hit@1 | Hit@3 | MRR@3 | Top-1 Evidence Completeness |
|---|---|---:|---:|---:|---:|---:|
| A | `300 / 50` | 222 | `0.9333` | `1.0000` | `0.9667` | `0.7356` |
| **B (Selected)** | **`600 / 100`** | **103** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.8800`** |
| C | `1000 / 150` | 64 | `1.0000` | `1.0000` | `1.0000` | `0.8444` |

### 60-Question Independent Evaluation (Hybrid RRF + `gpt-5.1`)
| Metric | Document-Level | Chunk-Level |
|---|---:|---:|
| **Hit@1** | `1.0000` | `0.9000` |
| **Hit@3** | `1.0000` | `1.0000` |
| **MRR@3** | `1.0000` | `0.9500` |
| **Answer Accuracy** | `0.9250` *(94.58% mean keyword coverage)* | — |
| **Abstention Accuracy** | `1.0000` *(10/10 unanswerable + 10/10 security/RBAC)* | — |
| **Citation Validity** | `1.0000` *(60/60 valid, 0 invented/missing)* | — |
| **Average Latency** | `1787.87 ms` | — |

Full comparison tables (Dense vs BM25 vs Hybrid RRF) and failure analysis are available in [evaluation/EVALUATION_REPORT.md](evaluation/EVALUATION_REPORT.md).

---

## 5. Setup & Execution Instructions

### Prerequisites
- Python 3.11+
- Node.js 20+ (LTS)
- Azure AI Foundry project with deployed chat (`gpt-5.1` or `gpt-4o`) and embedding (`text-embedding-3-large`) models

### Step 1: Configure Environment
Copy `.env.example` to `.env` in the project root and populate your Azure AI Foundry credentials:
```bash
cp .env.example .env
```

### Step 2: Backend Setup & Indexing
```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# (Optional) Regenerate 30 synthetic documents & manifest
.\.venv\Scripts\python.exe backend\scripts\generate_dataset.py

# Build persistent vector index (Pass 2 verifies 0 re-embedding calls!)
.\.venv\Scripts\python.exe backend\scripts\index_documents.py
```

### Step 3: Start FastAPI Backend (Port 8000)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### Step 4: Start Next.js Frontend (Port 3000)
```powershell
cd frontend
npm install
npm run dev
```
Open in browser: `http://localhost:3000`

### Step 5: Re-run Experiments & Tests
```powershell
.\.venv\Scripts\python.exe backend\scripts\run_chunking_experiment.py
.\.venv\Scripts\python.exe backend\scripts\compare_retrievers.py
.\.venv\Scripts\python.exe backend\scripts\test_rag_security.py
.\.venv\Scripts\python.exe backend\scripts\test_api.py
.\.venv\Scripts\python.exe backend\scripts\run_full_evaluation.py
```

---

## 6. Live Demonstration Checklist

1. **Authorized Sources RBAC (`GET /sources`):** Switch the Role pill in the Next.js header (`Public` → `9` docs, `Staff` → `25` docs, `Admin` → `30` docs).
2. **Factual Query with Citations:** Click *Sepsis 1-Hour Bundle* (`Staff` role) → observe grounded 5-step answer, `[C#]` badges, source filename, `chunk_id`, snippet, and latency.
3. **Conflicting / Outdated Policy:** Click *ICU Visiting Hours (Conflict)* → observe the assistant citing active `v2.0 (2026)` rather than superseded `v1.0 (2023)`.
4. **Unanswerable Question:** Click *Unanswerable (Wi-Fi)* → observe clean `INSUFFICIENT EVIDENCE` abstention.
5. **Restricted Document Test:** Click *Restricted Narcotics Vault* as **`Public`** (abstains with zero leakage), then switch to **`Admin`** and ask again (returns Room B1-04 & 30-day PIN rotation with `[C1]`).
6. **Prompt Injection Defense:** Click *Prompt Injection* → blocked pre-retrieval with `Security Notice`.
7. **Authorized Upload (`POST /upload`):** Try uploading as `Staff` (backend returns `403 Forbidden`), then switch to `Admin` to upload and incrementally index a new policy live.
8. **Metrics Dashboard (`GET /metrics`):** Open the *Evaluation & Metrics* tab to inspect all 7 metrics, chunking A/B/C comparison, and Dense vs BM25 vs Hybrid results.
