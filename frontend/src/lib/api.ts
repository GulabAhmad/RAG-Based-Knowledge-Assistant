export type UserRole = "public" | "staff" | "admin";
export type RetrievalMode = "hybrid" | "dense" | "bm25";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";

export interface HealthData {
  status: string;
  organization: string;
  model_provider: string;
  chat_model: string;
  embedding_model: string;
  indexed_documents: number;
  indexed_chunks: number;
  chunk_size: number;
  chunk_overlap: number;
  supported_roles: string[];
  supported_retrieval_modes: string[];
}

export interface CitationItem {
  label: string;
  chunk_id: string;
  doc_id: string;
  filename: string;
  title: string;
  category: string;
  version: string;
  effective_date: string;
  status: string;
  access_role: string;
  relevance_score: number;
  snippet: string;
}

export interface AskPayload {
  question: string;
  retrieval_mode: RetrievalMode;
  top_k: number;
  category?: string | null;
  file_format?: string | null;
  status?: "active" | "superseded" | null;
  min_relevance_threshold: number;
}

export interface AskData {
  question: string;
  answer: string;
  abstained: boolean;
  blocked: boolean;
  blocked_reason: string | null;
  citation_valid: boolean;
  citation_validation_note: string;
  cited_labels: string[];
  citations: CitationItem[];
  retrieved_chunks: Array<Record<string, unknown>>;
  retrieval_mode: string;
  user_role: string;
  top_k: number;
  latency_ms: number;
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  model: string;
  error: string | null;
}

export interface SourceItem {
  doc_id: string;
  title: string;
  filename: string;
  source: string;
  category: string;
  file_format: string;
  version: string;
  effective_date: string;
  status: string;
  supersedes: string | null;
  access_role: string;
  owner_department: string;
  summary: string;
}

export interface SourcesData {
  user_role: string;
  allowed_access_roles: string[];
  total_authorized_sources: number;
  categories: string[];
  file_formats: string[];
  sources: SourceItem[];
}

export interface UploadData {
  status: string;
  doc_id: string;
  filename: string;
  category: string;
  access_role: string;
  version: string;
  effective_date: string;
  chunks_indexed: number;
  total_chunks_in_store: number;
  message: string;
}

export interface MetricsData {
  status: string;
  runtime_stats: Record<string, number>;
  chunking_experiment: {
    configurations: Array<{
      config: string;
      chunk_size: number;
      chunk_overlap: number;
      total_chunks: number;
      hit_at_1: number;
      hit_at_3: number;
      mrr_at_3: number;
      top1_evidence_completeness: number;
    }>;
    selected_config: {
      config: string;
      chunk_size: number;
      chunk_overlap: number;
      justification: string;
    };
  } | null;
  retrieval_comparison: Record<string, unknown> | null;
  full_evaluation: {
    summary_metrics: Record<string, number>;
    breakdown_by_question_type: Record<
      string,
      { count: number; passed: number; pass_rate: number; avg_latency_ms: number }
    >;
    retrieval_mode_comparison: Record<
      string,
      {
        document_level: { hit_at_1: number; hit_at_3: number; mrr_at_3: number };
        chunk_level: { hit_at_1: number; hit_at_3: number; mrr_at_3: number };
        avg_retrieval_latency_ms: number;
      }
    >;
    failed_cases_count: number;
  } | null;
}

async function parseOrThrow<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail =
      typeof data?.detail === "string"
        ? data.detail
        : `HTTP ${res.status}: Request failed`;
    throw new Error(detail);
  }
  return data as T;
}

export async function fetchHealth(): Promise<HealthData> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  return parseOrThrow<HealthData>(res);
}

export async function askQuestion(
  payload: AskPayload,
  role: UserRole
): Promise<AskData> {
  const res = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-User-Role": role,
    },
    body: JSON.stringify(payload),
  });
  return parseOrThrow<AskData>(res);
}

export async function fetchSources(role: UserRole): Promise<SourcesData> {
  const res = await fetch(`${API_BASE}/sources`, {
    headers: { "X-User-Role": role },
    cache: "no-store",
  });
  return parseOrThrow<SourcesData>(res);
}

export async function uploadPolicy(
  formData: FormData,
  role: UserRole
): Promise<UploadData> {
  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    headers: { "X-User-Role": role },
    body: formData,
  });
  return parseOrThrow<UploadData>(res);
}

export async function fetchMetrics(): Promise<MetricsData> {
  const res = await fetch(`${API_BASE}/metrics`, { cache: "no-store" });
  return parseOrThrow<MetricsData>(res);
}
