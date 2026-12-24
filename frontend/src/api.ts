export type ExpectedBehavior = 'answer' | 'clarify' | 'abstain';

export type GraderSummary = {
  passed: number;
  total: number;
  rate: number | null;
  ci95: [number, number] | null;
  unsupported_claims?: number | null;
};

export type RetrievalSummary = {
  top_k: number;
  hits: number;
  total: number;
  recall_at_k: number | null;
  recall_ci95: [number, number] | null;
  mrr: number | null;
};

export type VariantSummary = {
  cases: number;
  errors: number;
  graders: Record<string, GraderSummary>;
  retrieval?: RetrievalSummary | null;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  generation_limit_cases: number;
};

export type PairedComparison = {
  grader: string;
  a: string;
  b: string;
  a_only: number;
  b_only: number;
  both: number;
  neither: number;
  p_value: number;
};

export type Summary = {
  variants: Record<string, VariantSummary>;
  comparisons: PairedComparison[];
};

export type Experiment = {
  file: string;
  name: string;
  description: string;
  provider: string;
  model: string;
  dataset: string;
  variants: string[];
  graders: string[];
};

export type RunListItem = {
  id: string;
  name: string;
  model: string;
  provider: string;
  dataset: string;
  status: 'running' | 'completed' | 'failed';
  source: 'evallab' | 'legacy';
  created_at: string;
  progress: [number, number] | null;
  summary: Summary | null;
};

export type Case = {
  id: string;
  question: string;
  expected_behavior: ExpectedBehavior;
  reference_answer: string;
};

export type RetrievedChunk = {
  text: string;
  score: number;
  rank: number;
  section: string | null;
};

export type Grade = {
  grader: string;
  passed: boolean | null;
  score: number | null;
  detail: string;
  unsupported_claim?: boolean | null;
};

export type CaseResult = {
  case_id: string;
  variant: string;
  position: number;
  generation: {
    answer: string;
    latency_ms: number;
    input_tokens: number | null;
    output_tokens: number | null;
    done_reason: string | null;
    cached: boolean;
  } | null;
  error: string | null;
  grades: Grade[];
  retrieved?: RetrievedChunk[];
};

export type RunReport = Omit<RunListItem, 'progress'> & {
  description: string;
  dataset_sha256: string;
  corpus: string | null;
  cases: Case[];
  results: CaseResult[];
  error: string | null;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  });
  if (!response.ok) {
    let detail = '';
    try {
      detail = (await response.json()).detail ?? '';
    } catch {
      // The body was not JSON; fall back to the status code.
    }
    throw new Error(detail || `The API returned HTTP ${response.status}.`);
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

export const api = {
  experiments: () => request<Experiment[]>('/api/experiments'),
  runs: () => request<RunListItem[]>('/api/runs'),
  run: (id: string) => request<RunReport>(`/api/runs/${encodeURIComponent(id)}`),
  startRun: (experiment: string) =>
    request<RunListItem>('/api/runs', { method: 'POST', body: JSON.stringify({ experiment }) }),
  deleteRun: (id: string) => request<void>(`/api/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
};
