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

export type LabelItem = {
  run_id: string;
  variant: string;
  case_id: string;
  passed: boolean;
  unsupported_claim: boolean;
  reason: string;
  updated_at: string;
};

export type LabelPayload = {
  variant: string;
  case_id: string;
  passed: boolean;
  unsupported_claim?: boolean;
  reason?: string;
};

export type CalibrationReport = {
  run_id: string;
  variant: string;
  grader: string;
  n: number;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  agreement: number;
  expected_agreement: number;
  kappa: number;
  disagreements: Array<{
    case_id: string;
    grader_passed: boolean;
    human_passed: boolean;
    grader_detail: string;
    human_reason: string;
  }>;
};

export type ComparedCase = {
  case_id: string;
  question: string;
  expected_behavior: string;
  reference_answer: string;
  answer_a: string | null;
  answer_b: string | null;
  passed_a: boolean | null;
  passed_b: boolean | null;
  changed: boolean;
};

export type RunComparison = {
  run_a: string;
  run_b: string;
  name_a: string;
  name_b: string;
  variant_a: string;
  variant_b: string;
  grader: string;
  shared_cases: number;
  a_passed: number;
  b_passed: number;
  a_only: number;
  b_only: number;
  both: number;
  neither: number;
  p_value: number;
  cases: ComparedCase[];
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

import { demoApi } from './demoData';

const liveApi = {
  experiments: () => request<Experiment[]>('/api/experiments'),
  runs: () => request<RunListItem[]>('/api/runs'),
  run: (id: string) => request<RunReport>(`/api/runs/${encodeURIComponent(id)}`),
  startRun: (experiment: string) =>
    request<RunListItem>('/api/runs', { method: 'POST', body: JSON.stringify({ experiment }) }),
  deleteRun: (id: string) => request<void>(`/api/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  labels: (runId: string) => request<LabelItem[]>(`/api/runs/${encodeURIComponent(runId)}/labels`),
  saveLabel: (runId: string, body: LabelPayload) =>
    request<LabelItem>(`/api/runs/${encodeURIComponent(runId)}/labels`, {
      method: 'PUT',
      body: JSON.stringify(body),
    }),
  calibration: (runId: string, grader: string, variant?: string) => {
    const params = new URLSearchParams({ grader });
    if (variant) params.set('variant', variant);
    return request<CalibrationReport>(`/api/runs/${encodeURIComponent(runId)}/calibration?${params}`);
  },
  compare: (runA: string, runB: string, grader: string) => {
    const params = new URLSearchParams({ run_a: runA, run_b: runB, grader });
    return request<RunComparison>(`/api/compare?${params}`);
  },
};

export const api = import.meta.env.VITE_DEMO_MODE === 'true' ? demoApi : liveApi;
