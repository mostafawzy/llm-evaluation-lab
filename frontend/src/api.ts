export type SmokeResult = {
  mode: 'fixture';
  dataset: string;
  case_count: number;
  exact_match: number;
  cases: Array<{
    id: string;
    question: string;
    expected: string;
    actual: string;
    correct: boolean;
    latency_ms: number;
  }>;
};

export async function runSmoke(): Promise<SmokeResult> {
  const response = await fetch('/api/experiments/smoke', { method: 'POST' });
  if (!response.ok) {
    throw new Error(`The API returned HTTP ${response.status}.`);
  }
  return response.json();
}
