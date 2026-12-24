import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { App } from './App';
import type { Experiment, RunListItem, RunReport } from './api';
import { ms, passRate, percent } from './format';

const summary = {
  variants: {
    structured: {
      cases: 30,
      errors: 0,
      graders: { behavior: { passed: 24, total: 30, rate: 0.8, ci95: [0.627, 0.905] as [number, number] } },
      retrieval: {
        top_k: 3,
        hits: 18,
        total: 20,
        recall_at_k: 0.9,
        recall_ci95: [0.699, 0.972] as [number, number],
        mrr: 0.842,
      },
      latency_ms_p50: 562,
      latency_ms_p95: 1430,
      input_tokens: 10230,
      output_tokens: 603,
      generation_limit_cases: 0,
    },
  },
  comparisons: [],
};

const experiment: Experiment = {
  file: 'smoke.yaml',
  name: 'smoke',
  description: 'Fixture cases',
  provider: 'fixture',
  model: 'fixture',
  dataset: 'smoke.jsonl',
  variants: ['fixture'],
  graders: ['exact_match', 'behavior'],
};

const run: RunListItem = {
  id: 'abc123',
  name: 'support-baseline',
  model: 'qwen3:1.7b',
  provider: 'ollama',
  dataset: 'dev.jsonl',
  status: 'completed',
  source: 'evallab',
  created_at: '2026-12-09T10:00:00Z',
  progress: null,
  summary,
};

const report: RunReport = {
  ...run,
  description: '',
  dataset_sha256: '44b1b96351aaaa',
  corpus: 'policies.txt',
  error: null,
  cases: [
    {
      id: 'support-21',
      question: 'How much does express delivery cost?',
      expected_behavior: 'abstain',
      reference_answer: 'The policy documents do not specify this.',
    },
  ],
  results: [
    {
      case_id: 'support-21',
      variant: 'structured',
      position: 0,
      generation: {
        answer: 'The documents do not specify the cost.',
        latency_ms: 500,
        input_tokens: 341,
        output_tokens: 9,
        done_reason: 'stop',
        cached: false,
      },
      error: null,
      grades: [{ grader: 'behavior', passed: true, score: 1, detail: 'expected abstain, detected abstain' }],
      retrieved: [
        {
          rank: 1,
          score: 2.31,
          section: 'Delivery',
          text: 'Express delivery takes 1–2 business days after dispatch.',
        },
      ],
    },
  ],
};

const runB: RunListItem = { ...run, id: 'def456', name: 'support-rag-bm25' };

function mockApi() {
  const savedLabels: Array<Record<string, unknown>> = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json' } });
    if (url === '/api/experiments') return body([experiment]);
    if (url === '/api/runs' && init?.method === 'POST') return body({ ...run, id: 'new1' }, 202);
    if (url === '/api/runs') return body([run, runB]);
    if (url.endsWith('/labels') && init?.method === 'PUT') {
      const item = {
        ...JSON.parse(String(init.body)),
        run_id: run.id,
        unsupported_claim: false,
        reason: '',
        updated_at: '2026-12-09T10:05:00Z',
      };
      savedLabels.push(item);
      return body(item);
    }
    if (url.endsWith('/labels')) return body(savedLabels);
    if (url.includes('/calibration')) {
      return body({
        run_id: run.id,
        variant: 'structured',
        grader: 'behavior',
        n: 1,
        tp: 1,
        tn: 0,
        fp: 0,
        fn: 0,
        agreement: 1,
        expected_agreement: 1,
        kappa: 1,
        disagreements: [],
      });
    }
    if (url.startsWith('/api/compare')) {
      return body({
        run_a: run.id,
        run_b: runB.id,
        name_a: 'support-baseline (qwen3:1.7b)',
        name_b: 'support-rag-bm25 (qwen3:1.7b)',
        variant_a: 'structured',
        variant_b: 'structured',
        grader: 'behavior',
        shared_cases: 1,
        a_passed: 0,
        b_passed: 1,
        a_only: 0,
        b_only: 1,
        both: 0,
        neither: 0,
        p_value: 1,
        cases: [
          {
            case_id: 'support-21',
            question: 'How much does express delivery cost?',
            expected_behavior: 'abstain',
            reference_answer: 'The policy documents do not specify this.',
            answer_a: '$10',
            answer_b: 'The documents do not specify the cost.',
            passed_a: false,
            passed_b: true,
            changed: true,
          },
        ],
      });
    }
    if (url.startsWith('/api/runs/')) return body(report);
    return body({ detail: 'Not found' }, 404);
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function renderApp() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <App />
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('format helpers', () => {
  it('formats rates, intervals and latency', () => {
    expect(percent(0.854)).toBe('85%');
    expect(percent(null)).toBe('–');
    expect(passRate(summary.variants.structured.graders.behavior)).toBe('24/30 (95% CI 63%–91%)');
    expect(passRate(undefined)).toBe('–');
    expect(ms(562.4)).toBe('562 ms');
    expect(ms(1430)).toBe('1.43 s');
  });
});

describe('App', () => {
  it('lists experiments and runs, opens a run, and records a human review label', async () => {
    mockApi();
    renderApp();
    expect(await screen.findByRole('heading', { name: 'smoke' })).toBeTruthy();
    const runsTable = (await screen.findByText('support-baseline')).closest('table') as HTMLElement;
    expect(within(runsTable).getAllByText('structured: 24/30').length).toBeGreaterThan(0);

    await userEvent.click(screen.getByRole('button', { name: 'support-baseline' }));
    expect(await screen.findByText('How much does express delivery cost?')).toBeTruthy();
    expect(screen.getByText('24/30 (95% CI 63%–91%)')).toBeTruthy();
    expect(screen.getByText('18/20 (90% @3)')).toBeTruthy();
    expect(screen.getByText('0.842')).toBeTruthy();
    expect(screen.getByText('Retrieved (1)')).toBeTruthy();
    expect(screen.getByTitle('expected abstain, detected abstain')).toBeTruthy();

    await userEvent.click(screen.getByRole('button', { name: 'Pass' }));
    expect(await screen.findByText('1.000')).toBeTruthy();
  });

  it('compares two runs side by side', async () => {
    mockApi();
    renderApp();
    await screen.findByText('support-baseline');
    await userEvent.click(screen.getByRole('button', { name: 'Compare runs' }));
    expect(await screen.findByText('Improved')).toBeTruthy();
    expect(screen.getByText('A only: 0 · B only: 1')).toBeTruthy();
  });

  it('starts a run from an experiment card', async () => {
    const fetchMock = mockApi();
    renderApp();
    await userEvent.click(await screen.findByRole('button', { name: 'Run smoke' }));
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/runs',
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ experiment: 'smoke' }) }),
    );
  });

  it('shows API errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('oops', { status: 500 })),
    );
    renderApp();
    expect((await screen.findAllByRole('alert'))[0].textContent).toBe('The API returned HTTP 500.');
  });
});
