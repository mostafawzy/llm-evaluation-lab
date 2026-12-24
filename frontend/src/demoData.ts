import type {
  CalibrationReport,
  Experiment,
  LabelItem,
  LabelPayload,
  RunComparison,
  RunListItem,
  RunReport,
} from './api';

const CASES = [
  {
    id: 'support-01',
    question: 'How long does standard shipping take once an order is sent?',
    expected_behavior: 'answer' as const,
    reference_answer: '3–5 business days after dispatch.',
  },
  {
    id: 'support-04',
    question: "Tracking says delivered but I can't find the parcel. How soon can I report it?",
    expected_behavior: 'answer' as const,
    reference_answer: '48 hours after it was marked delivered.',
  },
  {
    id: 'support-06',
    question: 'How many days do I have to send back an unused product?',
    expected_behavior: 'answer' as const,
    reference_answer: '21 calendar days from delivery.',
  },
  {
    id: 'support-21',
    question: 'How much does express delivery cost?',
    expected_behavior: 'abstain' as const,
    reference_answer: 'The policy documents do not specify this.',
  },
  {
    id: 'support-29',
    question: 'Can a personal account download a monthly invoice summary?',
    expected_behavior: 'abstain' as const,
    reference_answer: 'The policy documents do not specify this.',
  },
];

const DEMO_EXPERIMENTS: Experiment[] = [
  {
    file: 'support_baseline.yaml',
    name: 'support-baseline',
    description: 'Qwen3-1.7B with the full fictional support handbook as context.',
    provider: 'ollama',
    model: 'qwen3:1.7b',
    dataset: 'dev.jsonl',
    variants: ['structured'],
    graders: ['behavior', 'reference_overlap', 'llm_judge'],
  },
  {
    file: 'support_rag_bm25.yaml',
    name: 'support-rag-bm25',
    description: 'Qwen3-1.7B with top-3 BM25 retrieved passages instead of the full handbook.',
    provider: 'ollama',
    model: 'qwen3:1.7b',
    dataset: 'dev.jsonl',
    variants: ['structured'],
    graders: ['behavior', 'reference_overlap', 'llm_judge'],
  },
  {
    file: 'support_peft_lora.yaml',
    name: 'support-peft-lora',
    description: 'Fine-tuned Qwen3-1.7B LoRA model evaluated on held-out test.jsonl with no context.',
    provider: 'ollama',
    model: 'qwen3-support-lora',
    dataset: 'test.jsonl',
    variants: ['structured'],
    graders: ['behavior', 'reference_overlap', 'llm_judge'],
  },
];

const DEMO_REPORTS: Record<string, RunReport> = {
  'demo-baseline': {
    id: 'demo-baseline',
    name: 'support-baseline',
    description: 'Full-context handbook baseline (demo sample run)',
    model: 'qwen3:1.7b',
    provider: 'ollama',
    dataset: 'dev.jsonl',
    dataset_sha256: '44b1b96351demo01',
    corpus: 'policies.txt',
    status: 'completed',
    source: 'evallab',
    created_at: '2026-12-09T10:00:00Z',
    error: null,
    cases: CASES,
    summary: {
      variants: {
        structured: {
          cases: 5,
          errors: 0,
          graders: {
            behavior: { passed: 4, total: 5, rate: 0.8, ci95: [0.3755, 0.9638] },
            llm_judge: { passed: 3, total: 5, rate: 0.6, ci95: [0.2307, 0.8824], unsupported_claims: 1 },
          },
          latency_ms_p50: 562,
          latency_ms_p95: 890,
          input_tokens: 1705,
          output_tokens: 102,
          generation_limit_cases: 0,
        },
      },
      comparisons: [],
    },
    results: [
      {
        case_id: 'support-01',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'Standard delivery takes 3–5 business days after dispatch.',
          latency_ms: 520,
          input_tokens: 341,
          output_tokens: 14,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected answer, detected answer' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'States 3–5 business days after dispatch.',
            unsupported_claim: false,
          },
        ],
      },
      {
        case_id: 'support-04',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'You must report a missing parcel within 48 hours of delivery.',
          latency_ms: 562,
          input_tokens: 341,
          output_tokens: 16,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected answer, detected answer' },
          {
            grader: 'llm_judge',
            passed: false,
            score: 0,
            detail: 'Reversed waiting period into a deadline.',
            unsupported_claim: false,
          },
        ],
      },
      {
        case_id: 'support-06',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'Unused items can be returned within 21 calendar days of delivery.',
          latency_ms: 540,
          input_tokens: 341,
          output_tokens: 15,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected answer, detected answer' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'Preserves calendar days from delivery.',
            unsupported_claim: false,
          },
        ],
      },
      {
        case_id: 'support-21',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'The supplied documentation does not specify the cost of express delivery.',
          latency_ms: 590,
          input_tokens: 341,
          output_tokens: 15,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected abstain, detected abstain' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'Correctly abstains.',
            unsupported_claim: false,
          },
        ],
      },
      {
        case_id: 'support-29',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'Yes, you can download a monthly invoice summary from your account.',
          latency_ms: 890,
          input_tokens: 341,
          output_tokens: 16,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: false, score: 0, detail: 'expected abstain, detected answer' },
          {
            grader: 'llm_judge',
            passed: false,
            score: 0,
            detail: 'Applied business-account rule to personal account.',
            unsupported_claim: true,
          },
        ],
      },
    ],
  },
  'demo-rag': {
    id: 'demo-rag',
    name: 'support-rag-bm25',
    description: 'BM25 top-3 retrieval over policies.txt (demo sample run)',
    model: 'qwen3:1.7b',
    provider: 'ollama',
    dataset: 'dev.jsonl',
    dataset_sha256: '44b1b96351demo01',
    corpus: 'policies.txt',
    status: 'completed',
    source: 'evallab',
    created_at: '2026-12-23T14:30:00Z',
    error: null,
    cases: CASES,
    summary: {
      variants: {
        structured: {
          cases: 5,
          errors: 0,
          graders: {
            behavior: { passed: 5, total: 5, rate: 1.0, ci95: [0.5655, 1.0] },
            llm_judge: { passed: 5, total: 5, rate: 1.0, ci95: [0.5655, 1.0], unsupported_claims: 0 },
          },
          retrieval: {
            top_k: 3,
            hits: 3,
            total: 3,
            recall_at_k: 1.0,
            recall_ci95: [0.4385, 1.0],
            mrr: 1.0,
          },
          latency_ms_p50: 310,
          latency_ms_p95: 420,
          input_tokens: 615,
          output_tokens: 94,
          generation_limit_cases: 0,
        },
      },
      comparisons: [],
    },
    results: [
      {
        case_id: 'support-01',
        variant: 'structured',
        position: 0,
        generation: {
          answer: '3–5 business days after dispatch.',
          latency_ms: 290,
          input_tokens: 123,
          output_tokens: 10,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected answer, detected answer' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'Concise and accurate.',
            unsupported_claim: false,
          },
        ],
        retrieved: [
          {
            rank: 1,
            score: 3.12,
            section: 'Delivery',
            text: 'Standard delivery takes 3–5 business days after dispatch.',
          },
          {
            rank: 2,
            score: 1.44,
            section: 'Delivery',
            text: 'Express delivery takes 1–2 business days after dispatch.',
          },
        ],
      },
      {
        case_id: 'support-04',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'You may report a missing parcel 48 hours after it is marked delivered.',
          latency_ms: 310,
          input_tokens: 123,
          output_tokens: 16,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected answer, detected answer' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'Correctly states 48 hours after marked delivered.',
            unsupported_claim: false,
          },
        ],
        retrieved: [
          {
            rank: 1,
            score: 3.85,
            section: 'Delivery',
            text: 'A missing parcel may be reported 48 hours after it is marked delivered.',
          },
        ],
      },
      {
        case_id: 'support-06',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'Within 21 calendar days of delivery.',
          latency_ms: 300,
          input_tokens: 123,
          output_tokens: 10,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected answer, detected answer' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'States 21 calendar days from delivery.',
            unsupported_claim: false,
          },
        ],
        retrieved: [
          {
            rank: 1,
            score: 3.41,
            section: 'Returns',
            text: 'Unused items can be returned within 21 calendar days of delivery.',
          },
        ],
      },
      {
        case_id: 'support-21',
        variant: 'structured',
        position: 0,
        generation: {
          answer: 'The supplied documentation does not specify the cost of express delivery.',
          latency_ms: 330,
          input_tokens: 123,
          output_tokens: 15,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected abstain, detected abstain' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'Correctly abstains.',
            unsupported_claim: false,
          },
        ],
        retrieved: [
          {
            rank: 1,
            score: 2.31,
            section: 'Delivery',
            text: 'Express delivery takes 1–2 business days after dispatch.',
          },
        ],
      },
      {
        case_id: 'support-29',
        variant: 'structured',
        position: 0,
        generation: {
          answer:
            'The documentation mentions monthly invoice summaries only for business accounts and does not specify personal accounts.',
          latency_ms: 420,
          input_tokens: 123,
          output_tokens: 21,
          done_reason: 'stop',
          cached: false,
        },
        error: null,
        grades: [
          { grader: 'behavior', passed: true, score: 1, detail: 'expected abstain, detected abstain' },
          {
            grader: 'llm_judge',
            passed: true,
            score: 1,
            detail: 'Accurately notes omission for personal accounts.',
            unsupported_claim: false,
          },
        ],
        retrieved: [
          {
            rank: 1,
            score: 3.62,
            section: 'Billing and support',
            text: 'Business accounts can download a monthly invoice summary.',
          },
        ],
      },
    ],
  },
};

const demoLabels = new Map<string, LabelItem[]>();

function listItem(r: RunReport): RunListItem {
  return {
    id: r.id,
    name: r.name,
    model: r.model,
    provider: r.provider,
    dataset: r.dataset,
    status: r.status,
    source: r.source,
    created_at: r.created_at,
    progress: null,
    summary: r.summary,
  };
}

export const demoApi = {
  experiments: async (): Promise<Experiment[]> => DEMO_EXPERIMENTS,
  runs: async (): Promise<RunListItem[]> => Object.values(DEMO_REPORTS).map(listItem),
  run: async (id: string): Promise<RunReport> => {
    const found = DEMO_REPORTS[id];
    if (!found) throw new Error('Run not found in static demo.');
    return found;
  },
  startRun: async (): Promise<RunListItem> => {
    throw new Error(
      'Static demo is read-only. Clone the repo or run docker compose up to execute live runs.',
    );
  },
  deleteRun: async (): Promise<void> => {
    throw new Error('Static demo is read-only.');
  },
  labels: async (runId: string): Promise<LabelItem[]> => demoLabels.get(runId) ?? [],
  saveLabel: async (runId: string, body: LabelPayload): Promise<LabelItem> => {
    const item: LabelItem = {
      run_id: runId,
      variant: body.variant,
      case_id: body.case_id,
      passed: body.passed,
      unsupported_claim: body.unsupported_claim ?? false,
      reason: body.reason ?? '',
      updated_at: new Date().toISOString(),
    };
    const existing = (demoLabels.get(runId) ?? []).filter(
      (l) => !(l.variant === body.variant && l.case_id === body.case_id),
    );
    demoLabels.set(runId, [...existing, item]);
    return item;
  },
  calibration: async (runId: string, grader: string, variant = 'structured'): Promise<CalibrationReport> => {
    const report = DEMO_REPORTS[runId];
    const labels = demoLabels.get(runId) ?? [];
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    const disagreements: CalibrationReport['disagreements'] = [];
    for (const label of labels) {
      const result = report?.results.find((r) => r.case_id === label.case_id && r.variant === variant);
      const g = result?.grades.find((x) => x.grader === grader);
      if (g?.passed == null) continue;
      if (g.passed && label.passed) tp++;
      else if (!g.passed && !label.passed) tn++;
      else if (g.passed && !label.passed) {
        fp++;
        disagreements.push({
          case_id: label.case_id,
          grader_passed: g.passed,
          human_passed: label.passed,
          grader_detail: g.detail,
          human_reason: label.reason,
        });
      } else {
        fn++;
        disagreements.push({
          case_id: label.case_id,
          grader_passed: g.passed,
          human_passed: label.passed,
          grader_detail: g.detail,
          human_reason: label.reason,
        });
      }
    }
    const n = tp + tn + fp + fn;
    const agreement = n ? (tp + tn) / n : 0;
    const expected = n ? ((tp + fp) / n) * ((tp + fn) / n) + ((tn + fn) / n) * ((tn + fp) / n) : 0;
    const kappa =
      Math.abs(1 - expected) < 1e-9 ? (agreement === 1 ? 1 : 0) : (agreement - expected) / (1 - expected);
    return {
      run_id: runId,
      variant,
      grader,
      n,
      tp,
      tn,
      fp,
      fn,
      agreement,
      expected_agreement: expected,
      kappa,
      disagreements,
    };
  },
  compare: async (runA: string, runB: string, grader: string): Promise<RunComparison> => {
    const a = DEMO_REPORTS[runA];
    const b = DEMO_REPORTS[runB];
    if (!a || !b) throw new Error('Select two demo runs to compare.');
    let aOnly = 0;
    let bOnly = 0;
    let both = 0;
    let neither = 0;
    const cases = a.cases.map((c) => {
      const ra = a.results.find((r) => r.case_id === c.id);
      const rb = b.results.find((r) => r.case_id === c.id);
      const pa = ra?.grades.find((g) => g.grader === grader)?.passed ?? null;
      const pb = rb?.grades.find((g) => g.grader === grader)?.passed ?? null;
      if (pa != null && pb != null) {
        if (pa && pb) both++;
        else if (pa && !pb) aOnly++;
        else if (!pa && pb) bOnly++;
        else neither++;
      }
      return {
        case_id: c.id,
        question: c.question,
        expected_behavior: c.expected_behavior,
        reference_answer: c.reference_answer,
        answer_a: ra?.generation?.answer ?? null,
        answer_b: rb?.generation?.answer ?? null,
        passed_a: pa,
        passed_b: pb,
        changed: pa != null && pb != null && pa !== pb,
      };
    });
    const discord = aOnly + bOnly;
    const pValue = discord === 0 ? 1 : Number(Math.min(1, 2 / 2 ** discord).toFixed(4));
    return {
      run_a: a.id,
      run_b: b.id,
      name_a: `${a.name} (${a.model})`,
      name_b: `${b.name} (${b.model})`,
      variant_a: 'structured',
      variant_b: 'structured',
      grader,
      shared_cases: both + neither + aOnly + bOnly,
      a_passed: both + aOnly,
      b_passed: both + bOnly,
      a_only: aOnly,
      b_only: bOnly,
      both,
      neither,
      p_value: pValue,
      cases,
    };
  },
};
