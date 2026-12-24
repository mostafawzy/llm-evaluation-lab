import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import {
  api,
  type GraderSummary,
  type LabelItem,
  type RunListItem,
  type RunReport,
  type Summary,
} from './api';
import { CompareRuns } from './CompareRuns';
import { formatDate, ms, passRate, percent } from './format';

const POLL_MS = 1000;

export function App() {
  const [tab, setTab] = useState<'workbench' | 'compare'>('workbench');
  const [selected, setSelected] = useState<string>();
  const runs = useQuery({
    queryKey: ['runs'],
    queryFn: api.runs,
    refetchInterval: (query) => (query.state.data?.some((run) => run.status === 'running') ? POLL_MS : false),
  });

  return (
    <main>
      <header>
        <div>
          <h1>LLM Evaluation Lab</h1>
          <p>Run config-driven experiments, review answers, and compare models with confidence intervals.</p>
        </div>
        <nav className="tabs" aria-label="Views">
          <button
            type="button"
            className={tab === 'workbench' ? '' : 'secondary'}
            onClick={() => setTab('workbench')}
          >
            Workbench
          </button>
          <button
            type="button"
            className={tab === 'compare' ? '' : 'secondary'}
            onClick={() => setTab('compare')}
          >
            Compare runs
          </button>
        </nav>
      </header>

      {tab === 'workbench' ? (
        <>
          <Experiments onStarted={setSelected} />
          <Runs runs={runs} selected={selected} onSelect={setSelected} />
          {selected && <RunDetail id={selected} onClose={() => setSelected(undefined)} />}
        </>
      ) : (
        <CompareRuns runs={runs.data ?? []} />
      )}
    </main>
  );
}

function Experiments({ onStarted }: { onStarted: (id: string) => void }) {
  const client = useQueryClient();
  const experiments = useQuery({ queryKey: ['experiments'], queryFn: api.experiments });
  const start = useMutation({
    mutationFn: api.startRun,
    onSuccess: (run) => {
      client.invalidateQueries({ queryKey: ['runs'] });
      onStarted(run.id);
    },
  });

  return (
    <section aria-labelledby="experiments">
      <h2 id="experiments">Experiments</h2>
      {experiments.error && <p role="alert">{experiments.error.message}</p>}
      {start.error && <p role="alert">{start.error.message}</p>}
      <div className="cards">
        {experiments.data?.map((experiment) => (
          <article key={experiment.name} className="card">
            <h3>{experiment.name}</h3>
            <p>{experiment.description}</p>
            <dl>
              <dt>Model</dt>
              <dd>
                {experiment.model} <span className="muted">({experiment.provider})</span>
              </dd>
              <dt>Dataset</dt>
              <dd>{experiment.dataset}</dd>
              <dt>Prompts</dt>
              <dd>{experiment.variants.join(', ')}</dd>
            </dl>
            <button type="button" onClick={() => start.mutate(experiment.name)} disabled={start.isPending}>
              Run {experiment.name}
            </button>
          </article>
        ))}
      </div>
    </section>
  );
}

function headline(summary: Summary | null): string {
  if (!summary) return '–';
  return Object.entries(summary.variants)
    .map(([variant, s]) => {
      const grade = s.graders.behavior ?? Object.values(s.graders)[0];
      return `${variant}: ${grade ? `${grade.passed}/${grade.total}` : '–'}`;
    })
    .join(' · ');
}

function Status({ run }: { run: Pick<RunListItem, 'status' | 'progress'> }) {
  const label =
    run.status === 'running' && run.progress ? `running ${run.progress[0]}/${run.progress[1]}` : run.status;
  return <span className={`badge ${run.status}`}>{label}</span>;
}

function Runs({
  runs,
  selected,
  onSelect,
}: {
  runs: { data?: RunListItem[]; error: Error | null };
  selected?: string;
  onSelect: (id: string) => void;
}) {
  return (
    <section aria-labelledby="runs">
      <h2 id="runs">Runs</h2>
      {runs.error && <p role="alert">{runs.error.message}</p>}
      {runs.data?.length === 0 && <p>No runs yet. Start an experiment above.</p>}
      {!!runs.data?.length && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Experiment</th>
                <th>Model</th>
                <th>Status</th>
                <th>Behavior passes</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((run) => (
                <tr key={run.id} aria-selected={run.id === selected}>
                  <th scope="row">
                    <button type="button" className="link" onClick={() => onSelect(run.id)}>
                      {run.name}
                    </button>
                    {run.source === 'legacy' && <span className="muted"> (imported)</span>}
                  </th>
                  <td>{run.model}</td>
                  <td>
                    <Status run={run} />
                  </td>
                  <td>{headline(run.summary)}</td>
                  <td>{formatDate(run.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function RunDetail({ id, onClose }: { id: string; onClose: () => void }) {
  const client = useQueryClient();
  const run = useQuery({
    queryKey: ['run', id],
    queryFn: () => api.run(id),
    refetchInterval: (query) => (query.state.data?.status === 'running' ? POLL_MS : false),
  });
  const labels = useQuery({
    queryKey: ['labels', id],
    queryFn: () => api.labels(id),
  });
  const saveLabel = useMutation({
    mutationFn: (payload: { variant: string; case_id: string; passed: boolean }) =>
      api.saveLabel(id, payload),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['labels', id] });
      client.invalidateQueries({ queryKey: ['calibration', id] });
    },
  });
  const remove = useMutation({
    mutationFn: () => api.deleteRun(id),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['runs'] });
      onClose();
    },
  });

  const report = run.data;
  const firstVariant = report?.results[0]?.variant;
  const primaryGrader = report?.summary?.variants[firstVariant ?? '']?.graders.llm_judge
    ? 'llm_judge'
    : 'behavior';
  const hasLabels = (labels.data?.length ?? 0) > 0;
  const calibration = useQuery({
    queryKey: ['calibration', id, primaryGrader, firstVariant],
    queryFn: () => api.calibration(id, primaryGrader, firstVariant),
    enabled: Boolean(report && hasLabels && firstVariant),
  });

  if (run.error) return <p role="alert">{run.error.message}</p>;
  if (!report) return <p role="status">Loading run…</p>;

  const labelMap = new Map<string, LabelItem>(
    (labels.data ?? []).map((l) => [`${l.variant}:${l.case_id}`, l]),
  );

  return (
    <section aria-labelledby="detail" className="detail">
      <div className="detail-head">
        <h2 id="detail">
          {report.name} <span className="muted">· {report.model}</span>
        </h2>
        <div className="actions">
          <button type="button" className="secondary" onClick={onClose}>
            Close
          </button>
          <button type="button" className="danger" onClick={() => remove.mutate()}>
            Delete run
          </button>
        </div>
      </div>
      <p>
        <Status run={{ status: report.status, progress: null }} /> Dataset {report.dataset}{' '}
        <code title={report.dataset_sha256}>{report.dataset_sha256.slice(0, 10)}</code>
        {report.corpus && <> · corpus {report.corpus}</>} · run <code>{report.id}</code>
      </p>
      {report.error && <p role="alert">{report.error}</p>}
      {report.summary && <SummaryTable summary={report.summary} />}
      {calibration.data && (
        <section className="stats-strip" aria-label="Human calibration">
          <div className="stat">
            <span className="muted">Human reviewed</span>
            <strong>{calibration.data.n} cases</strong>
          </div>
          <div className="stat">
            <span className="muted">Agreement vs {calibration.data.grader}</span>
            <strong>{percent(calibration.data.agreement)}</strong>
          </div>
          <div className="stat">
            <span className="muted">Cohen&apos;s κ</span>
            <strong>{calibration.data.kappa.toFixed(3)}</strong>
          </div>
          <div className="stat">
            <span className="muted">Disagreements</span>
            <strong>{calibration.data.disagreements.length}</strong>
          </div>
        </section>
      )}
      <CaseTable
        report={report}
        labels={labelMap}
        onReview={(variant, caseId, passed) => saveLabel.mutate({ variant, case_id: caseId, passed })}
      />
    </section>
  );
}

function RateBar({ grade }: { grade: GraderSummary | undefined }) {
  if (!grade || grade.rate == null) return <>–</>;
  const low = (grade.ci95?.[0] ?? grade.rate) * 100;
  const high = (grade.ci95?.[1] ?? grade.rate) * 100;
  return (
    <div>
      <div>{passRate(grade)}</div>
      <div className="bar-track" aria-hidden="true">
        <div className="bar-fill" style={{ width: `${grade.rate * 100}%` }} />
        <div className="bar-ci" style={{ left: `${low}%`, width: `${Math.max(1, high - low)}%` }} />
      </div>
    </div>
  );
}

function SummaryTable({ summary }: { summary: Summary }) {
  const graders = [...new Set(Object.values(summary.variants).flatMap((v) => Object.keys(v.graders)))].sort();
  const hasRetrieval = Object.values(summary.variants).some((v) => v.retrieval != null);
  return (
    <>
      <h3>Summary</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Prompt</th>
              {graders.map((g) => (
                <th key={g}>{g}</th>
              ))}
              {hasRetrieval && (
                <>
                  <th>Recall@k</th>
                  <th>MRR</th>
                </>
              )}
              <th>p50</th>
              <th>p95</th>
              <th>Output tokens</th>
              <th>Errors</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(summary.variants).map(([name, v]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                {graders.map((g) => (
                  <td key={g}>
                    <RateBar grade={v.graders[g]} />
                  </td>
                ))}
                {hasRetrieval && (
                  <>
                    <td>
                      {v.retrieval?.recall_at_k != null
                        ? `${v.retrieval.hits}/${v.retrieval.total} (${percent(v.retrieval.recall_at_k)} @${v.retrieval.top_k})`
                        : '–'}
                    </td>
                    <td>{v.retrieval?.mrr != null ? v.retrieval.mrr.toFixed(3) : '–'}</td>
                  </>
                )}
                <td>{ms(v.latency_ms_p50)}</td>
                <td>{ms(v.latency_ms_p95)}</td>
                <td>{v.output_tokens ?? '–'}</td>
                <td>{v.errors}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {summary.comparisons.map((c) => (
        <p key={`${c.grader}-${c.a}-${c.b}`} className="muted">
          McNemar on {c.grader}: only {c.a} passed {c.a_only}, only {c.b} passed {c.b_only}, p = {c.p_value}
        </p>
      ))}
    </>
  );
}

function CaseTable({
  report,
  labels,
  onReview,
}: {
  report: RunReport;
  labels: Map<string, LabelItem>;
  onReview: (variant: string, caseId: string, passed: boolean) => void;
}) {
  const cases = new Map(report.cases.map((c) => [c.id, c]));
  return (
    <>
      <h3>Cases &amp; Human Review</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Question</th>
              <th>Expected</th>
              <th>Prompt</th>
              <th>Answer</th>
              <th>Grades</th>
              <th>Review</th>
            </tr>
          </thead>
          <tbody>
            {report.results.map((r) => {
              const c = cases.get(r.case_id);
              const label = labels.get(`${r.variant}:${r.case_id}`);
              return (
                <tr key={`${r.case_id}-${r.variant}`}>
                  <th scope="row">{c?.question ?? r.case_id}</th>
                  <td>
                    <span className="muted">{c?.expected_behavior}</span>
                    <br />
                    {c?.reference_answer}
                  </td>
                  <td>{r.variant}</td>
                  <td className="answer">
                    {r.error ? <em>{r.error}</em> : r.generation?.answer}
                    {!!r.retrieved?.length && (
                      <details>
                        <summary className="muted">Retrieved ({r.retrieved.length})</summary>
                        <ol>
                          {r.retrieved.map((chunk) => (
                            <li key={chunk.rank}>
                              {chunk.section && <strong>[{chunk.section}] </strong>}
                              {chunk.text} <span className="muted">({chunk.score})</span>
                            </li>
                          ))}
                        </ol>
                      </details>
                    )}
                  </td>
                  <td>
                    {r.grades.map((g) => (
                      <span
                        key={g.grader}
                        className={`badge ${g.passed == null ? '' : g.passed ? 'pass' : 'fail'}`}
                        title={g.detail}
                      >
                        {g.grader}
                        {g.score != null && g.grader === 'reference_overlap' ? ` ${percent(g.score)}` : ''}
                        {g.unsupported_claim ? ' · unsupported claim' : ''}
                      </span>
                    ))}
                  </td>
                  <td>
                    <div className="review-btns">
                      <button
                        type="button"
                        className={label?.passed === true ? 'review-pass' : 'secondary'}
                        onClick={() => onReview(r.variant, r.case_id, true)}
                      >
                        Pass
                      </button>
                      <button
                        type="button"
                        className={label?.passed === false ? 'danger' : 'secondary'}
                        onClick={() => onReview(r.variant, r.case_id, false)}
                      >
                        Fail
                      </button>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}
