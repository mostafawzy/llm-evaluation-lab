import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { api, type RunListItem } from './api';
import { percent } from './format';

export function CompareRuns({ runs }: { runs: RunListItem[] }) {
  const completed = runs.filter((r) => r.status === 'completed');
  const [runA, setRunA] = useState(completed[0]?.id ?? '');
  const [runB, setRunB] = useState(completed[1]?.id ?? completed[0]?.id ?? '');
  const [grader, setGrader] = useState('behavior');
  const [onlyChanged, setOnlyChanged] = useState(false);

  const comparison = useQuery({
    queryKey: ['compare', runA, runB, grader],
    queryFn: () => api.compare(runA, runB, grader),
    enabled: Boolean(runA && runB),
  });

  if (completed.length < 2) {
    return (
      <section aria-labelledby="compare-heading">
        <h2 id="compare-heading">Compare runs</h2>
        <p className="muted">Complete at least two runs to compare them side by side.</p>
      </section>
    );
  }

  const data = comparison.data;
  const rows = data ? (onlyChanged ? data.cases.filter((c) => c.changed) : data.cases) : [];

  return (
    <section aria-labelledby="compare-heading">
      <h2 id="compare-heading">Compare runs</h2>
      <div className="controls">
        <label>
          Run A
          <select value={runA} onChange={(e) => setRunA(e.target.value)}>
            {completed.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} · {r.model} ({r.id})
              </option>
            ))}
          </select>
        </label>
        <label>
          Run B
          <select value={runB} onChange={(e) => setRunB(e.target.value)}>
            {completed.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} · {r.model} ({r.id})
              </option>
            ))}
          </select>
        </label>
        <label>
          Grader
          <select value={grader} onChange={(e) => setGrader(e.target.value)}>
            <option value="behavior">behavior</option>
            <option value="reference_overlap">reference_overlap</option>
            <option value="exact_match">exact_match</option>
            <option value="llm_judge">llm_judge</option>
          </select>
        </label>
        <label className="checkbox">
          <input type="checkbox" checked={onlyChanged} onChange={(e) => setOnlyChanged(e.target.checked)} />
          Changed cases only
        </label>
      </div>

      {comparison.error && <p role="alert">{comparison.error.message}</p>}
      {data && (
        <>
          <div className="stats-strip">
            <div className="stat">
              <span className="muted">Run A ({data.variant_a})</span>
              <strong>
                {data.a_passed}/{data.shared_cases} ({percent(data.a_passed / data.shared_cases)})
              </strong>
            </div>
            <div className="stat">
              <span className="muted">Run B ({data.variant_b})</span>
              <strong>
                {data.b_passed}/{data.shared_cases} ({percent(data.b_passed / data.shared_cases)})
              </strong>
            </div>
            <div className="stat">
              <span className="muted">Disagreements</span>
              <strong>
                A only: {data.a_only} · B only: {data.b_only}
              </strong>
            </div>
            <div className="stat">
              <span className="muted">McNemar exact p</span>
              <strong>{data.p_value}</strong>
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Question</th>
                  <th>Run A ({data.name_a})</th>
                  <th>Run B ({data.name_b})</th>
                  <th>Diff</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((c) => (
                  <tr key={c.case_id} className={c.changed ? 'changed-row' : undefined}>
                    <th scope="row">
                      {c.question}
                      <div className="muted">Expected: {c.expected_behavior}</div>
                    </th>
                    <td className="answer">
                      <span className={`badge ${c.passed_a ? 'pass' : 'fail'}`}>
                        {c.passed_a == null ? '–' : c.passed_a ? 'Pass' : 'Fail'}
                      </span>
                      <div>{c.answer_a ?? '–'}</div>
                    </td>
                    <td className="answer">
                      <span className={`badge ${c.passed_b ? 'pass' : 'fail'}`}>
                        {c.passed_b == null ? '–' : c.passed_b ? 'Pass' : 'Fail'}
                      </span>
                      <div>{c.answer_b ?? '–'}</div>
                    </td>
                    <td>
                      {c.changed ? (
                        <span className={`badge ${c.passed_b ? 'pass' : 'fail'}`}>
                          {c.passed_b ? 'Improved' : 'Regressed'}
                        </span>
                      ) : (
                        <span className="muted">Same</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
