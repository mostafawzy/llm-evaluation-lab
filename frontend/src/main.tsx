import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { runSmoke, type SmokeResult } from './api';
import './style.css';

function App() {
  const [result, setResult] = useState<SmokeResult>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  async function run() {
    setPending(true);
    setResult(undefined);
    setError('');
    try {
      setResult(await runSmoke());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The request failed.');
    } finally {
      setPending(false);
    }
  }

  return (
    <main>
      <header>
        <div>
          <h1>LLM Evaluation Lab</h1>
          <p>Verify the evaluator with a three-case smoke dataset and fixed responses.</p>
        </div>
        <button onClick={run} disabled={pending}>{pending ? 'Running…' : 'Run smoke test'}</button>
      </header>
      {error && <p role="alert">{error}</p>}
      {result && (
        <section aria-labelledby="results">
          <h2 id="results">Smoke test results</h2>
          <p role="status">{result.case_count} cases · {Math.round(result.exact_match * 100)}% exact match</p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Question</th><th>Expected</th><th>Actual</th><th>Result</th></tr>
              </thead>
              <tbody>
                {result.cases.map(item => (
                  <tr key={item.id}>
                    <th scope="row">{item.question}</th>
                    <td>{item.expected}</td><td>{item.actual}</td>
                    <td>{item.correct ? 'Pass' : 'Fail'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </main>
  );
}

createRoot(document.getElementById('root')!).render(<App />);
