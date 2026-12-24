# LLM Evaluation Lab

[![CI](https://github.com/mostafawzy/llm-evaluation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafawzy/llm-evaluation-lab/actions/workflows/ci.yml)

LLM Evaluation Lab tests how changes to an LLM system affect answer quality,
abstention, latency, and token usage. Experiments are defined in YAML, run
against local Ollama models or any OpenAI-compatible API, scored with
deterministic graders and small-sample statistics (Wilson 95% confidence
intervals and exact McNemar paired tests), stored in SQLite, and browsed in a
React workbench.

## Current experiments

| Experiment | Config | What it measures | Dataset |
| --- | --- | --- | --- |
| Support QA baseline | [`experiments/support_baseline.yaml`](experiments/support_baseline.yaml) | Answer correctness, abstention, latency, and token usage with a fixed prompt and the full handbook | [30 fictional support questions](data/support/dev.jsonl) |
| Support QA RAG (BM25) | [`experiments/support_rag_bm25.yaml`](experiments/support_rag_bm25.yaml) | Same model and prompt with top-3 BM25 retrieved passages; tracks Recall@3 and MRR against `reference_evidence` | [30 fictional support questions](data/support/dev.jsonl) |
| Support QA RAG smoke | [`experiments/support_rag_smoke.yaml`](experiments/support_rag_smoke.yaml) | Real BM25 retrieval (18/20 Recall@3, 0.842 MRR) with deterministic fixture answers — runs offline | [30 fictional support questions](data/support/dev.jsonl) |
| Support QA (OpenAI-compatible) | [`experiments/support_baseline_openai.yaml`](experiments/support_baseline_openai.yaml) | Same support baseline against any OpenAI-compatible API (OpenAI, Gemini, Groq, vLLM, LM Studio) | [30 fictional support questions](data/support/dev.jsonl) |
| uv prompt comparison | [`experiments/uv_prompt_comparison.yaml`](experiments/uv_prompt_comparison.yaml) | Paired comparison of two prompts on answering, clarification, and abstention with alternating order | [3 version-pinned uv cases](data/README.md) |
| Smoke test | [`experiments/smoke.yaml`](experiments/smoke.yaml) | Deterministic integration check with fixed responses, no model or API key required | [3 integration fixtures](data/smoke.jsonl) |

The first support QA run with Qwen3-1.7B scored **17/20** on answerable questions
and **7/10** on abstention cases. Median wall-clock latency was **562 ms** on
cloud CPU. Quality scores come from manual review of one development run.
[Review rubric and run notes](docs/prompt-review.md)

## Quick start

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Node 22+ (for the
dashboard).

```sh
uv sync
uv run evallab run experiments/smoke.yaml
uv run evallab run experiments/support_rag_smoke.yaml
```

### Run model experiments

Start Ollama and pull the default model, then run any experiment config:

```sh
ollama pull qwen3:1.7b
uv run evallab run experiments/support_baseline.yaml
uv run evallab run experiments/support_rag_bm25.yaml
uv run evallab run experiments/uv_prompt_comparison.yaml
```

To run against an OpenAI-compatible endpoint, set `OPENAI_API_KEY` (or edit
`base_url` and `api_key_env` in the YAML config):

```sh
export OPENAI_API_KEY=...
uv run evallab run experiments/support_baseline_openai.yaml
```

Useful CLI commands:

| Command | Purpose |
| --- | --- |
| `uv run evallab run <config.yaml> [--output report.json]` | Run an experiment, store it in SQLite (`runs/evallab.db`), and optionally write JSON |
| `uv run evallab list` | List stored runs, newest first |
| `uv run evallab show <run_id>` | Print a run's summary table, Recall@k/MRR, and McNemar comparisons |
| `uv run evallab compare <run_a> <run_b> [--grader behavior]` | Paired exact McNemar test across two stored runs on shared cases |
| `uv run evallab calibrate <run_id> <labels.jsonl> [--grader llm_judge]` | Compute Cohen's κ and list disagreements between an automated grader and human labels |
| `uv run evallab export <run_id>` | Export a stored run as JSON |
| `uv run evallab import-legacy <path.json>` | Import JSON reports produced by the original scripts |

## Run the dashboard

Start the FastAPI server from the project root:

```sh
uv run uvicorn evallab.api:app --reload
```

In a second terminal, start the React and TypeScript workbench:

```sh
cd frontend
npm ci
npm run dev
```

Open [the workbench](http://localhost:5173) to launch experiments, monitor live
progress, inspect stored runs (with 95% CI bars, Recall@k/MRR, and retrieved
passages), record inline **Human Review** labels with live **Cohen's κ**
calibration, and **Compare runs** side by side with exact McNemar p-values.
OpenAPI documentation is available at [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Run with Docker Compose

Start the API and dashboard together (with `runs/` mounted for SQLite persistence):

```sh
docker compose up --build
```

Add `--profile ollama` to also start a local Ollama container.

## Development and checks

```sh
# Backend: lint, format check, strict mypy, pytest with coverage
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest

# Frontend: Biome lint, Vitest, TypeScript + Vite build
cd frontend
npm run lint && npm test && npm run build
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/evallab/` | Core package: Pydantic schema, async providers, runner, graders, statistics, SQLite store, Typer CLI, and FastAPI app |
| `experiments/` | YAML experiment definitions |
| `data/` | Supporting documents and labeled evaluation datasets |
| `tests/` | Backend unit and integration tests (mocked HTTP with `respx`) |
| `frontend/` | React 19, TypeScript, TanStack Query, Vite, Vitest, and Biome workbench |
| `docs/` | Review rubric and experiment results |

## Next experiment

Compare full-context prompting with RAG using the same model, instruction,
and questions. Change the context supplied to the model from the full
handbook to retrieved passages. Track retrieval quality (Recall@k, MRR)
alongside answer correctness, abstention, latency, and token usage, and add an
LLM-as-judge grader calibrated against the manual labels with Cohen's κ. Reserve
a separate test set for the final comparison.
