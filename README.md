# LLM Evaluation Lab

[![CI](https://github.com/mostafawzy/llm-evaluation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafawzy/llm-evaluation-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)

A reproducible, config-driven **LLM evaluation workbench** for comparing **Prompting**, **RAG (BM25 / Dense Embeddings / Hybrid RRF)**, and **PEFT / LoRA Fine-Tuning** on answer quality, abstention, retrieval recall, latency, and token usage.

> **Interactive Demo:** Once GitHub Pages is enabled on `main`, explore the read-only workbench (including side-by-side run comparison and in-browser Cohen's κ calibration) at `https://mostafawzy.github.io/llm-evaluation-lab/`.

## Architecture

```mermaid
flowchart LR
  YAML["Experiment / Train YAML"] --> RUN["Async Runner (evallab)"]
  DATA["Disjoint Splits (train / dev / test)"] --> RUN
  RUN --> CTX["Context: Full-Context · RAG (BM25 / Dense / Hybrid) · None (PEFT)"]
  RUN --> PROV["Providers: Ollama · OpenAI-compatible · Fixture"]
  RUN --> GRD["Graders: exact · behavior · overlap · LLM-as-Judge"]
  RUN -. "GenAI spans" .-> OTEL["OpenTelemetry / Langfuse / Phoenix"]
  GRD --> DB[("SQLite / SQLModel")]
  DB --> STATS["Wilson 95% CI · McNemar · Recall@k · MRR · Cohen's κ"]
  DB --> API["FastAPI + SSE"]
  API --> UI["React 19 Workbench (Runs · Compare · Human Review)"]
```

## Techniques & Experiments

| Technique | Config | Context | What it measures | Dataset |
| --- | --- | --- | --- | --- |
| **Full-Context Prompting** | [`experiments/support_baseline.yaml`](experiments/support_baseline.yaml) | Full handbook | Answer correctness, abstention, latency, tokens | [dev (30)](data/support/dev.jsonl) / [test (20)](data/support/test.jsonl) |
| **RAG (BM25 / Dense / Hybrid)** | [`experiments/support_rag_bm25.yaml`](experiments/support_rag_bm25.yaml) | Top-3 retrieved passages | Recall@3, MRR + answer/abstention/tokens | [dev (30)](data/support/dev.jsonl) / [test (20)](data/support/test.jsonl) |
| **PEFT / LoRA Fine-Tuning** | [`training/support_lora.yaml`](training/support_lora.yaml) → [`experiments/support_peft_lora.yaml`](experiments/support_peft_lora.yaml) | None (parametric) | Fine-tuned LoRA adapter via TRL + Ollama `Modelfile` | [train (24)](data/support/train.jsonl) → [test (20)](data/support/test.jsonl) |
| **Prompt A/B Comparison** | [`experiments/uv_prompt_comparison.yaml`](experiments/uv_prompt_comparison.yaml) | Case evidence | Alternating-order paired comparison (McNemar) | [uv cases (3)](data/README.md) |
| **OpenAI-Compatible API** | [`experiments/support_baseline_openai.yaml`](experiments/support_baseline_openai.yaml) | Full handbook | OpenAI, Gemini, Groq, vLLM, LM Studio | [dev (30)](data/support/dev.jsonl) |
| **Offline Smoke & RAG Smoke** | [`experiments/smoke.yaml`](experiments/smoke.yaml), [`experiments/support_rag_smoke.yaml`](experiments/support_rag_smoke.yaml) | Fixture / BM25 | Deterministic CI checks (18/20 = 90% Recall@3, 0.842 MRR) | [smoke (3)](data/smoke.jsonl), [dev (30)](data/support/dev.jsonl) |

The first live Qwen3-1.7B support baseline scored **17/20** on answerable questions and **7/10** on abstention cases (562 ms median latency on cloud CPU). [Review rubric and run notes](docs/prompt-review.md)

## Quick start

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Node 22+ (for the dashboard).

```sh
uv sync
uv run evallab run experiments/smoke.yaml
uv run evallab run experiments/support_rag_smoke.yaml
```

### 1. Run Ollama or OpenAI-compatible evaluations

```sh
ollama pull qwen3:1.7b
uv run evallab run experiments/support_baseline.yaml
uv run evallab run experiments/support_rag_bm25.yaml
uv run evallab run experiments/uv_prompt_comparison.yaml
```

For OpenAI, Gemini, Groq, vLLM, or LM Studio:

```sh
export OPENAI_API_KEY=...
uv run evallab run experiments/support_baseline_openai.yaml
```

### 2. PEFT / LoRA fine-tuning pipeline

Validate split leakage and export chat SFT JSONL + Ollama `Modelfile` (no GPU required):

```sh
uv run evallab train training/support_lora.yaml --dry-run
```

Run LoRA SFT (PyTorch + Hugging Face PEFT + TRL), register in Ollama, and evaluate on the held-out test set:

```sh
uv sync --extra peft
uv run evallab train training/support_lora.yaml
ollama create qwen3-support-lora -f runs/peft/support-lora/Modelfile
uv run evallab run experiments/support_peft_lora.yaml
```

### 3. Automated grading, calibration & OpenTelemetry tracing

- **LLM-as-Judge:** Add `llm_judge` to `graders:` and a `judge:` block in any experiment YAML to score against the rubric from [docs/prompt-review.md](docs/prompt-review.md) (with Pydantic JSON validation and `unsupported_claim` flags).
- **Judge Calibration:** Measure agreement against manual labels with Cohen's κ:
  ```sh
  uv run evallab calibrate <run_id> human_labels.jsonl --grader llm_judge
  ```
- **OpenTelemetry GenAI Tracing:**
  ```sh
  uv sync --extra tracing
  EVALLAB_OTEL_EXPORTER=otlp OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces \
    uv run evallab run experiments/support_rag_bm25.yaml
  ```

### CLI reference

| Command | Purpose |
| --- | --- |
| `uv run evallab run <config.yaml> [--output report.json]` | Run an experiment, store in SQLite (`runs/evallab.db`), and optionally write JSON |
| `uv run evallab train <train.yaml> [--dry-run]` | Check train/dev/test leakage, export SFT JSONL + Ollama `Modelfile`, and run LoRA SFT |
| `uv run evallab list` / `show <run_id>` | List stored runs or inspect pass rates (Wilson 95% CI), Recall@k, MRR, and McNemar stats |
| `uv run evallab compare <run_a> <run_b> [--grader behavior]` | Paired exact McNemar test across two runs on shared cases |
| `uv run evallab calibrate <run_id> <labels.jsonl>` | Cohen's κ and disagreement report vs human rubric labels |
| `uv run evallab export <run_id>` / `import-legacy <file.json>` | Export JSON or import reports from legacy scripts |

## Run the dashboard

```sh
# Terminal 1: FastAPI backend (OpenAPI docs at http://127.0.0.1:8000/docs)
uv run uvicorn evallab.api:app --reload

# Terminal 2: React 19 + TanStack Query workbench (http://localhost:5173)
cd frontend && npm ci && npm run dev
```

Or run the full stack with Docker Compose (add `--profile ollama` to include a local Ollama container):

```sh
docker compose up --build
```

## Development and checks

```sh
# Backend: Ruff, strict mypy, pytest (unit + mocked HTTP)
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest

# Frontend: Biome, Vitest, TypeScript + Vite build, Playwright E2E
cd frontend
npm run lint && npm test && npm run build
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/evallab/` | Core package: schema, providers, RAG retrievers, graders, LLM judge, PEFT/LoRA trainer, OpenTelemetry tracing, stats, SQLite store, CLI, FastAPI + SSE |
| `experiments/` | YAML evaluation configs (baseline, RAG, PEFT, OpenAI-compatible, held-out test, smoke) |
| `training/` | YAML PEFT/LoRA training configs |
| `data/` | Policy handbook and disjoint `train` / `dev` / `test` splits, plus `uv` and `smoke` sets |
| `tests/` | Backend unit and integration tests |
| `frontend/` | React 19 workbench (Runs, Compare Runs, inline Human Review + live κ, static demo mode, Vitest, Playwright E2E) |
| `docs/` | Review rubric and experiment notes |
