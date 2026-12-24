# Contributing to LLM Evaluation Lab

Contributions are welcome — whether it's a new dataset, grader, retrieval strategy, provider, or dashboard improvement.

## Local setup

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Node 22+.

```sh
uv sync
cd frontend && npm ci
```

Optional extras:

```sh
uv sync --extra peft      # PyTorch, Transformers, PEFT, TRL for LoRA fine-tuning
uv sync --extra tracing   # OpenTelemetry SDK + OTLP exporter
```

## Before opening a pull request

Run the exact checks enforced by CI:

```sh
# Backend
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest

# CLI smoke, RAG, and PEFT dry-run
uv run evallab run experiments/smoke.yaml --no-save
uv run evallab run experiments/support_rag_smoke.yaml --no-save
uv run evallab train training/support_lora.yaml --dry-run

# Frontend
cd frontend
npm run lint && npm test && npm run build
```

## Dataset & experiment hygiene

- Keep `train.jsonl`, `dev.jsonl`, and `test.jsonl` strictly disjoint; `evallab train` enforces zero verbatim question leakage automatically.
- Every `expected_behavior: "answer"` case evaluated against a corpus must include a `reference_evidence` substring present in that corpus.
- Record fixed seeds, `temperature: 0`, and dataset/corpus SHA-256 hashes for reproducible runs.
