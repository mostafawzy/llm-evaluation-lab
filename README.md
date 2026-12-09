# LLM Evaluation Lab

LLM Evaluation Lab tests how changes to an LLM system affect answer quality,
abstention, latency, and token usage. The current experiments establish prompt
baselines for future comparisons with retrieval-augmented generation (RAG) and
parameter-efficient fine-tuning (PEFT).

## Current experiments

| Experiment | What it measures | Dataset |
| --- | --- | --- |
| Support QA baseline | Answer correctness, abstention, latency, and token usage with a fixed prompt and the full handbook | [30 fictional support questions](data/support/dev.jsonl) |
| uv prompt comparison | How two prompts handle answering, clarification, and abstention with the same supplied evidence | [3 version-pinned uv cases](data/README.md) |
| Dashboard smoke test | Whether the React workbench and FastAPI API work together using deterministic responses | [3 integration fixtures](data/smoke.jsonl) |

The first support QA run with Qwen3-1.7B scored **17/20** on answerable questions
and **7/10** on abstention cases. Median wall-clock latency was **562 ms** on
cloud CPU. Quality scores come from manual review of one development run.
[Review rubric and run notes](docs/prompt-review.md)

## Run the model experiments

Use Python 3.10+ and start Ollama. From the project root, pull the model and run
either experiment.

```sh
ollama pull qwen3:1.7b
python -m backend.app.prompt_baseline
python -m backend.app.prompt_benchmark
```

The support baseline passes the [full handbook](data/support/policies.txt)
and one question at a time to the model. The uv experiment passes selected
evidence and compares two prompts across the same questions. Reports record
model responses, references for review, latency, token counts, and generation
settings.

| Command | Default report |
| --- | --- |
| `prompt_baseline` | `runs/support_prompt_baseline.json` |
| `prompt_benchmark` | `runs/uv_prompt_comparison.json` |

Use `--help` to see the experiment options and `--output` with a fresh path for
repeat runs.

## Run the dashboard

Use Python 3.10+ and Node 22.12+ or Node 24. From the project root:

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` in Bash or
`.venv\Scripts\Activate.ps1` in PowerShell. Install the API dependencies and start
FastAPI.

```sh
python -m pip install -r backend/requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

In a second terminal, start the React and TypeScript workbench.

```sh
cd frontend
npm ci
npm run dev
```

Open [the workbench](http://localhost:5173) and select **Run smoke test**.
The smoke test uses fixed responses and runs without Ollama or an API key.
The OpenAPI documentation is available at [localhost:8000/docs](http://127.0.0.1:8000/docs).
To run the smoke test from the project root using the CLI, use
`python -m backend.app.benchmark`.

## Repository layout

| Path | Contents |
| --- | --- |
| `backend/app/` | FastAPI routes, smoke benchmark, and Ollama experiment runners |
| `frontend/` | React, TypeScript, and Vite workbench |
| `data/` | Supporting documents and labeled evaluation cases |
| `docs/` | Review rubric and experiment results |

## Next experiment

Compare full-context prompting with RAG using the same model, instruction,
and questions. Change the context supplied to the model from the full
handbook to retrieved passages. Track retrieval quality alongside answer
correctness, abstention, latency, and token usage. Reserve a separate test
set for the final comparison.
