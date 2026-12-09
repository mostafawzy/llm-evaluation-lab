# LLM Evaluation Lab

FastAPI runs experiments and exposes the results. React, TypeScript and Vite provide the workbench. The smoke route uses deterministic fixtures so the integration can run without an API key or GPU.

```text
llm-evaluation-lab/
├── backend/
│   ├── app/
│   │   ├── main.py           FastAPI routes
│   │   └── benchmark.py      Dataset loading, scoring and CLI
│   └── requirements.txt
├── data/
│   └── smoke.jsonl           Three synthetic integration cases
└── frontend/
    ├── src/
    │   ├── api.ts            Typed API client
    │   ├── main.tsx          Workbench
    │   └── style.css
    ├── package.json
    └── vite.config.ts
```

## Run locally

Use Python 3.10+ and Node 22.12+ (or Node 24). In the project root:

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` in Bash or `.venv\Scripts\Activate.ps1` in PowerShell. Start the API:

```sh
python -m pip install -r backend/requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

In a second terminal from the project root:

```sh
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and select **Run smoke test**. API docs are at http://127.0.0.1:8000/docs. The CLI is also available from the root via `python -m backend.app.benchmark`.

## Compare two prompts with Ollama

Start Ollama and run these commands from the project root:

```sh
ollama pull qwen3:1.7b
python -m backend.app.prompt_benchmark
```

The CLI evaluates both prompts on the same three version-pinned [uv cases](data/README.md) and saves six responses to `runs/uv_prompt_comparison.json`. Use `--output runs/second_run.json` for another run. Each pair includes the reference answer and evidence for manual review, together with wall-clock latency, Ollama token counts, and generation settings. Use the [review rubric](docs/prompt-review.md) to score answer correctness, clarification, and abstention. The dashboard smoke test still uses fixed responses.
