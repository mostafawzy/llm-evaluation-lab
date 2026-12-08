# LLM Evaluation Lab

A workbench for comparing prompting, RAG, and fine-tuning.

## Run the smoke benchmark

From the project root, with Python 3.10 or newer:

```sh
python -m pip install -r backend/requirements.txt
python -m backend.app.benchmark
python -m uvicorn app.main:app --app-dir backend
```

Open `http://127.0.0.1:8000/docs` to try the smoke endpoint. It uses three fixtures with fixed responses.
