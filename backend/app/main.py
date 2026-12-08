from fastapi import FastAPI

from .benchmark import SMOKE_DATA, evaluate, smoke_predict


app = FastAPI(title="LLM Evaluation Lab")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/experiments/smoke")
def run_smoke() -> dict:
    return {"mode": "fixture", **evaluate(SMOKE_DATA, smoke_predict)}
