"""Run a deterministic integration check through the same contract as future experiments."""

import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter


SMOKE_DATA = Path(__file__).resolve().parents[2] / "data" / "smoke.jsonl"
Predictor = Callable[[str], str]


def evaluate(dataset: Path, predict: Predictor) -> dict:
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise ValueError("Evaluation dataset is empty")
    results = []
    for case in cases:
        started = perf_counter()
        actual = predict(case["question"])
        latency_ms = (perf_counter() - started) * 1000
        results.append({
            "id": case["id"],
            "question": case["question"],
            "expected": case["answer"],
            "actual": actual,
            "correct": actual.strip().casefold() == case["answer"].strip().casefold(),
            "latency_ms": round(latency_ms, 3),
        })
    return {
        "dataset": dataset.stem,
        "case_count": len(results),
        "exact_match": sum(result["correct"] for result in results) / len(results),
        "cases": results,
    }


def smoke_predict(question: str) -> str:
    answers = {
        "What is the default port?": "8080",
        "What is the default timeout?": "30 seconds",
    }
    return answers.get(question, "INSUFFICIENT_EVIDENCE")


if __name__ == "__main__":
    print(json.dumps(evaluate(SMOKE_DATA, smoke_predict), indent=2))
