"""Run a fixed-prompt, full-context support QA baseline."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from .prompt_benchmark import OPTIONS, PROMPTS, generate

DATA = Path(__file__).resolve().parents[2] / "data" / "support"
PROMPT = PROMPTS["structured"]


def run(dataset: Path, corpus: Path, endpoint: str, model: str) -> dict:
    dataset_bytes = dataset.read_bytes()
    corpus_bytes = corpus.read_bytes()
    context = corpus_bytes.decode("utf-8")
    cases = [json.loads(line) for line in dataset_bytes.decode("utf-8").splitlines() if line.strip()]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Use a nonempty dataset with unique case IDs")

    for case in cases:
        behavior = case["expected_behavior"]
        evidence = case["reference_evidence"]
        if behavior == "answer" and isinstance(evidence, str) and evidence and evidence in context:
            continue
        if behavior == "abstain" and evidence is None:
            continue
        raise ValueError(f"{case['id']}: invalid expected behavior or reference evidence")

    results = []
    for case in cases:
        try:
            response = generate(endpoint, model, PROMPT, {
                "question": case["question"],
                "evidence": [{"text": context}],
            })
        except (OSError, ValueError) as error:
            raise ValueError(f"{case['id']}: {error}") from error
        results.append({**case, **response})

    token_totals = {}
    for key in ("input_tokens", "output_tokens"):
        values = [result[key] for result in results if result[key] is not None]
        token_totals[key] = {"total": sum(values) if values else None, "cases": len(values)}

    return {
        "method": "full_context_prompt",
        "model": model,
        "thinking": False,
        "options": OPTIONS,
        "prompt": PROMPT,
        "dataset": dataset.name,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "corpus": corpus.name,
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "summary": {
            "cases": len(results),
            "answerable_cases": sum(case["expected_behavior"] == "answer" for case in results),
            "abstention_cases": sum(case["expected_behavior"] == "abstain" for case in results),
            "median_latency_ms": median(case["latency_ms"] for case in results),
            "generation_limit_cases": sum(case["done_reason"] == "length" for case in results),
            **token_totals,
        },
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "dev.jsonl")
    parser.add_argument("--corpus", type=Path, default=DATA / "policies.txt")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, default=Path("runs/support_prompt_baseline.json"))
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")
        report = run(args.dataset, args.corpus, args.endpoint, args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Baseline failed: {error}\n")
    print(f"Saved {report['summary']['cases']} cases to {args.output}")


if __name__ == "__main__":
    main()
