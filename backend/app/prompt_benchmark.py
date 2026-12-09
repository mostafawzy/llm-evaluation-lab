"""Compare two prompts on the same evidence using Ollama."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATASET = Path(__file__).resolve().parents[2] / "data" / "uv_dev.jsonl"
PROMPTS = {
    "basic": "Answer the question using the supplied documentation.",
    "structured": (
        "Answer directly when the documentation supports an answer. "
        "If the request is ambiguous, ask one clarifying question. "
        "If the documentation does not establish the answer, say so. "
        "Keep the response concise."
    ),
}
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 192}


def generate(endpoint: str, model: str, instruction: str, case: dict) -> dict:
    evidence = "\n\n".join(passage["text"] for passage in case["evidence"])
    request = Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=json.dumps({
            "model": model,
            "stream": False,
            "think": False,
            "options": OPTIONS,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": f"Documentation:\n{evidence}\n\nQuestion: {case['question']}"},
            ],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = perf_counter()
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    latency_ms = round((perf_counter() - started) * 1000, 2)
    answer = result.get("message", {}).get("content")
    if not result.get("done") or not isinstance(answer, str) or not answer.strip():
        raise ValueError("Ollama returned an incomplete or empty response")
    return {
        "answer": answer,
        "latency_ms": latency_ms,
        "input_tokens": result.get("prompt_eval_count"),
        "output_tokens": result.get("eval_count"),
        "model_load_ns": result.get("load_duration"),
        "done_reason": result.get("done_reason"),
    }


def compare(dataset: Path, endpoint: str, model: str) -> dict:
    source = dataset.read_bytes()
    cases = [json.loads(line) for line in source.decode("utf-8").splitlines() if line.strip()]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Use a nonempty dataset with unique case IDs")
    results = []
    for index, case in enumerate(cases):
        # Alternate order to reduce systematic first-call effects.
        order = list(PROMPTS) if index % 2 == 0 else list(reversed(PROMPTS))
        variants = {}
        for name in order:
            try:
                variants[name] = generate(endpoint, model, PROMPTS[name], case)
            except HTTPError as error:
                raise ValueError(f"{case['id']} / {name}: Ollama returned HTTP {error.code}. "
                                 f"Check the server and run 'ollama pull {model}'.") from error
            except (OSError, ValueError) as error:
                raise ValueError(f"{case['id']} / {name}: {error}") from error
        results.append({**case, "execution_order": order, "variants": variants})
    return {
        "dataset": dataset.name,
        "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "case_count": len(results),
        "model": model,
        "thinking": False,
        "options": OPTIONS,
        "prompts": PROMPTS,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, default=Path("runs/uv_prompt_comparison.json"))
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")
        report = compare(args.dataset, args.endpoint, args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    except (OSError, URLError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
    print(f"Saved {report['case_count']} paired cases to {args.output}")


if __name__ == "__main__":
    main()
