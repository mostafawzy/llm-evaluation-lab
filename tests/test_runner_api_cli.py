from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from evallab.api import create_app
from evallab.cli import app as cli_app
from evallab.legacy import import_legacy
from evallab.providers import Message, ProviderError
from evallab.runner import Runner, build_messages, load_config
from evallab.schema import ExperimentConfig, Generation, GenerationOptions
from evallab.storage import Store
from tests.conftest import ROOT, write_jsonl

SMOKE = ROOT / "experiments/smoke.yaml"
UV_CASES = (ROOT / "data/uv_dev.jsonl").read_text().splitlines()


class RecordingProvider:
    """Answers by prompt variant and records call order."""

    model = "recording"

    def __init__(self, fail_on: str | None = None):
        self.calls: list[tuple[str, str]] = []
        self.fail_on = fail_on

    async def generate(self, messages: Sequence[Message], options: GenerationOptions) -> Generation:
        system, user = messages[0]["content"], messages[-1]["content"]
        question = user.rsplit("Question: ", 1)[-1]
        self.calls.append((system, question))
        if self.fail_on and self.fail_on in question:
            raise ProviderError("boom")
        answer = "The documentation does not say." if system == "B" else "Yes, it does."
        return Generation(answer=answer, latency_ms=1.0, output_tokens=4, done_reason="stop")

    async def aclose(self) -> None:
        return None


def uv_config(tmp_path: Path, **overrides: object) -> ExperimentConfig:
    data = {
        "name": "uv-test",
        "dataset": str(write_jsonl(tmp_path / "uv.jsonl", UV_CASES)),
        "context": {"strategy": "case_evidence"},
        "provider": {"kind": "fixture"},
        "prompts": {"A": "A", "B": "B"},
        "graders": ["behavior"],
        **overrides,
    }
    return ExperimentConfig.model_validate(data)


def test_build_messages_matches_original_prompt_format() -> None:
    config = load_config(ROOT / "experiments/uv_prompt_comparison.yaml")
    runner = Runner(config)
    report, _ = runner.prepare()
    case = report.cases[0]
    messages = build_messages("I", case, "E1\n\nE2")
    assert messages[1]["content"] == f"Documentation:\nE1\n\nE2\n\nQuestion: {case.question}"


async def test_runner_alternates_order_grades_and_compares(tmp_path: Path) -> None:
    provider = RecordingProvider()
    report = await Runner(uv_config(tmp_path), provider).run()
    assert [system for system, _ in provider.calls] == ["A", "B", "B", "A", "A", "B"]
    assert report.status == "completed"
    assert report.summary is not None
    a, b = report.summary.variants["A"], report.summary.variants["B"]
    # A always answers (passes only the answer case); B always abstains.
    assert (a.graders["behavior"].passed, b.graders["behavior"].passed) == (1, 1)
    (comparison,) = report.summary.comparisons
    assert (comparison.a_only, comparison.b_only, comparison.p_value) == (1, 1, 1.0)


async def test_runner_records_provider_errors(tmp_path: Path) -> None:
    provider = RecordingProvider(fail_on="refresh-on-friday")
    report = await Runner(uv_config(tmp_path, concurrency=3), provider).run()
    errors = [r for r in report.results if r.error]
    assert len(errors) == 2
    assert all(r.case_id == "uv-run-unsupported" for r in errors)
    assert report.summary is not None
    assert report.summary.variants["A"].errors == 1


async def test_runner_cache_reuses_generations(tmp_path: Path) -> None:
    config = uv_config(tmp_path, cache=True)
    first = RecordingProvider()
    await Runner(config, first, cache_dir=tmp_path / "cache").run()
    second = RecordingProvider()
    report = await Runner(config, second, cache_dir=tmp_path / "cache").run()
    assert second.calls == []
    assert all(r.generation and r.generation.cached for r in report.results)


def test_corpus_context_validates_reference_evidence(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Unrelated text.")
    config = ExperimentConfig.model_validate(
        {
            "name": "bad",
            "dataset": str(ROOT / "data/support/dev.jsonl"),
            "context": {"strategy": "corpus", "path": str(corpus)},
            "provider": {"kind": "fixture"},
            "prompts": {"p": "p"},
        }
    )
    with pytest.raises(ValueError, match="reference_evidence not found"):
        Runner(config).prepare()


def test_case_evidence_context_requires_evidence() -> None:
    config = ExperimentConfig.model_validate(
        {**load_config(SMOKE).model_dump(), "context": {"strategy": "case_evidence"}}
    )
    with pytest.raises(ValueError, match="without evidence"):
        Runner(config).prepare()


def test_legacy_import(tmp_path: Path) -> None:
    case = json.loads(UV_CASES[2])
    output = {
        "answer": "The documentation does not mention it.",
        "latency_ms": 10.0,
        "input_tokens": 50,
        "output_tokens": 8,
        "model_load_ns": 1_000_000,
        "done_reason": "stop",
    }
    legacy = {
        "dataset": "uv_dev.jsonl",
        "dataset_sha256": "abc",
        "case_count": 1,
        "model": "qwen3:1.7b",
        "options": {},
        "prompts": {"basic": "x", "structured": "y"},
        "cases": [
            {
                **case,
                "execution_order": ["structured", "basic"],
                "variants": {"basic": {**output, "answer": "No."}, "structured": output},
            }
        ],
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy))
    report = import_legacy(path)
    assert report.source == "legacy"
    assert report.name == "uv-prompt-comparison"
    assert report.summary is not None
    assert report.summary.variants["structured"].graders["behavior"].passed == 1
    assert report.summary.variants["basic"].graders["behavior"].passed == 0
    assert {r.variant: r.position for r in report.results} == {"basic": 1, "structured": 0}

    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(ValueError, match="not a recognised"):
        import_legacy(tmp_path / "bad.json")


def test_api_end_to_end(store: Store) -> None:
    with TestClient(create_app(store, ROOT / "experiments")) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        names = {e["name"] for e in client.get("/api/experiments").json()}
        assert {"smoke", "support-baseline", "uv-prompt-comparison"} <= names

        smoke = client.post("/api/experiments/smoke").json()
        assert smoke["mode"] == "fixture"
        assert smoke["exact_match"] == 1.0
        assert [c["id"] for c in smoke["cases"]] == ["config", "timeout", "missing"]

        started = client.post("/api/runs", json={"experiment": "smoke"})
        assert started.status_code == 202
        run_id = started.json()["id"]
        for _ in range(50):
            run = client.get(f"/api/runs/{run_id}").json()
            if run["status"] != "running":
                break
            time.sleep(0.05)
        assert run["status"] == "completed"
        assert run["summary"]["variants"]["fixture"]["graders"]["exact_match"]["passed"] == 3

        listed = client.get("/api/runs").json()
        assert {r["id"] for r in listed} == {run_id, smoke["run_id"]}
        assert client.post("/api/runs", json={"experiment": "nope"}).status_code == 404
        assert client.delete(f"/api/runs/{run_id}").status_code == 204
        assert client.get(f"/api/runs/{run_id}").status_code == 404
        assert client.delete(f"/api/runs/{run_id}").status_code == 404


def test_cli_run_list_show_export_compare(tmp_path: Path) -> None:
    runner = CliRunner()
    output = tmp_path / "report.json"
    result = runner.invoke(cli_app, ["run", str(SMOKE), "--output", str(output)])
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text())
    assert report["status"] == "completed"

    again = runner.invoke(cli_app, ["run", str(SMOKE), "--output", str(output)])
    assert again.exit_code != 0
    assert "already exists" in again.output

    second = runner.invoke(cli_app, ["run", str(SMOKE), "--no-save"])
    assert second.exit_code == 0
    assert report["id"] in runner.invoke(cli_app, ["list"]).output
    assert "smoke" in runner.invoke(cli_app, ["show", report["id"]]).output
    exported = json.loads(runner.invoke(cli_app, ["export", report["id"]]).output)
    assert exported["id"] == report["id"]

    compared = runner.invoke(
        cli_app, ["compare", report["id"], report["id"], "--grader", "exact_match"]
    )
    assert compared.exit_code == 0, compared.output
    assert json.loads(compared.output)["p_value"] == 1.0


def test_api_labels_calibration_compare_and_sse(store: Store) -> None:
    with TestClient(create_app(store, ROOT / "experiments")) as client:
        run_a = client.post("/api/experiments/smoke").json()["run_id"]
        run_b = client.post("/api/experiments/smoke").json()["run_id"]

        # Save human labels and verify live calibration
        for cid, passed in [("config", True), ("timeout", True), ("missing", False)]:
            resp = client.put(
                f"/api/runs/{run_a}/labels",
                json={"variant": "fixture", "case_id": cid, "passed": passed, "reason": "checked"},
            )
            assert resp.status_code == 200
        labels = client.get(f"/api/runs/{run_a}/labels").json()
        assert len(labels) == 3

        cal = client.get(f"/api/runs/{run_a}/calibration?grader=exact_match").json()
        assert cal["n"] == 3
        assert len(cal["disagreements"]) == 1
        assert cal["disagreements"][0]["case_id"] == "missing"

        # Compare two runs side by side
        cmp = client.get(f"/api/compare?run_a={run_a}&run_b={run_b}&grader=exact_match").json()
        assert cmp["shared_cases"] == 3
        assert cmp["p_value"] == 1.0
        assert len(cmp["cases"]) == 3

        # SSE stream on a completed run returns a done event immediately
        sse = client.get(f"/api/runs/{run_a}/events")
        assert sse.status_code == 200
        assert '"type": "done"' in sse.text
