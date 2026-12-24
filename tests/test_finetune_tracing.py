from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evallab import tracing
from evallab.cli import app as cli_app
from evallab.finetune import (
    check_split_leakage,
    load_finetune_config,
    run_lora_training,
)
from evallab.schema import Dataset, Generation
from tests.conftest import ROOT


def test_support_splits_validate_and_have_zero_leakage() -> None:
    train = Dataset.load(ROOT / "data/support/train.jsonl")
    dev = Dataset.load(ROOT / "data/support/dev.jsonl")
    test = Dataset.load(ROOT / "data/support/test.jsonl")
    assert len(train.cases) == 24
    assert len(dev.cases) == 30
    assert len(test.cases) == 20

    # Ensure every answerable reference_evidence in train and test exists in policies.txt
    corpus = (ROOT / "data/support/policies.txt").read_text(encoding="utf-8")
    for split in (train, dev, test):
        for case in split.cases:
            if case.expected_behavior == "answer":
                assert case.reference_evidence
                assert case.reference_evidence in corpus

    # Zero verbatim question leakage across train, dev, and test
    check_split_leakage(train, [ROOT / "data/support/dev.jsonl", ROOT / "data/support/test.jsonl"])
    check_split_leakage(dev, [ROOT / "data/support/test.jsonl"])


def test_check_split_leakage_catches_duplicates(tmp_path: Path) -> None:
    dup = tmp_path / "dup.jsonl"
    first_line = (ROOT / "data/support/train.jsonl").read_text(encoding="utf-8").splitlines()[0]
    dup.write_text(first_line + "\n", encoding="utf-8")
    train = Dataset.load(ROOT / "data/support/train.jsonl")
    with pytest.raises(ValueError, match="Data leakage detected"):
        check_split_leakage(train, [dup])


def test_lora_training_dry_run_and_cli(tmp_path: Path) -> None:
    config = load_finetune_config(ROOT / "training/support_lora.yaml")
    config = config.model_copy(update={"output_dir": tmp_path / "peft-out"})
    manifest = run_lora_training(config, dry_run=True)

    assert manifest.dry_run is True
    assert manifest.record_count == 24
    sft_lines = Path(manifest.sft_file).read_text(encoding="utf-8").splitlines()
    assert len(sft_lines) == 24
    first = json.loads(sft_lines[0])
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]

    modelfile = Path(manifest.modelfile).read_text(encoding="utf-8")
    assert "FROM qwen3:1.7b" in modelfile
    assert "ADAPTER ./adapter" in modelfile

    # Verify CLI `evallab train --dry-run`
    runner = CliRunner()
    res = runner.invoke(cli_app, ["train", str(ROOT / "training/support_lora.yaml"), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["record_count"] == 24


def test_tracing_noop_and_custom_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default unconfigured mode is a clean no-op
    monkeypatch.delenv("EVALLAB_OTEL_EXPORTER", raising=False)
    monkeypatch.setattr(tracing, "_INITIALIZED", False)
    monkeypatch.setattr(tracing, "_TRACER", None)
    gen = Generation(
        answer="8080", latency_ms=12.5, input_tokens=20, output_tokens=2, done_reason="stop"
    )
    with tracing.generation_span(
        experiment="smoke",
        provider="fixture",
        model="fixture",
        case_id="c1",
        variant="v1",
        temperature=0.0,
    ) as span:
        tracing.record_generation(span, gen)

    # Custom tracer receives GenAI semantic convention attributes
    recorded: dict[str, object] = {}

    class FakeSpan:
        def __enter__(self) -> FakeSpan:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def set_attribute(self, key: str, value: object) -> None:
            recorded[key] = value

    class FakeTracer:
        def start_as_current_span(self, name: str) -> FakeSpan:
            recorded["span_name"] = name
            return FakeSpan()

    monkeypatch.setattr(tracing, "_INITIALIZED", True)
    monkeypatch.setattr(tracing, "_TRACER", FakeTracer())
    with tracing.generation_span(
        experiment="smoke",
        provider="ollama",
        model="qwen3:1.7b",
        case_id="c1",
        variant="structured",
        temperature=0.0,
    ) as span:
        tracing.record_generation(span, gen)

    assert recorded["span_name"] == "gen_ai.chat"
    assert recorded["gen_ai.system"] == "ollama"
    assert recorded["gen_ai.request.model"] == "qwen3:1.7b"
    assert recorded["gen_ai.usage.input_tokens"] == 20
    assert recorded["gen_ai.usage.output_tokens"] == 2
    assert recorded["gen_ai.response.finish_reasons"] == ["stop"]
