from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
import respx

from evallab.providers import (
    FixtureProvider,
    Message,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
)
from evallab.schema import (
    Dataset,
    FixtureProviderConfig,
    GenerationOptions,
    OllamaProviderConfig,
    OpenAIProviderConfig,
)
from tests.conftest import ROOT, write_jsonl

MESSAGES: list[Message] = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Question: Hi?"},
]
OPTIONS = GenerationOptions(temperature=0, seed=42, max_tokens=64, num_ctx=2048)


def test_repository_datasets_validate() -> None:
    for path in [
        ROOT / "data/smoke.jsonl",
        ROOT / "data/uv_dev.jsonl",
        ROOT / "data/support/dev.jsonl",
    ]:
        assert Dataset.load(path).cases


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "empty"),
        (
            ['{"id":"a","question":"q","expected_behavior":"answer","reference_answer":"x"}'] * 2,
            "unique",
        ),
        (
            ['{"id":"a","question":"q","expected_behavior":"guess","reference_answer":"x"}'],
            "expected_behavior",
        ),
        (
            [
                '{"id":"a","question":"q","expected_behavior":"abstain","reference_answer":"x",'
                '"reference_evidence":"y"}'
            ],
            "abstention",
        ),
    ],
)
def test_dataset_validation_errors(tmp_path: Path, rows: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Dataset.load(write_jsonl(tmp_path / "d.jsonl", rows))


@respx.mock
async def test_ollama_provider_payload_and_parsing() -> None:
    route = respx.post("http://ollama:11434/api/chat").respond(
        json={
            "done": True,
            "done_reason": "stop",
            "message": {"content": "Hello"},
            "prompt_eval_count": 12,
            "eval_count": 3,
            "load_duration": 6_850_000_000,
        }
    )
    provider = OllamaProvider(
        OllamaProviderConfig(model="qwen3:1.7b", base_url="http://ollama:11434/")
    )
    generation = await provider.generate(MESSAGES, OPTIONS)
    await provider.aclose()
    sent = json.loads(route.calls.last.request.content)
    assert sent["think"] is False
    assert sent["stream"] is False
    assert sent["options"] == {"temperature": 0, "num_predict": 64, "seed": 42, "num_ctx": 2048}
    assert generation.answer == "Hello"
    assert (generation.input_tokens, generation.output_tokens) == (12, 3)
    assert generation.model_load_ms == 6850.0


@respx.mock
async def test_ollama_retries_transient_errors_then_succeeds() -> None:
    route = respx.post("http://o/api/chat").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, json={"done": True, "message": {"content": "ok"}}),
        ]
    )
    provider = OllamaProvider(OllamaProviderConfig(model="m", base_url="http://o"))
    assert (await provider.generate(MESSAGES, OPTIONS)).answer == "ok"
    assert route.call_count == 2


@respx.mock
async def test_ollama_missing_model_has_helpful_error() -> None:
    respx.post("http://o/api/chat").respond(404)
    provider = OllamaProvider(OllamaProviderConfig(model="qwen3:1.7b", base_url="http://o"))
    with pytest.raises(ProviderError, match=re.escape("ollama pull qwen3:1.7b")):
        await provider.generate(MESSAGES, OPTIONS)


@respx.mock
async def test_ollama_rejects_empty_response() -> None:
    respx.post("http://o/api/chat").respond(json={"done": True, "message": {"content": " "}})
    provider = OllamaProvider(OllamaProviderConfig(model="m", base_url="http://o"))
    with pytest.raises(ProviderError, match="empty"):
        await provider.generate(MESSAGES, OPTIONS)


@respx.mock
async def test_openai_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")
    route = respx.post("http://api/v1/chat/completions").respond(
        json={
            "choices": [{"message": {"content": "Hi"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 64},
        }
    )
    provider = OpenAICompatibleProvider(
        OpenAIProviderConfig(model="gpt", base_url="http://api/v1", api_key_env="TEST_KEY")
    )
    generation = await provider.generate(MESSAGES, OPTIONS)
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer secret"
    assert json.loads(request.content)["max_tokens"] == 64
    assert generation.done_reason == "length"
    assert generation.output_tokens == 64


def test_openai_provider_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(ProviderError, match="MISSING_KEY"):
        OpenAICompatibleProvider(OpenAIProviderConfig(model="m", api_key_env="MISSING_KEY"))


async def test_fixture_provider_matches_question() -> None:
    provider = FixtureProvider(FixtureProviderConfig(responses={"Hi?": "Hello"}, default="?"))
    assert (await provider.generate(MESSAGES, OPTIONS)).answer == "Hello"
