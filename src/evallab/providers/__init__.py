"""Model providers behind one async interface."""

from __future__ import annotations

import os
from collections.abc import Sequence
from time import perf_counter
from typing import Any, Protocol, TypedDict

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ..schema import (
    FixtureProviderConfig,
    Generation,
    GenerationOptions,
    OllamaProviderConfig,
    OpenAIProviderConfig,
    ProviderConfig,
)


class Message(TypedDict):
    role: str
    content: str


class ProviderError(RuntimeError):
    pass


class Provider(Protocol):
    model: str

    async def generate(
        self, messages: Sequence[Message], options: GenerationOptions
    ) -> Generation: ...

    async def aclose(self) -> None: ...


def _retryable(error: BaseException) -> bool:
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, httpx.HTTPStatusError) and (
        error.response.status_code == 429 or error.response.status_code >= 500
    )


async def _post_json(
    client: httpx.AsyncClient, url: str, payload: dict[str, Any], attempts: int = 3
) -> tuple[dict[str, Any], float]:
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=0.5, max=8),
        retry=retry_if_exception(_retryable),
        reraise=True,
    ):
        with attempt:
            started = perf_counter()
            response = await client.post(url, json=payload)
            response.raise_for_status()
            latency_ms = round((perf_counter() - started) * 1000, 2)
            body: dict[str, Any] = response.json()
            return body, latency_ms
    raise AssertionError("unreachable")  # pragma: no cover


class OllamaProvider:
    def __init__(self, config: OllamaProviderConfig, client: httpx.AsyncClient | None = None):
        self.config = config
        self.model = config.model
        self._client = client or httpx.AsyncClient(timeout=config.timeout_s)

    async def generate(self, messages: Sequence[Message], options: GenerationOptions) -> Generation:
        ollama_options: dict[str, Any] = {
            "temperature": options.temperature,
            "num_predict": options.max_tokens,
        }
        if options.seed is not None:
            ollama_options["seed"] = options.seed
        if options.num_ctx is not None:
            ollama_options["num_ctx"] = options.num_ctx
        url = f"{self.config.base_url.rstrip('/')}/api/chat"
        try:
            body, latency_ms = await _post_json(
                self._client,
                url,
                {
                    "model": self.model,
                    "stream": False,
                    "think": self.config.think,
                    "options": ollama_options,
                    "messages": list(messages),
                },
            )
        except httpx.HTTPStatusError as error:
            raise ProviderError(
                f"Ollama returned HTTP {error.response.status_code}. "
                f"Check the server and run 'ollama pull {self.model}'."
            ) from error
        except httpx.TransportError as error:
            raise ProviderError(
                f"Could not reach Ollama at {self.config.base_url}: {error}"
            ) from error
        answer = (body.get("message") or {}).get("content")
        if not body.get("done") or not isinstance(answer, str) or not answer.strip():
            raise ProviderError("Ollama returned an incomplete or empty response")
        load_ns = body.get("load_duration")
        return Generation(
            answer=answer,
            latency_ms=latency_ms,
            input_tokens=body.get("prompt_eval_count"),
            output_tokens=body.get("eval_count"),
            model_load_ms=round(load_ns / 1e6, 2) if isinstance(load_ns, int | float) else None,
            done_reason=body.get("done_reason"),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class OpenAICompatibleProvider:
    def __init__(self, config: OpenAIProviderConfig, client: httpx.AsyncClient | None = None):
        self.config = config
        self.model = config.model
        headers = {}
        if config.api_key_env:
            key = os.environ.get(config.api_key_env)
            if not key:
                raise ProviderError(f"Set the {config.api_key_env} environment variable")
            headers["Authorization"] = f"Bearer {key}"
        self._client = client or httpx.AsyncClient(timeout=config.timeout_s, headers=headers)
        if client is not None:
            self._client.headers.update(headers)

    async def generate(self, messages: Sequence[Message], options: GenerationOptions) -> Generation:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": options.temperature,
            "max_tokens": options.max_tokens,
        }
        if options.seed is not None:
            payload["seed"] = options.seed
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        try:
            body, latency_ms = await _post_json(self._client, url, payload)
        except httpx.HTTPStatusError as error:
            raise ProviderError(
                f"{self.config.base_url} returned HTTP {error.response.status_code}: "
                f"{error.response.text[:200]}"
            ) from error
        except httpx.TransportError as error:
            raise ProviderError(f"Could not reach {self.config.base_url}: {error}") from error
        try:
            choice = body["choices"][0]
            answer = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError("Unexpected chat completions response shape") from error
        if not isinstance(answer, str) or not answer.strip():
            raise ProviderError("The provider returned an empty response")
        usage = body.get("usage") or {}
        finish = choice.get("finish_reason")
        return Generation(
            answer=answer,
            latency_ms=latency_ms,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            # Normalise to Ollama's vocabulary so summaries are comparable.
            done_reason="length" if finish == "length" else finish,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class FixtureProvider:
    def __init__(self, config: FixtureProviderConfig):
        self.config = config
        self.model = config.model

    async def generate(self, messages: Sequence[Message], options: GenerationOptions) -> Generation:
        started = perf_counter()
        content = messages[-1]["content"]
        question = content.rsplit("Question:", 1)[-1].strip()
        answer = self.config.responses.get(question, self.config.default)
        return Generation(
            answer=answer,
            latency_ms=round((perf_counter() - started) * 1000, 3),
            done_reason="stop",
        )

    async def aclose(self) -> None:
        return None


def build_provider(config: ProviderConfig) -> Provider:
    if isinstance(config, OllamaProviderConfig):
        return OllamaProvider(config)
    if isinstance(config, OpenAIProviderConfig):
        return OpenAICompatibleProvider(config)
    return FixtureProvider(config)


__all__ = [
    "FixtureProvider",
    "Message",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "build_provider",
]
