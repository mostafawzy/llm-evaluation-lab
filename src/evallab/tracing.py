"""Optional OpenTelemetry tracing following GenAI semantic conventions.

Enable by installing ``uv sync --extra tracing`` and setting either:
- ``EVALLAB_OTEL_EXPORTER=console`` (prints spans to stdout), or
- ``EVALLAB_OTEL_EXPORTER=otlp`` with ``OTEL_EXPORTER_OTLP_ENDPOINT`` (compatible with
  Langfuse, Arize Phoenix, Jaeger, or Grafana Tempo).

When unconfigured or when ``opentelemetry`` is not installed, tracing is a zero-cost no-op.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .schema import Generation

_TRACER: Any | None = None
_INITIALIZED = False


class _NoOpSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        return None


def _get_tracer() -> Any | None:
    global _TRACER, _INITIALIZED
    if _INITIALIZED:
        return _TRACER
    _INITIALIZED = True
    mode = os.environ.get("EVALLAB_OTEL_EXPORTER", "").strip().lower()
    if mode not in ("console", "otlp"):
        return None
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
            SimpleSpanProcessor,
        )
    except ImportError:
        return None

    provider = TracerProvider(resource=Resource.create({"service.name": "llm-evaluation-lab"}))
    if mode == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _TRACER = trace.get_tracer("evallab")
    return _TRACER


@contextmanager
def generation_span(
    *,
    experiment: str,
    provider: str,
    model: str,
    case_id: str,
    variant: str,
    temperature: float,
) -> Iterator[Any]:
    """Emit one OpenTelemetry GenAI span per model generation call."""
    tracer = _get_tracer()
    if tracer is None:
        yield _NoOpSpan()
        return
    with tracer.start_as_current_span("gen_ai.chat") as span:
        span.set_attribute("evallab.experiment", experiment)
        span.set_attribute("evallab.case_id", case_id)
        span.set_attribute("evallab.variant", variant)
        span.set_attribute("gen_ai.system", provider)
        span.set_attribute("gen_ai.request.model", model)
        span.set_attribute("gen_ai.request.temperature", temperature)
        yield span


def record_generation(span: Any, generation: Generation) -> None:
    span.set_attribute("evallab.cached", generation.cached)
    span.set_attribute("evallab.latency_ms", generation.latency_ms)
    if generation.input_tokens is not None:
        span.set_attribute("gen_ai.usage.input_tokens", generation.input_tokens)
    if generation.output_tokens is not None:
        span.set_attribute("gen_ai.usage.output_tokens", generation.output_tokens)
    if generation.done_reason is not None:
        span.set_attribute("gen_ai.response.finish_reasons", [generation.done_reason])
