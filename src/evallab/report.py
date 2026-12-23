"""Run reports and their summaries."""

from __future__ import annotations

import itertools
import math
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .schema import Case, CaseResult
from .stats import mcnemar_exact, percentile, wilson_interval

RunStatus = Literal["running", "completed", "failed"]


class GraderSummary(BaseModel):
    passed: int
    total: int
    rate: float | None
    ci95: tuple[float, float] | None


class VariantSummary(BaseModel):
    cases: int
    errors: int
    graders: dict[str, GraderSummary]
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    input_tokens: int | None
    output_tokens: int | None
    generation_limit_cases: int


class PairedComparison(BaseModel):
    grader: str
    a: str
    b: str
    a_only: int
    b_only: int
    both: int
    neither: int
    p_value: float


class Summary(BaseModel):
    variants: dict[str, VariantSummary]
    comparisons: list[PairedComparison] = Field(default_factory=list)


class RunReport(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    name: str
    description: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: RunStatus = "running"
    source: Literal["evallab", "legacy"] = "evallab"
    model: str
    provider: str
    dataset: str
    dataset_sha256: str
    corpus: str | None = None
    corpus_sha256: str | None = None
    config: dict[str, Any]
    cases: list[Case]
    results: list[CaseResult] = Field(default_factory=list)
    summary: Summary | None = None
    error: str | None = None


def _clean(value: float) -> float | None:
    return None if math.isnan(value) else round(value, 4)


def summarize(report: RunReport) -> Summary:
    by_variant: dict[str, list[CaseResult]] = {}
    for result in report.results:
        by_variant.setdefault(result.variant, []).append(result)

    variants: dict[str, VariantSummary] = {}
    for name, results in by_variant.items():
        generations = [r.generation for r in results if r.generation is not None]
        graders: dict[str, GraderSummary] = {}
        for grader in sorted({g.grader for r in results for g in r.grades}):
            outcomes = [
                g.passed
                for r in results
                for g in r.grades
                if g.grader == grader and g.passed is not None
            ]
            prop = wilson_interval(sum(outcomes), len(outcomes))
            graders[grader] = GraderSummary(
                passed=prop.passed,
                total=prop.total,
                rate=_clean(prop.rate),
                ci95=(round(prop.ci_low, 4), round(prop.ci_high, 4)) if prop.total else None,
            )
        latencies = [g.latency_ms for g in generations if not g.cached]
        inputs = [g.input_tokens for g in generations if g.input_tokens is not None]
        outputs = [g.output_tokens for g in generations if g.output_tokens is not None]
        variants[name] = VariantSummary(
            cases=len(results),
            errors=sum(r.error is not None for r in results),
            graders=graders,
            latency_ms_p50=_clean(percentile(latencies, 50)),
            latency_ms_p95=_clean(percentile(latencies, 95)),
            input_tokens=sum(inputs) if inputs else None,
            output_tokens=sum(outputs) if outputs else None,
            generation_limit_cases=sum(g.done_reason == "length" for g in generations),
        )

    comparisons: list[PairedComparison] = []
    for a, b in itertools.combinations(by_variant, 2):
        grader_names = set(variants[a].graders) & set(variants[b].graders)
        for grader in sorted(grader_names):
            pa = _passes(by_variant[a], grader)
            pb = _passes(by_variant[b], grader)
            shared = sorted(pa.keys() & pb.keys())
            if not shared:
                continue
            test = mcnemar_exact([pa[c] for c in shared], [pb[c] for c in shared])
            comparisons.append(
                PairedComparison(
                    grader=grader,
                    a=a,
                    b=b,
                    a_only=test.a_only,
                    b_only=test.b_only,
                    both=test.both,
                    neither=test.neither,
                    p_value=round(test.p_value, 4),
                )
            )
    return Summary(variants=variants, comparisons=comparisons)


def _passes(results: list[CaseResult], grader: str) -> dict[str, bool]:
    return {
        r.case_id: bool(g.passed)
        for r in results
        for g in r.grades
        if g.grader == grader and g.passed is not None
    }
