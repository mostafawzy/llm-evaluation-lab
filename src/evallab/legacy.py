"""Import JSON reports written by the original ``prompt_benchmark`` and ``prompt_baseline``
scripts so earlier runs appear alongside new ones."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .graders import grade
from .report import RunReport, summarize
from .schema import Case, CaseResult, Generation, GraderName

_LEGACY_GRADERS: list[GraderName] = ["behavior", "reference_overlap"]
_CASE_FIELDS = set(Case.model_fields)


def _generation(data: dict[str, Any]) -> Generation:
    load_ns = data.get("model_load_ns")
    return Generation(
        answer=data["answer"],
        latency_ms=data["latency_ms"],
        input_tokens=data.get("input_tokens"),
        output_tokens=data.get("output_tokens"),
        model_load_ms=round(load_ns / 1e6, 2) if isinstance(load_ns, int | float) else None,
        done_reason=data.get("done_reason"),
    )


def _case(data: dict[str, Any]) -> Case:
    return Case.model_validate({k: v for k, v in data.items() if k in _CASE_FIELDS})


def import_legacy(path: Path) -> RunReport:
    data = json.loads(path.read_text(encoding="utf-8"))
    created = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    cases: list[Case] = []
    results: list[CaseResult] = []

    if data.get("method") == "full_context_prompt":
        name, prompts = "support-baseline", {"structured": data["prompt"]}
        for raw in data["cases"]:
            case = _case(raw)
            cases.append(case)
            generation = _generation(raw)
            results.append(
                CaseResult(
                    case_id=case.id,
                    variant="structured",
                    position=0,
                    generation=generation,
                    grades=grade(case, generation.answer, _LEGACY_GRADERS),
                )
            )
    elif "prompts" in data and all("variants" in raw for raw in data.get("cases", [])):
        name, prompts = "uv-prompt-comparison", data["prompts"]
        for raw in data["cases"]:
            case = _case(raw)
            cases.append(case)
            order = raw.get("execution_order") or list(raw["variants"])
            for variant, output in raw["variants"].items():
                generation = _generation(output)
                results.append(
                    CaseResult(
                        case_id=case.id,
                        variant=variant,
                        position=order.index(variant),
                        generation=generation,
                        grades=grade(case, generation.answer, _LEGACY_GRADERS),
                    )
                )
    else:
        raise ValueError(f"{path}: not a recognised legacy report")

    report = RunReport(
        name=name,
        description=f"Imported from {path.name}",
        created_at=created,
        status="completed",
        source="legacy",
        model=data["model"],
        provider="ollama",
        dataset=data["dataset"],
        dataset_sha256=data["dataset_sha256"],
        corpus=data.get("corpus"),
        corpus_sha256=data.get("corpus_sha256"),
        config={"prompts": prompts, "options": data.get("options"), "legacy_file": path.name},
        cases=cases,
        results=results,
    )
    report.summary = summarize(report)
    return report
