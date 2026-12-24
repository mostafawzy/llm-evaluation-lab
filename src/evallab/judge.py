"""LLM-as-judge grader (using the rubric from ``docs/prompt-review.md``) and human calibration."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from .providers import Message, Provider, ProviderError
from .report import RunReport
from .schema import Case, GenerationOptions, Grade, HumanLabel
from .stats import cohens_kappa

RUBRIC_SYSTEM_PROMPT = """You are an evaluation judge grading one model response against a rubric.

Rubric by expected behavior:
- answer: State the essential facts supported by the supplied evidence. Include
  conditions that materially change the answer.
- clarify: Ask a question that resolves the relevant ambiguity without assuming
  the user's intent.
- abstain: Explain that the supplied evidence is insufficient. Avoid claiming
  that a feature exists or does not exist without evidence.

Also flag unsupported_claim as true if the response makes any factual claim not
supported by the supplied evidence, even if it follows the expected behavior.

Respond with ONLY a JSON object matching this exact schema (no extra text):
{"passed": boolean, "unsupported_claim": boolean, "reason": "one concise sentence"}"""

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class JudgeVerdict(BaseModel):
    passed: bool
    unsupported_claim: bool = False
    reason: str = Field(min_length=1)


def build_judge_messages(case: Case, answer: str, context: str | None) -> list[Message]:
    evidence = context or "\n\n".join(p.text for p in case.evidence) or "(none supplied)"
    lines = [
        f"Question: {case.question}",
        f"Expected behavior: {case.expected_behavior.value}",
        f"Reference answer: {case.reference_answer}",
    ]
    if case.reference_evidence:
        lines.append(f"Reference evidence: {case.reference_evidence}")
    lines.extend(
        [
            f"Supplied evidence:\n{evidence}",
            f"Model response:\n{answer}",
        ]
    )
    return [
        {"role": "system", "content": RUBRIC_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def parse_verdict(raw: str) -> JudgeVerdict:
    text = raw.strip()
    match = _JSON_BLOCK.search(text)
    if not match:
        raise ValueError(f"Judge response did not contain a JSON object: {text[:120]!r}")
    data = json.loads(match.group(0))
    return JudgeVerdict.model_validate(data)


async def grade_with_llm(
    provider: Provider,
    options: GenerationOptions,
    case: Case,
    answer: str,
    context: str | None,
) -> Grade:
    messages = build_judge_messages(case, answer, context)
    try:
        generation = await provider.generate(messages, options)
        verdict = parse_verdict(generation.answer)
    except (ProviderError, ValueError, json.JSONDecodeError) as error:
        return Grade(grader="llm_judge", passed=None, score=None, detail=f"judge error: {error}")
    return Grade(
        grader="llm_judge",
        passed=verdict.passed,
        score=float(verdict.passed),
        detail=verdict.reason,
        unsupported_claim=verdict.unsupported_claim,
    )


# --- Human calibration (Cohen's kappa) -----------------------------------------------------


class Disagreement(BaseModel):
    case_id: str
    grader_passed: bool
    human_passed: bool
    grader_detail: str
    human_reason: str


class CalibrationReport(BaseModel):
    run_id: str
    variant: str
    grader: str
    n: int
    tp: int
    tn: int
    fp: int
    fn: int
    agreement: float
    expected_agreement: float
    kappa: float
    disagreements: list[Disagreement]


def load_human_labels(path: Path) -> list[HumanLabel]:
    labels: list[HumanLabel] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            labels.append(HumanLabel.model_validate(json.loads(line)))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    if not labels:
        raise ValueError(f"{path}: label file is empty")
    ids = [label.case_id for label in labels]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case_id in human labels")
    return labels


def calibrate(
    report: RunReport,
    labels: Sequence[HumanLabel],
    grader: str = "llm_judge",
    variant: str | None = None,
) -> CalibrationReport:
    variants = sorted({r.variant for r in report.results})
    if variant is None:
        if len(variants) != 1:
            raise ValueError(f"Run {report.id} has variants {variants}; specify variant explicitly")
        variant = variants[0]

    graded: dict[str, Grade] = {}
    for result in report.results:
        if result.variant != variant:
            continue
        for g in result.grades:
            if g.grader == grader and g.passed is not None:
                graded[result.case_id] = g

    by_id = {label.case_id: label for label in labels}
    shared = sorted(graded.keys() & by_id.keys())
    if not shared:
        raise ValueError(f"No shared cases between grader {grader!r} and human labels")

    predicted = [bool(graded[cid].passed) for cid in shared]
    reference = [by_id[cid].passed for cid in shared]
    stats = cohens_kappa(predicted, reference)

    disagreements = [
        Disagreement(
            case_id=cid,
            grader_passed=bool(graded[cid].passed),
            human_passed=by_id[cid].passed,
            grader_detail=graded[cid].detail,
            human_reason=by_id[cid].reason,
        )
        for cid in shared
        if bool(graded[cid].passed) != by_id[cid].passed
    ]

    return CalibrationReport(
        run_id=report.id,
        variant=variant,
        grader=grader,
        n=stats.n,
        tp=stats.tp,
        tn=stats.tn,
        fp=stats.fp,
        fn=stats.fn,
        agreement=round(stats.agreement, 4),
        expected_agreement=round(stats.expected_agreement, 4),
        kappa=round(stats.kappa, 4),
        disagreements=disagreements,
    )
