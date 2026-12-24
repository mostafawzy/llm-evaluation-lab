"""Deterministic graders.

These are fast, free screening signals. They do not replace the manual rubric in
``docs/prompt-review.md``: ``behavior`` checks *which* behavior the model chose (answer,
clarify, abstain), not whether an answer is factually correct.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .schema import Case, ExpectedBehavior, Grade, GraderName

_ABSTAIN = re.compile(
    r"insufficient[_ ]evidence"
    r"|\b(?:does|do|did)(?:n['’]t| not) (?:specify|say|mention|establish|state|include|provide|"
    r"cover|contain|indicate|list)"
    r"|\bnot (?:specified|mentioned|stated|provided|covered|included|established|available|listed)"
    r"|\bno (?:information|details?|mention)\b"
    r"|\bnot enough information"
    r"|\b(?:cannot|can['’]t|unable to) (?:determine|find|answer|confirm|tell)"
    r"|\bI don['’]t know\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z0-9]+(?:[.:][0-9]+)?")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "be",
        "by",
        "with",
        "at",
        "from",
        "as",
        "it",
        "its",
        "this",
        "that",
        "your",
        "you",
        "can",
        "may",
        "after",
        "before",
        "within",
        "any",
    ]
)


def detect_behavior(answer: str) -> ExpectedBehavior:
    if _ABSTAIN.search(answer):
        return ExpectedBehavior.ABSTAIN
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    if sentences and sentences[-1].rstrip().endswith("?"):
        return ExpectedBehavior.CLARIFY
    return ExpectedBehavior.ANSWER


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .")


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.casefold().replace("–", "-")) if w not in _STOPWORDS}


def exact_match(case: Case, answer: str) -> Grade:
    passed = _normalise(answer) == _normalise(case.reference_answer)
    return Grade(grader="exact_match", passed=passed, score=float(passed))


def behavior(case: Case, answer: str) -> Grade:
    detected = detect_behavior(answer)
    return Grade(
        grader="behavior",
        passed=detected is case.expected_behavior,
        score=float(detected is case.expected_behavior),
        detail=f"expected {case.expected_behavior.value}, detected {detected.value}",
    )


def reference_overlap(case: Case, answer: str) -> Grade:
    """Recall of the reference answer's content words. Only scored for answer cases."""
    if case.expected_behavior is not ExpectedBehavior.ANSWER:
        return Grade(grader="reference_overlap", passed=None, detail="not an answer case")
    reference = _content_words(case.reference_answer)
    if not reference:
        return Grade(grader="reference_overlap", passed=None, detail="empty reference")
    found = reference & _content_words(answer)
    recall = len(found) / len(reference)
    missing = ", ".join(sorted(reference - found))
    return Grade(
        grader="reference_overlap",
        passed=recall >= 0.6,
        score=round(recall, 3),
        detail=f"missing: {missing}" if missing else "all reference terms present",
    )


GRADERS: dict[str, Callable[[Case, str], Grade]] = {
    "exact_match": exact_match,
    "behavior": behavior,
    "reference_overlap": reference_overlap,
}


def grade(case: Case, answer: str, names: list[GraderName]) -> list[Grade]:
    return [GRADERS[name](case, answer) for name in names if name in GRADERS]
