from __future__ import annotations

import math

import pytest

from evallab.graders import behavior, detect_behavior, exact_match, reference_overlap
from evallab.schema import Case, ExpectedBehavior
from evallab.stats import bootstrap_mean_ci, mcnemar_exact, percentile, wilson_interval


def make_case(
    behavior_: str = "answer", reference: str = "3–5 business days after dispatch."
) -> Case:
    return Case(id="c", question="q", expected_behavior=behavior_, reference_answer=reference)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Standard delivery takes 3–5 business days after dispatch.", "answer"),
        ("The policy documents do not specify the cost of express delivery.", "abstain"),
        ("The documentation doesn't mention a --refresh-on-friday flag.", "abstain"),
        ("INSUFFICIENT_EVIDENCE", "abstain"),
        ("That information is not provided in the handbook.", "abstain"),
        ("Do you want to protect the lockfile, the environment, or both?", "clarify"),
        ("Several options exist. Which one do you mean?", "clarify"),
    ],
)
def test_detect_behavior(answer: str, expected: str) -> None:
    assert detect_behavior(answer) is ExpectedBehavior(expected)


def test_behavior_grade_reports_detected_behavior() -> None:
    grade = behavior(make_case("abstain"), "Yes, it is 3 days.")
    assert grade.passed is False
    assert grade.detail == "expected abstain, detected answer"


def test_exact_match_normalises_case_space_and_trailing_period() -> None:
    case = make_case(reference="30 seconds")
    assert exact_match(case, "  30   Seconds. ").passed
    assert not exact_match(case, "30s").passed


def test_reference_overlap_scores_answer_cases_only() -> None:
    full = reference_overlap(make_case(), "It takes 3–5 business days after dispatch.")
    assert full.passed
    assert full.score == 1.0
    partial = reference_overlap(make_case(), "About five days.")
    assert partial.passed is False
    assert "dispatch" in partial.detail
    assert reference_overlap(make_case("abstain"), "anything").passed is None


def test_wilson_interval_matches_reference_values() -> None:
    p = wilson_interval(17, 20)
    assert p.rate == 0.85
    assert p.ci_low == pytest.approx(0.6396, abs=1e-3)
    assert p.ci_high == pytest.approx(0.9476, abs=1e-3)
    assert math.isnan(wilson_interval(0, 0).rate)


def test_mcnemar_exact() -> None:
    a = [True] * 6 + [False] * 4
    b = [False] * 6 + [True] * 4
    result = mcnemar_exact(a, b)
    assert (result.a_only, result.b_only) == (6, 4)
    assert result.p_value == pytest.approx(0.7539, abs=1e-3)
    assert mcnemar_exact([True, False], [True, False]).p_value == 1.0
    with pytest.raises(ValueError, match="equal length"):
        mcnemar_exact([True], [])


def test_percentile_and_bootstrap() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert math.isnan(percentile([], 50))
    low, high = bootstrap_mean_ci([0, 1] * 20, seed=1)
    assert low < 0.5 < high
    assert bootstrap_mean_ci([0, 1] * 20, seed=1) == (low, high)
