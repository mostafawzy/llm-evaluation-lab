"""Small-sample statistics for evaluation runs, with no third-party dependencies."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Proportion:
    passed: int
    total: int
    rate: float
    ci_low: float
    ci_high: float


def wilson_interval(passed: int, total: int, z: float = 1.959964) -> Proportion:
    """Wilson score interval; well behaved for small n and rates near 0 or 1."""
    if total == 0:
        return Proportion(0, 0, math.nan, math.nan, math.nan)
    p = passed / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return Proportion(passed, total, p, max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_ci(
    values: Sequence[float], resamples: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    if not values:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    return means[int(tail * resamples)], means[min(resamples - 1, int((1 - tail) * resamples))]


@dataclass(frozen=True)
class McNemar:
    """Exact McNemar test on paired pass/fail outcomes."""

    a_only: int  # cases A passed and B failed
    b_only: int
    both: int
    neither: int
    p_value: float


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> McNemar:
    if len(a) != len(b):
        raise ValueError("Paired outcomes must have equal length")
    a_only = sum(x and not y for x, y in zip(a, b, strict=True))
    b_only = sum(y and not x for x, y in zip(a, b, strict=True))
    both = sum(x and y for x, y in zip(a, b, strict=True))
    neither = len(a) - a_only - b_only - both
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return McNemar(a_only, b_only, both, neither, p)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class Kappa:
    """Inter-rater agreement (Cohen's kappa) between two binary raters (e.g. judge vs human)."""

    n: int
    tp: int  # both True
    tn: int  # both False
    fp: int  # judge True, human False
    fn: int  # judge False, human True
    agreement: float
    expected_agreement: float
    kappa: float


def cohens_kappa(predicted: Sequence[bool], reference: Sequence[bool]) -> Kappa:
    """Compute Cohen's kappa for paired binary labels."""
    if len(predicted) != len(reference):
        raise ValueError("Paired labels must have equal length")
    n = len(predicted)
    if n == 0:
        return Kappa(0, 0, 0, 0, 0, math.nan, math.nan, math.nan)
    tp = sum(p and r for p, r in zip(predicted, reference, strict=True))
    tn = sum((not p) and (not r) for p, r in zip(predicted, reference, strict=True))
    fp = sum(p and (not r) for p, r in zip(predicted, reference, strict=True))
    fn = sum((not p) and r for p, r in zip(predicted, reference, strict=True))
    p_o = (tp + tn) / n
    p_yes = ((tp + fp) / n) * ((tp + fn) / n)
    p_no = ((tn + fn) / n) * ((tn + fp) / n)
    p_e = p_yes + p_no
    if math.isclose(1.0 - p_e, 0.0):
        kappa = 1.0 if math.isclose(p_o, 1.0) else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return Kappa(n, tp, tn, fp, fn, p_o, p_e, kappa)


def recall_at_k(retrieved: Sequence[str], target: str, k: int | None = None) -> bool:
    """Whether ``target`` appears in any of the top ``k`` retrieved passages."""
    if not target:
        return False
    needle = target.strip().casefold()
    pool = retrieved if k is None else retrieved[:k]
    return any(needle in passage.casefold() for passage in pool)


def reciprocal_rank(retrieved: Sequence[str], target: str) -> float:
    """Reciprocal rank (1/rank) of the first retrieved passage containing ``target``, else 0."""
    if not target:
        return 0.0
    needle = target.strip().casefold()
    for rank, passage in enumerate(retrieved, start=1):
        if needle in passage.casefold():
            return 1.0 / rank
    return 0.0
