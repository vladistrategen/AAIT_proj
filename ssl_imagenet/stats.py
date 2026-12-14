"""Confidence intervals, with no dependency outside the standard library.

* :func:`wilson_interval`: interval of one accuracy measured on ``n`` images.
* :func:`mean_ci`: Student-t interval of a mean over a few seeds.
* :func:`paired_diff_ci`: the same for the difference of two methods that were
  run on the same seeds.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

_TINY = 1e-300


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """``I_x(a, b)``, the regularised incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Cumulative distribution function of Student's t with ``df`` degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_critical(df: float, confidence: float = 0.95) -> float:
    """Two-sided critical value: ``P(|T| <= t) = confidence``."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    target = 0.5 + confidence / 2.0
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < target:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of a proportion, e.g. top-1 accuracy on ``n`` images."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # The bounds are exactly 0 and 1 at the edges; avoid rounding residue there.
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == n else min(1.0, centre + half)
    return (lo, hi)


def mean_ci(values: Sequence[float], confidence: float = 0.95) -> dict:
    """Mean of a few runs with its Student-t confidence interval.

    With one value the interval is undefined and the bounds are NaN.
    """
    values = [float(v) for v in values]
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    mean = sum(values) / n
    if n == 1:
        nan = float("nan")
        return {"n": 1, "mean": mean, "std": nan, "half_width": nan, "lo": nan, "hi": nan, "confidence": confidence}
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = t_critical(n - 1, confidence) * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "half_width": half,
        "lo": mean - half,
        "hi": mean + half,
        "confidence": confidence,
    }


def paired_diff_ci(a: Sequence[float], b: Sequence[float], confidence: float = 0.95) -> dict:
    """Interval of ``mean(a - b)`` for two methods run on the same seeds.

    ``significant`` is true when the interval does not contain zero.
    """
    if len(a) != len(b):
        raise ValueError("the two methods need the same seeds")
    result = mean_ci([x - y for x, y in zip(a, b)], confidence)
    result["significant"] = bool(result["n"] > 1 and (result["lo"] > 0 or result["hi"] < 0))
    return result
