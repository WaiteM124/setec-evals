"""Wilson intervals, exact McNemar tests, and sample-size planning for evals.

This module contains dependency-free statistical functions for evaluating
AI system quality. All functions use only the Python standard library.
"""

from __future__ import annotations

import math
from typing import Any

# Two-sided 95% normal quantile.
Z_95 = 1.959963984540054
DEFAULT_ALPHA = 0.05
VERDICT_BETTER = "better"
VERDICT_WORSE = "worse"
VERDICT_INDISTINGUISHABLE = "not distinguishable at this sample size"


def wilson_interval(successes: int, n: int, *, z: float = Z_95) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion.

    The Wilson interval is preferred over the simpler Wald interval because
    it behaves well near 0 and 1, and with small samples. The bounds are
    clipped to [0, 1].

    Args:
        successes: Number of successful outcomes (0 <= successes <= n).
        n: Total number of trials (must be positive).
        z: Normal quantile for confidence level (default 1.96 for 95%).

    Returns:
        Tuple of (lower_bound, upper_bound) for the confidence interval.

    Raises:
        ValueError: If n <= 0 or successes is outside [0, n].

    Example:
        >>> wilson_interval(81, 263)  # 81 correct out of 263
        (0.2553..., 0.3662...)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n")
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((phat * (1.0 - phat) / n) + z2 / (4.0 * n * n)) / denom
    low = max(0.0, centre - margin)
    high = min(1.0, centre + margin)
    # A perfect or zero count has a closed bound at 1 or 0. Floating-point
    # rounding can otherwise leave 0.999... and make a 1.0 threshold look missed.
    if successes == n:
        high = 1.0
    if successes == 0:
        low = 0.0
    return low, high


def proportion_summary(successes: int, n: int) -> dict[str, float | int]:
    """Point estimate, n, and 95% Wilson bounds for one proportion.

    Args:
        successes: Number of successful outcomes.
        n: Total number of trials.

    Returns:
        Dictionary with keys: successes, n, rate, ci_low, ci_high, level.
    """
    low, high = wilson_interval(successes, n)
    return {
        "successes": successes,
        "n": n,
        "rate": successes / n,
        "ci_low": low,
        "ci_high": high,
        "level": 0.95,
    }


def interval_spans_threshold(low: float, high: float, threshold: float) -> bool:
    """True when the closed interval contains the threshold.

    When an interval spans the threshold, the sample is too small to
    determine whether the true rate is above or below that threshold.
    """
    return low <= threshold <= high


def mcnemar_exact_p(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts.

    McNemar's test compares two related samples on a dichotomous trait.
    In eval comparisons, it tests whether one model version is better
    than another on the same cases.

    Args:
        fixed: Cases wrong in the first run and right in the second.
        broken: Cases right in the first run and wrong in the second.

    Returns:
        Two-sided exact p-value. Returns 1.0 if there are no discordant pairs.

    Raises:
        ValueError: If either count is negative.

    Example:
        >>> mcnemar_exact_p(5, 0)  # 5 cases fixed, 0 broken
        0.0625
    """
    if fixed < 0 or broken < 0:
        raise ValueError("discordant counts must be non-negative")
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = min(fixed, broken)
    probability = sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return float(min(1.0, 2.0 * probability))


def paired_verdict(fixed: int, broken: int, *, alpha: float = DEFAULT_ALPHA) -> str:
    """Verdict for the second run relative to the first.

    Args:
        fixed: Cases wrong in first run, right in second.
        broken: Cases right in first run, wrong in second.
        alpha: Significance level (default 0.05).

    Returns:
        One of: "better", "worse", or "not distinguishable at this sample size".
    """
    p_value = mcnemar_exact_p(fixed, broken)
    if p_value >= alpha or fixed == broken:
        return VERDICT_INDISTINGUISHABLE
    if fixed > broken:
        return VERDICT_BETTER
    return VERDICT_WORSE


def paired_counts(first: list[bool], second: list[bool]) -> dict[str, int]:
    """Count fixed, broken, both-right and both-wrong on aligned cases.

    Args:
        first: Boolean outcomes for each case in the first run.
        second: Boolean outcomes for each case in the second run.

    Returns:
        Dictionary with counts: fixed, broken, both_right, both_wrong.

    Raises:
        ValueError: If the lists have different lengths.
    """
    if len(first) != len(second):
        raise ValueError("paired runs must have the same number of cases")
    counts = {"fixed": 0, "broken": 0, "both_right": 0, "both_wrong": 0}
    for left, right in zip(first, second, strict=True):
        if left and right:
            counts["both_right"] += 1
        elif (not left) and (not right):
            counts["both_wrong"] += 1
        elif (not left) and right:
            counts["fixed"] += 1
        else:
            counts["broken"] += 1
    return counts


def compare_metric(
    first: list[bool], second: list[bool], *, alpha: float = DEFAULT_ALPHA
) -> dict[str, Any]:
    """Paired comparison of one boolean metric.

    Args:
        first: Boolean outcomes for each case in the first run.
        second: Boolean outcomes for each case in the second run.
        alpha: Significance level for the McNemar test.

    Returns:
        Dictionary with counts, p_value, alpha, and verdict.
    """
    counts = paired_counts(first, second)
    p_value = mcnemar_exact_p(counts["fixed"], counts["broken"])
    return {
        **counts,
        "n": len(first),
        "p_value": p_value,
        "alpha": alpha,
        "verdict": paired_verdict(counts["fixed"], counts["broken"], alpha=alpha),
    }


def minimum_sample_size(margin: float, *, p: float = 0.9, z: float = Z_95) -> int:
    """Smallest n whose Wald half-width is at most ``margin`` at proportion ``p``.

    This is a planning figure: given an expected accuracy (p) and desired
    precision (margin), how many cases do you need?

    Formula: n = ceil(z² × p × (1-p) / margin²)

    Args:
        margin: Maximum acceptable half-width (e.g., 0.05 for ±5 points).
        p: Expected proportion (default 0.9 for 90% accuracy).
        z: Normal quantile (default 1.96 for 95% confidence).

    Returns:
        Minimum sample size needed.

    Raises:
        ValueError: If margin or p is outside (0, 1).

    Example:
        >>> minimum_sample_size(0.05, p=0.9)  # ±5 points at 90% accuracy
        139
    """
    if margin <= 0 or margin >= 1:
        raise ValueError("margin must be between 0 and 1")
    if p <= 0 or p >= 1:
        raise ValueError("p must be between 0 and 1")
    return math.ceil((z * z) * p * (1.0 - p) / (margin * margin))


def minimum_sample_size_for_gate(
    threshold: float,
    expected_accuracy: float,
    *,
    z: float = Z_95,
) -> int:
    """Minimum n needed for a statistical gate to pass at the expected accuracy.

    For a statistical gate to pass, the Wilson interval's lower bound must
    be at or above the threshold. This function estimates the sample size
    needed for that to happen, given the expected true accuracy.

    Args:
        threshold: The gate's pass threshold (e.g., 0.85).
        expected_accuracy: The accuracy you expect to achieve (e.g., 0.92).
        z: Normal quantile (default 1.96 for 95% confidence).

    Returns:
        Estimated minimum sample size needed to clear the gate.

    Raises:
        ValueError: If expected_accuracy <= threshold (can never pass).
        ValueError: If threshold or expected_accuracy is outside (0, 1).

    Example:
        >>> minimum_sample_size_for_gate(0.85, 0.92)
        141
    """
    if threshold <= 0 or threshold >= 1:
        raise ValueError("threshold must be between 0 and 1")
    if expected_accuracy <= 0 or expected_accuracy >= 1:
        raise ValueError("expected_accuracy must be between 0 and 1")
    if expected_accuracy <= threshold:
        raise ValueError(
            f"expected_accuracy ({expected_accuracy}) must exceed threshold ({threshold}) "
            "for the gate to have any chance of passing"
        )
    # The margin we need is the gap between expected accuracy and threshold
    margin = expected_accuracy - threshold
    return math.ceil((z * z) * expected_accuracy * (1.0 - expected_accuracy) / (margin * margin))


def sample_size_table(
    margins: tuple[float, ...] = (0.05, 0.03, 0.02), *, p: float = 0.9
) -> list[dict[str, float | int]]:
    """Planning rows for the requested half-widths.

    Args:
        margins: Tuple of margin values to calculate.
        p: Expected proportion.

    Returns:
        List of dictionaries with margin, p, and n for each margin.
    """
    return [
        {
            "margin": margin,
            "p": p,
            "n": minimum_sample_size(margin, p=p),
        }
        for margin in margins
    ]
