"""Acceptance gates with pass/fail/inconclusive verdicts.

This module provides statistical and hard acceptance gates for evaluating
whether an AI system meets quality thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from setec_evals.core import Z_95, interval_spans_threshold, proportion_summary, wilson_interval

if TYPE_CHECKING:
    from setec_evals.exposure import ExposureInfo

Verdict = Literal["pass", "fail", "inconclusive"]
Direction = Literal["pass", "fail", "unreachable"]


@dataclass
class Criterion:
    """A single acceptance criterion.

    Attributes:
        id: Unique identifier for this criterion.
        metric: Name of the metric to evaluate.
        threshold: Minimum acceptable rate (0 to 1).
        minimum_n: Minimum sample size required.
        hard_gate: If True, fail immediately when point estimate < threshold.
    """

    id: str
    metric: str
    threshold: float
    minimum_n: int = 1
    hard_gate: bool = False

    def __post_init__(self) -> None:
        if self.threshold < 0 or self.threshold > 1:
            raise ValueError(f"threshold must be between 0 and 1, got {self.threshold}")
        if self.minimum_n < 1:
            raise ValueError(f"minimum_n must be at least 1, got {self.minimum_n}")
        if self.threshold == 1.0 and not self.hard_gate:
            raise ValueError(
                f"criterion '{self.id}': a statistical gate with threshold=1.0 can never pass. "
                "A perfect finite sample still cannot prove a true rate of exactly 1.0 because "
                "the Wilson interval's lower bound is always below 1.0. "
                "Either lower the threshold slightly (e.g., 0.99) or use hard_gate=True "
                "to require a perfect point estimate without statistical inference."
            )


@dataclass
class GateConfig:
    """Configuration for acceptance evaluation.

    Attributes:
        criteria: List of criteria to evaluate.
        stop_rule: Description of when to stop (documentation only).
    """

    criteria: list[Criterion]
    stop_rule: str = "Stop when any criterion fails."

    def __post_init__(self) -> None:
        if not self.criteria:
            raise ValueError("criteria list must not be empty; a gate with no criteria cannot pass")


@dataclass
class CaseResult:
    """Result for a single test case.

    Attributes:
        case_id: Unique identifier for this case.
        outcomes: Dictionary mapping metric names to pass/fail booleans.
        tags: Optional tags for filtering/grouping.
    """

    case_id: str
    outcomes: dict[str, bool]
    tags: list[str] = field(default_factory=list)


@dataclass
class AcceptanceResult:
    """Result of acceptance evaluation.

    Attributes:
        overall: Overall verdict (pass/fail/inconclusive).
        criteria_results: Detailed results for each criterion.
        note: Explanation of the result.
        exposure_info: Optional exposure information for the gold set.
        fresh_holdout_required: True when exposure > 0 and verdict would
            otherwise be pass; the pass is qualified and needs confirmation.
    """

    overall: Verdict
    criteria_results: list[dict[str, Any]]
    note: str
    exposure_info: ExposureInfo | None = None
    fresh_holdout_required: bool = False


def judge_criterion(
    *,
    rate: float,
    n: int,
    ci_low: float,
    ci_high: float,
    threshold: float,
    minimum_n: int,
    hard_gate: bool = False,
) -> Verdict:
    """Determine verdict for a single criterion.

    Pass only when n is large enough and the interval sits at or above the threshold.

    A hard gate fails when the point estimate is below the threshold, even if
    the Wilson interval would otherwise be inconclusive. A perfect finite
    sample still cannot prove a true rate of 1.0.

    Args:
        rate: Observed success rate (successes / n).
        n: Sample size.
        ci_low: Wilson interval lower bound.
        ci_high: Wilson interval upper bound.
        threshold: Required minimum rate.
        minimum_n: Required minimum sample size.
        hard_gate: If True, use point estimate instead of interval.

    Returns:
        "pass", "fail", or "inconclusive".
    """
    # Hard gate with n=0 must fail, not pass
    if n == 0:
        return "fail" if hard_gate else "inconclusive"

    if hard_gate:
        if rate < threshold:
            return "fail"
        if n >= minimum_n and rate >= threshold:
            return "pass"
        return "inconclusive"

    if n < minimum_n or interval_spans_threshold(ci_low, ci_high, threshold):
        return "inconclusive"
    if rate < threshold or ci_high < threshold:
        return "fail"
    if ci_low >= threshold:
        return "pass"
    return "fail"


def evaluate_acceptance(
    cases: list[CaseResult],
    config: GateConfig,
    *,
    exposure_info: ExposureInfo | None = None,
) -> AcceptanceResult:
    """Evaluate cases against acceptance criteria.

    Args:
        cases: List of case results with outcomes per metric.
        config: Gate configuration with criteria to evaluate.
        exposure_info: Optional exposure information for the gold set.
            When provided with exposure_count > 0 and the verdict is pass,
            fresh_holdout_required is set to True.

    Returns:
        AcceptanceResult with overall verdict and per-criterion details.

    Raises:
        ValueError: If case IDs are not unique.
    """
    # Check for duplicate case IDs
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        seen: set[str] = set()
        duplicates: list[str] = []
        for cid in case_ids:
            if cid in seen:
                duplicates.append(cid)
            seen.add(cid)
        raise ValueError(f"duplicate case IDs: {duplicates}")

    criteria_results: list[dict[str, Any]] = []

    for criterion in config.criteria:
        # Count successes for this metric
        successes = 0
        n = 0
        for case in cases:
            if criterion.metric in case.outcomes:
                n += 1
                if case.outcomes[criterion.metric]:
                    successes += 1

        if n == 0:
            # No cases have this metric
            verdict: Verdict = "fail" if criterion.hard_gate else "inconclusive"
            criteria_results.append(
                {
                    "id": criterion.id,
                    "metric": criterion.metric,
                    "threshold": criterion.threshold,
                    "minimum_n": criterion.minimum_n,
                    "hard_gate": criterion.hard_gate,
                    "n": 0,
                    "successes": 0,
                    "rate": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "verdict": verdict,
                    "note": "no cases have this metric",
                }
            )
            continue

        summary = proportion_summary(successes, n)
        verdict = judge_criterion(
            rate=float(summary["rate"]),
            n=n,
            ci_low=float(summary["ci_low"]),
            ci_high=float(summary["ci_high"]),
            threshold=criterion.threshold,
            minimum_n=criterion.minimum_n,
            hard_gate=criterion.hard_gate,
        )

        criteria_results.append(
            {
                "id": criterion.id,
                "metric": criterion.metric,
                "threshold": criterion.threshold,
                "minimum_n": criterion.minimum_n,
                "hard_gate": criterion.hard_gate,
                "n": n,
                "successes": successes,
                "rate": summary["rate"],
                "ci_low": summary["ci_low"],
                "ci_high": summary["ci_high"],
                "verdict": verdict,
            }
        )

    # Determine overall verdict
    verdicts = {item["verdict"] for item in criteria_results}
    if "fail" in verdicts:
        overall: Verdict = "fail"
    elif "inconclusive" in verdicts:
        overall = "inconclusive"
    else:
        overall = "pass"

    # When the gold set has been exposed (used for fix cycles) and the verdict
    # would otherwise be pass, mark that a fresh holdout is required
    fresh_holdout_required = False
    if exposure_info is not None and exposure_info.exposure_count > 0 and overall == "pass":
        fresh_holdout_required = True

    return AcceptanceResult(
        overall=overall,
        criteria_results=criteria_results,
        note=(
            "Inconclusive means n is below the minimum or the Wilson interval spans the threshold. "
            "A hard gate fails when the point estimate is below the threshold."
        ),
        exposure_info=exposure_info,
        fresh_holdout_required=fresh_holdout_required,
    )


@dataclass
class SampleSuggestion:
    """Suggestion for where to sample next when a verdict is inconclusive.

    Attributes:
        subset: Name of the subset (metric or criterion id).
        n: Current sample size.
        successes: Current number of successes.
        rate: Observed success rate.
        lower: Wilson interval lower bound.
        upper: Wilson interval upper bound.
        current_verdict: The current verdict for this subset.
        extra_needed: Smallest additional n needed for a decisive verdict.
            None when unreachable.
        direction: Expected outcome direction if samples are collected:
            'pass' if additional samples would likely clear the threshold,
            'fail' if they would likely decisively miss it,
            'unreachable' if the observed rate is too close to threshold
            for any feasible sample size to decide.
        note: Human-readable explanation of the suggestion.
    """

    subset: str
    n: int
    successes: int
    rate: float
    lower: float
    upper: float
    current_verdict: Verdict
    extra_needed: int | None
    direction: Direction
    note: str


def _z_for_confidence(confidence: float) -> float:
    """Return the normal quantile for a given confidence level.

    Uses an approximation of the inverse normal CDF for common values.
    """
    if confidence == 0.95:
        return Z_95
    if confidence == 0.99:
        return 2.5758293035489
    if confidence == 0.90:
        return 1.6448536269514722
    alpha = 1.0 - confidence
    p = 1.0 - alpha / 2.0
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)


def _smoothed_rate(successes: int, n: int) -> float:
    """Return a conservative smoothed rate using Laplace (add-one) smoothing.

    Adds one pseudo-success and one pseudo-failure to avoid treating
    a zero-failure subset as perfect or a zero-success subset as hopeless.
    This is a standard Bayesian approach for rate estimation when planning
    future samples.

    For example:
        - 10/10 observed -> smoothed to 11/12 ≈ 0.917 (not 1.0)
        - 0/10 observed -> smoothed to 1/12 ≈ 0.083 (not 0.0)
    """
    return (successes + 1) / (n + 2)


def _extra_samples_for_pass(
    successes: int,
    n: int,
    threshold: float,
    z: float,
    *,
    max_search: int = 100000,
) -> int | None:
    """Find the smallest additional n so Wilson lower bound >= threshold.

    Uses the observed rate (smoothed for estimation) to project how many
    more samples at that rate would push the lower bound above threshold.

    Returns None if unreachable within max_search additional samples.
    """
    rate_proj = 0.5 if n == 0 else _smoothed_rate(successes, n)
    if rate_proj <= threshold:
        return None
    for extra in range(1, max_search + 1):
        new_n = n + extra
        new_successes = successes + round(extra * rate_proj)
        new_successes = min(new_successes, new_n)
        low, _ = wilson_interval(new_successes, new_n, z=z)
        if low >= threshold:
            return extra
    return None


def _extra_samples_for_fail(
    successes: int,
    n: int,
    threshold: float,
    z: float,
    *,
    max_search: int = 100000,
) -> int | None:
    """Find the smallest additional n so Wilson upper bound < threshold.

    Uses the observed rate (smoothed for estimation) to project how many
    more samples at that rate would push the upper bound below threshold.

    Returns None if unreachable within max_search additional samples.
    """
    rate_proj = 0.5 if n == 0 else _smoothed_rate(successes, n)
    if rate_proj >= threshold:
        return None
    for extra in range(1, max_search + 1):
        new_n = n + extra
        new_successes = successes + round(extra * rate_proj)
        new_successes = max(0, min(new_successes, new_n))
        _, high = wilson_interval(new_successes, new_n, z=z)
        if high < threshold:
            return extra
    return None


def suggest_next_samples(
    per_subset_counts: dict[str, tuple[int, int]],
    threshold: float,
    *,
    confidence: float = 0.95,
    weights: dict[str, float] | None = None,
    budget: int | None = None,
    at_threshold_tolerance: float = 0.01,
    max_extra: int = 10000,
) -> list[SampleSuggestion]:
    """Suggest where to sample next when subsets have inconclusive verdicts.

    Given per-subset counts (successes, n), calculates how many additional
    samples are needed to reach a decisive pass or fail verdict for each
    inconclusive subset.

    The estimation uses Laplace (add-one) smoothing for the projected rate,
    so a zero-failure subset is not treated as perfect. For example, 10/10
    observed is smoothed to 11/12 ≈ 91.7% when estimating future outcomes.

    When the observed rate is at or very near the threshold (within
    at_threshold_tolerance), or when the required extra samples exceed
    max_extra, the subset is marked as 'unreachable' rather than suggesting
    a misleadingly large sample size.

    Args:
        per_subset_counts: Dictionary mapping subset names to (successes, n).
        threshold: The pass threshold (0 to 1).
        confidence: Confidence level for Wilson intervals (default 0.95).
        weights: Optional dictionary of subset weights for ranking (e.g.,
            production traffic share). Higher weight = higher priority.
            When provided, subsets are ranked by extra_needed / weight.
        budget: Optional total labelling budget. When provided, allocates
            samples greedily to subsets that can be resolved within budget.
        at_threshold_tolerance: When the observed rate is within this
            tolerance of the threshold, mark as unreachable (default 0.01).
        max_extra: Maximum extra samples to consider feasible; beyond this
            the subset is marked unreachable (default 10000).

    Returns:
        List of SampleSuggestion objects, ranked by:
        1. Inconclusive subsets first (decisive subsets at the end)
        2. Among inconclusive: by extra_needed ascending (or weighted rank)
        3. Unreachable subsets last among inconclusive

    Raises:
        ValueError: If threshold is outside (0, 1).
        ValueError: If confidence is outside (0, 1).
        ValueError: If any count is negative or successes > n.
        ValueError: If any weight is non-positive.
        ValueError: If budget is non-positive.
        ValueError: If at_threshold_tolerance is negative.
        ValueError: If max_extra is not positive.

    Example:
        >>> counts = {"accuracy": (85, 100), "safety": (48, 50)}
        >>> suggestions = suggest_next_samples(counts, threshold=0.85)
        >>> for s in suggestions:
        ...     print(f"{s.subset}: {s.direction}, need {s.extra_needed} more")
    """
    if threshold <= 0 or threshold >= 1:
        raise ValueError(f"threshold must be between 0 and 1 exclusive, got {threshold}")
    if confidence <= 0 or confidence >= 1:
        raise ValueError(f"confidence must be between 0 and 1 exclusive, got {confidence}")
    if weights is not None:
        for subset, w in weights.items():
            if w <= 0:
                raise ValueError(f"weight for '{subset}' must be positive, got {w}")
    if budget is not None and budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")
    if at_threshold_tolerance < 0:
        raise ValueError(
            f"at_threshold_tolerance must be non-negative, got {at_threshold_tolerance}"
        )
    if max_extra <= 0:
        raise ValueError(f"max_extra must be positive, got {max_extra}")

    z = _z_for_confidence(confidence)
    suggestions: list[SampleSuggestion] = []

    for subset, (successes, n) in per_subset_counts.items():
        if successes < 0:
            raise ValueError(f"successes for '{subset}' must be non-negative, got {successes}")
        if n < 0:
            raise ValueError(f"n for '{subset}' must be non-negative, got {n}")
        if successes > n:
            raise ValueError(f"successes ({successes}) cannot exceed n ({n}) for '{subset}'")

        if n == 0:
            suggestions.append(
                SampleSuggestion(
                    subset=subset,
                    n=0,
                    successes=0,
                    rate=0.0,
                    lower=0.0,
                    upper=0.0,
                    current_verdict="inconclusive",
                    extra_needed=None,
                    direction="unreachable",
                    note="No samples yet; collect initial data to estimate the true rate.",
                )
            )
            continue

        low, high = wilson_interval(successes, n, z=z)
        rate = successes / n

        if low >= threshold:
            verdict: Verdict = "pass"
        elif high < threshold:
            verdict = "fail"
        elif interval_spans_threshold(low, high, threshold):
            verdict = "inconclusive"
        else:
            verdict = "fail"

        if verdict != "inconclusive":
            note_text = f"Already decisive: {verdict}."
            suggestions.append(
                SampleSuggestion(
                    subset=subset,
                    n=n,
                    successes=successes,
                    rate=rate,
                    lower=low,
                    upper=high,
                    current_verdict=verdict,
                    extra_needed=0,
                    direction="pass" if verdict == "pass" else "fail",
                    note=note_text,
                )
            )
            continue

        at_threshold = abs(rate - threshold) <= at_threshold_tolerance
        if at_threshold:
            direction: Direction = "unreachable"
            extra_needed: int | None = None
            note = (
                f"Observed rate ({rate:.1%}) is at the threshold ({threshold:.1%}); "
                "no feasible sample size will decide this. Collect a larger fresh sample "
                "to refine the estimate, or revisit whether the threshold is appropriate."
            )
        else:
            extra_pass = _extra_samples_for_pass(successes, n, threshold, z, max_search=max_extra)
            extra_fail = _extra_samples_for_fail(successes, n, threshold, z, max_search=max_extra)

            if extra_pass is None and extra_fail is None:
                direction = "unreachable"
                extra_needed = None
                note = (
                    f"Rate ({rate:.1%}) is too close to threshold ({threshold:.1%}); "
                    f"no feasible sample size (up to {max_extra}) can decide the verdict."
                )
            elif extra_pass is not None and extra_fail is not None:
                if extra_pass <= extra_fail:
                    if extra_pass > max_extra:
                        direction = "unreachable"
                        extra_needed = None
                        note = (
                            f"Rate ({rate:.1%}) sits near threshold ({threshold:.1%}); "
                            f"would need {extra_pass}+ samples which exceeds the feasible cap."
                        )
                    else:
                        direction = "pass"
                        extra_needed = extra_pass
                        note = (
                            f"Collect {extra_pass} more samples; if the observed rate "
                            f"({rate:.1%}) holds, the lower bound should clear {threshold:.1%}."
                        )
                else:
                    if extra_fail > max_extra:
                        direction = "unreachable"
                        extra_needed = None
                        note = (
                            f"Rate ({rate:.1%}) sits near threshold ({threshold:.1%}); "
                            f"would need {extra_fail}+ samples which exceeds the feasible cap."
                        )
                    else:
                        direction = "fail"
                        extra_needed = extra_fail
                        note = (
                            f"Collect {extra_fail} more samples; if the observed rate "
                            f"({rate:.1%}) holds, the upper bound should fall below {threshold:.1%}."
                        )
            elif extra_pass is not None:
                if extra_pass > max_extra:
                    direction = "unreachable"
                    extra_needed = None
                    note = (
                        f"Rate ({rate:.1%}) would need {extra_pass}+ samples to pass, "
                        f"which exceeds the feasible cap of {max_extra}."
                    )
                else:
                    direction = "pass"
                    extra_needed = extra_pass
                    note = (
                        f"Collect {extra_pass} more samples; if the observed rate "
                        f"({rate:.1%}) holds, the lower bound should clear {threshold:.1%}."
                    )
            elif extra_fail is not None:
                if extra_fail > max_extra:
                    direction = "unreachable"
                    extra_needed = None
                    note = (
                        f"Rate ({rate:.1%}) would need {extra_fail}+ samples to fail decisively, "
                        f"which exceeds the feasible cap of {max_extra}."
                    )
                else:
                    direction = "fail"
                    extra_needed = extra_fail
                    note = (
                        f"Collect {extra_fail} more samples; if the observed rate "
                        f"({rate:.1%}) holds, the upper bound should fall below {threshold:.1%}."
                    )
            else:
                direction = "unreachable"
                extra_needed = None
                note = (
                    f"Rate ({rate:.1%}) is too close to threshold ({threshold:.1%}); "
                    "no feasible sample size can decide the verdict."
                )

        suggestions.append(
            SampleSuggestion(
                subset=subset,
                n=n,
                successes=successes,
                rate=rate,
                lower=low,
                upper=high,
                current_verdict=verdict,
                extra_needed=extra_needed,
                direction=direction,
                note=note,
            )
        )

    def sort_key(s: SampleSuggestion) -> tuple[int, float, str]:
        is_decisive = 0 if s.current_verdict == "inconclusive" else 1
        if s.extra_needed is None:
            rank = float("inf")
        elif weights is not None and s.subset in weights:
            rank = s.extra_needed / weights[s.subset]
        else:
            rank = float(s.extra_needed)
        return (is_decisive, rank, s.subset)

    suggestions.sort(key=sort_key)

    if budget is not None:
        allocated: list[SampleSuggestion] = []
        remaining = budget
        for s in suggestions:
            if s.current_verdict != "inconclusive":
                s_copy = SampleSuggestion(
                    subset=s.subset,
                    n=s.n,
                    successes=s.successes,
                    rate=s.rate,
                    lower=s.lower,
                    upper=s.upper,
                    current_verdict=s.current_verdict,
                    extra_needed=0,
                    direction=s.direction,
                    note=s.note + " (no allocation needed)",
                )
                allocated.append(s_copy)
                continue
            if s.extra_needed is None:
                s_copy = SampleSuggestion(
                    subset=s.subset,
                    n=s.n,
                    successes=s.successes,
                    rate=s.rate,
                    lower=s.lower,
                    upper=s.upper,
                    current_verdict=s.current_verdict,
                    extra_needed=None,
                    direction=s.direction,
                    note=s.note + " (cannot allocate: unreachable)",
                )
                allocated.append(s_copy)
                continue
            if s.extra_needed <= remaining:
                remaining -= s.extra_needed
                s_copy = SampleSuggestion(
                    subset=s.subset,
                    n=s.n,
                    successes=s.successes,
                    rate=s.rate,
                    lower=s.lower,
                    upper=s.upper,
                    current_verdict=s.current_verdict,
                    extra_needed=s.extra_needed,
                    direction=s.direction,
                    note=s.note + f" (allocated {s.extra_needed} from budget)",
                )
                allocated.append(s_copy)
            else:
                s_copy = SampleSuggestion(
                    subset=s.subset,
                    n=s.n,
                    successes=s.successes,
                    rate=s.rate,
                    lower=s.lower,
                    upper=s.upper,
                    current_verdict=s.current_verdict,
                    extra_needed=s.extra_needed,
                    direction=s.direction,
                    note=s.note + f" (exceeds remaining budget of {remaining})",
                )
                allocated.append(s_copy)
        return allocated

    return suggestions
