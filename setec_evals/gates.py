"""Acceptance gates with pass/fail/inconclusive verdicts.

This module provides statistical and hard acceptance gates for evaluating
whether an AI system meets quality thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from setec_evals.core import interval_spans_threshold, proportion_summary

if TYPE_CHECKING:
    from setec_evals.exposure import ExposureInfo

Verdict = Literal["pass", "fail", "inconclusive"]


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
