"""Paired comparison of two evaluation runs on the same cases."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from setec_evals.core import compare_metric
from setec_evals.exposure import exposure_caveat
from setec_evals.gates import CaseResult

if TYPE_CHECKING:
    from setec_evals.exposure import ExposureInfo


def compare_runs(
    run_a: list[CaseResult],
    run_b: list[CaseResult],
    *,
    metrics: list[str] | None = None,
    alpha: float = 0.05,
    exposure_info: ExposureInfo | None = None,
) -> dict[str, Any]:
    """Paired comparison of two runs on shared case IDs.

    Uses McNemar's exact test to determine if run B is statistically
    better or worse than run A on each metric.

    Args:
        run_a: Case results from the first (baseline) run.
        run_b: Case results from the second (comparison) run.
        metrics: List of metric names to compare. If None, uses all
            metrics that appear in both runs.
        alpha: Significance level for McNemar test (default 0.05).
        exposure_info: Optional exposure information for the gold set.
            When provided with exposure_count > 0, a caveat is included
            in the output noting that if run B was built from run A's
            failures on this set, the comparison may be optimistic.

    Returns:
        Dictionary with:
        - n_shared: Number of cases in both runs
        - n_excluded_from_a: Cases only in run B
        - n_excluded_from_b: Cases only in run A
        - metrics: Per-metric comparison results with verdicts
        - exposure_info: ExposureInfo if provided
        - exposure_caveat: Warning message if exposure_count > 0

    Raises:
        ValueError: If runs share no cases.
        ValueError: If duplicate case IDs exist in either run.
    """
    # Check for duplicate case IDs in each run
    ids_a = [case.case_id for case in run_a]
    ids_b = [case.case_id for case in run_b]

    if len(ids_a) != len(set(ids_a)):
        raise ValueError("run_a contains duplicate case IDs")
    if len(ids_b) != len(set(ids_b)):
        raise ValueError("run_b contains duplicate case IDs")

    # Build lookup dictionaries
    cases_a = {case.case_id: case for case in run_a}
    cases_b = {case.case_id: case for case in run_b}

    shared = sorted(set(cases_a) & set(cases_b))
    excluded_from_b = sorted(set(cases_a) - set(cases_b))
    excluded_from_a = sorted(set(cases_b) - set(cases_a))

    if not shared:
        raise ValueError(
            f"runs share no cases: only in A: {excluded_from_b}; only in B: {excluded_from_a}"
        )

    # Determine metrics to compare
    if metrics is None:
        all_metrics: set[str] = set()
        for case in run_a:
            all_metrics.update(case.outcomes.keys())
        for case in run_b:
            all_metrics.update(case.outcomes.keys())
        metrics = sorted(all_metrics)

    # Compare each metric
    metric_results: dict[str, Any] = {}
    for metric in metrics:
        # Find cases that have this metric in both runs
        paired_ids = [
            case_id
            for case_id in shared
            if metric in cases_a[case_id].outcomes and metric in cases_b[case_id].outcomes
        ]

        if not paired_ids:
            metric_results[metric] = {
                "fixed": 0,
                "broken": 0,
                "both_right": 0,
                "both_wrong": 0,
                "n": 0,
                "p_value": 1.0,
                "alpha": alpha,
                "verdict": "not distinguishable at this sample size",
                "note": "metric absent from paired cases",
            }
            continue

        first = [cases_a[case_id].outcomes[metric] for case_id in paired_ids]
        second = [cases_b[case_id].outcomes[metric] for case_id in paired_ids]
        metric_results[metric] = compare_metric(first, second, alpha=alpha)

    result: dict[str, Any] = {
        "n_shared": len(shared),
        "n_excluded_from_a": len(excluded_from_a),
        "n_excluded_from_b": len(excluded_from_b),
        "excluded_from_a": excluded_from_a,
        "excluded_from_b": excluded_from_b,
        "metrics": metric_results,
        "note": (
            "Verdicts use a two-sided exact McNemar test. "
            "'better' and 'worse' describe run B relative to run A."
        ),
    }

    if exposure_info is not None:
        result["exposure_info"] = exposure_info.to_dict()
        if exposure_info.exposure_count > 0:
            result["exposure_caveat"] = exposure_caveat(
                exposure_info.exposure_count, for_comparison=True
            )

    return result
