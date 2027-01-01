"""Optional Langfuse integration for publishing evaluation results.

This module requires the langfuse package. Install with:
    pip install "setec-evals[langfuse] @ git+https://github.com/WaiteM124/setec-evals.git"
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from setec_evals.core import proportion_summary
from setec_evals.gates import AcceptanceResult, CaseResult, suggest_next_samples

if TYPE_CHECKING:
    from langfuse import Langfuse

    from setec_evals.exposure import ExposureInfo


def _check_langfuse_available() -> None:
    """Raise ImportError if langfuse is not installed."""
    try:
        import langfuse  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "langfuse is required for this feature. Install with: "
            'pip install "setec-evals[langfuse] @ git+https://github.com/WaiteM124/setec-evals.git"'
        ) from e


def publish_acceptance_scores(
    client: Langfuse,
    result: AcceptanceResult,
    *,
    dataset_run_id: str | None = None,
    trace_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    exposure_info: ExposureInfo | None = None,
) -> list[Any]:
    """Publish acceptance results as Langfuse scores.

    Args:
        client: Langfuse client instance.
        result: Acceptance evaluation result to publish.
        dataset_run_id: If provided, attach scores to this dataset run.
        trace_id: If provided, attach scores to this trace.
        metadata: Additional metadata to include with scores.
        exposure_info: Optional exposure information. If provided,
            publishes a gold_set_exposure score and includes fingerprint
            in metadata. Falls back to result.exposure_info if not provided.

    Returns:
        List of created score objects.

    Raises:
        ImportError: If langfuse is not installed.
        ValueError: If neither dataset_run_id nor trace_id is provided.
    """
    _check_langfuse_available()

    if dataset_run_id is None and trace_id is None:
        raise ValueError("either dataset_run_id or trace_id must be provided")

    # Use provided exposure_info or fall back to result's exposure_info
    effective_exposure = exposure_info or result.exposure_info

    scores: list[Any] = []
    base_metadata = metadata or {}

    # Add fingerprint to base metadata if exposure info is available
    if effective_exposure is not None:
        base_metadata = {**base_metadata, "gold_set_fingerprint": effective_exposure.fingerprint}

    for criterion in result.criteria_results:
        score_metadata = {
            **base_metadata,
            "criterion_id": criterion["id"],
            "threshold": criterion["threshold"],
            "minimum_n": criterion["minimum_n"],
            "hard_gate": criterion.get("hard_gate", False),
            "n": criterion["n"],
            "successes": criterion.get("successes", 0),
            "ci_low": criterion["ci_low"],
            "ci_high": criterion["ci_high"],
            "level": 0.95,
        }

        comment = (
            f"95% Wilson {criterion['ci_low']:.4f}-{criterion['ci_high']:.4f}; "
            f"n={criterion['n']}; verdict={criterion['verdict']}"
        )

        score_kwargs: dict[str, Any] = {
            "name": f"{criterion['metric']}_acceptance",
            "value": criterion["rate"],
            "data_type": "NUMERIC",
            "comment": comment,
            "metadata": score_metadata,
        }

        if dataset_run_id:
            score_kwargs["dataset_run_id"] = dataset_run_id
        if trace_id:
            score_kwargs["trace_id"] = trace_id

        score = client.create_score(**score_kwargs)
        scores.append(score)

    # Publish overall result with sample suggestions if any verdict is inconclusive
    overall_value = {"pass": 1.0, "fail": 0.0, "inconclusive": 0.5}.get(result.overall, 0.0)
    overall_comment = f"Overall verdict: {result.overall}"
    if result.fresh_holdout_required:
        overall_comment += " (fresh holdout required)"

    overall_metadata: dict[str, Any] = {
        **base_metadata,
        "verdict": result.overall,
        "fresh_holdout_required": result.fresh_holdout_required,
    }

    # Add sample suggestions to metadata if any verdict is inconclusive
    has_inconclusive = result.overall == "inconclusive" or any(
        c["verdict"] == "inconclusive" for c in result.criteria_results
    )
    if has_inconclusive:
        per_subset_counts: dict[str, tuple[int, int]] = {}
        thresholds: dict[str, float] = {}
        for c in result.criteria_results:
            if c.get("hard_gate"):
                continue
            per_subset_counts[c["id"]] = (c["successes"], c["n"])
            thresholds[c["id"]] = c["threshold"]

        if per_subset_counts:
            suggestions_data: list[dict[str, Any]] = []
            first_threshold = next(iter(thresholds.values()))
            if all(t == first_threshold for t in thresholds.values()):
                suggestions = suggest_next_samples(per_subset_counts, first_threshold)
            else:
                suggestions = []
                for subset_id, (successes, n) in per_subset_counts.items():
                    threshold = thresholds[subset_id]
                    ss = suggest_next_samples({subset_id: (successes, n)}, threshold)
                    suggestions.extend(ss)
                suggestions.sort(
                    key=lambda s: (
                        0 if s.current_verdict == "inconclusive" else 1,
                        s.extra_needed if s.extra_needed is not None else float("inf"),
                        s.subset,
                    )
                )

            for s in suggestions:
                if s.current_verdict == "inconclusive":
                    suggestions_data.append(
                        {
                            "subset": s.subset,
                            "n": s.n,
                            "successes": s.successes,
                            "rate": s.rate,
                            "extra_needed": s.extra_needed,
                            "direction": s.direction,
                            "note": s.note,
                        }
                    )

            if suggestions_data:
                overall_metadata["sample_suggestions"] = suggestions_data
                top = suggestions_data[0]
                if top["direction"] == "unreachable":
                    overall_comment += (
                        f" | Where to sample next: {top['subset']} is unreachable "
                        "(rate too close to threshold)."
                    )
                else:
                    overall_comment += (
                        f" | Where to sample next: {top['subset']} needs "
                        f"{top['extra_needed']} more samples -> {top['direction']}. "
                        "Use FRESH cases."
                    )

    overall_kwargs: dict[str, Any] = {
        "name": "acceptance_overall",
        "value": overall_value,
        "data_type": "NUMERIC",
        "comment": overall_comment,
        "metadata": overall_metadata,
    }

    if dataset_run_id:
        overall_kwargs["dataset_run_id"] = dataset_run_id
    if trace_id:
        overall_kwargs["trace_id"] = trace_id

    scores.append(client.create_score(**overall_kwargs))

    # Publish gold_set_exposure score if exposure info is available
    if effective_exposure is not None:
        exposure_comment = f"Gold set fingerprint: {effective_exposure.fingerprint[:16]}..."
        if effective_exposure.exposure_count > 0:
            cycles = "cycle" if effective_exposure.exposure_count == 1 else "cycles"
            exposure_comment += (
                f" Used for {effective_exposure.exposure_count} fix {cycles}; "
                "interval likely optimistic."
            )
        exposure_kwargs: dict[str, Any] = {
            "name": "gold_set_exposure",
            "value": float(effective_exposure.exposure_count),
            "data_type": "NUMERIC",
            "comment": exposure_comment,
            "metadata": {
                **base_metadata,
                "fingerprint": effective_exposure.fingerprint,
                "entries": effective_exposure.entries,
            },
        }
        if dataset_run_id:
            exposure_kwargs["dataset_run_id"] = dataset_run_id
        if trace_id:
            exposure_kwargs["trace_id"] = trace_id

        scores.append(client.create_score(**exposure_kwargs))

    return scores


def publish_case_scores(
    client: Langfuse,
    cases: list[CaseResult],
    *,
    trace_id: str,
    metric_names: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[Any]:
    """Publish per-case evaluation scores to Langfuse.

    Args:
        client: Langfuse client instance.
        cases: List of case results.
        trace_id: Trace ID to attach scores to.
        metric_names: Metrics to publish. If None, publishes all metrics.
        metadata: Additional metadata to include.

    Returns:
        List of created score objects.

    Raises:
        ImportError: If langfuse is not installed.
    """
    _check_langfuse_available()

    scores: list[Any] = []
    base_metadata = metadata or {}

    for case in cases:
        metrics_to_publish = metric_names or list(case.outcomes.keys())

        for metric in metrics_to_publish:
            if metric not in case.outcomes:
                continue

            score = client.create_score(
                trace_id=trace_id,
                name=metric,
                value=1.0 if case.outcomes[metric] else 0.0,
                data_type="NUMERIC",
                metadata={
                    **base_metadata,
                    "case_id": case.case_id,
                    "tags": case.tags,
                },
            )
            scores.append(score)

    return scores


def publish_wilson_scores(
    client: Langfuse,
    cases: list[CaseResult],
    metric_names: list[str],
    *,
    dataset_run_id: str | None = None,
    trace_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    exposure_info: ExposureInfo | None = None,
) -> list[Any]:
    """Publish Wilson interval scores for metrics across all cases.

    Creates run-level scores with the rate and confidence interval bounds.

    Args:
        client: Langfuse client instance.
        cases: List of case results.
        metric_names: Metrics to calculate and publish.
        dataset_run_id: If provided, attach scores to this dataset run.
        trace_id: If provided, attach scores to this trace.
        metadata: Additional metadata to include.
        exposure_info: Optional exposure information. If provided,
            publishes a gold_set_exposure score and includes fingerprint
            in metadata.

    Returns:
        List of created score objects.

    Raises:
        ImportError: If langfuse is not installed.
        ValueError: If neither dataset_run_id nor trace_id is provided.
    """
    _check_langfuse_available()

    if dataset_run_id is None and trace_id is None:
        raise ValueError("either dataset_run_id or trace_id must be provided")

    scores: list[Any] = []
    base_metadata = metadata or {}

    # Add fingerprint to base metadata if exposure info is available
    if exposure_info is not None:
        base_metadata = {**base_metadata, "gold_set_fingerprint": exposure_info.fingerprint}

    for metric in metric_names:
        successes = 0
        n = 0
        for case in cases:
            if metric in case.outcomes:
                n += 1
                if case.outcomes[metric]:
                    successes += 1

        if n == 0:
            continue

        summary = proportion_summary(successes, n)

        score_kwargs_base: dict[str, Any] = {
            "data_type": "NUMERIC",
            "metadata": {
                **base_metadata,
                "n": n,
                "successes": successes,
                "ci_low": summary["ci_low"],
                "ci_high": summary["ci_high"],
                "level": 0.95,
            },
        }

        if dataset_run_id:
            score_kwargs_base["dataset_run_id"] = dataset_run_id
        if trace_id:
            score_kwargs_base["trace_id"] = trace_id

        # Rate score
        scores.append(
            client.create_score(
                **score_kwargs_base,
                name=metric,
                value=summary["rate"],
                comment=f"95% Wilson {summary['ci_low']:.4f}-{summary['ci_high']:.4f}; n={n}",
            )
        )

        # Individual bound scores for dashboard widgets
        scores.append(
            client.create_score(
                **{**score_kwargs_base, "metadata": base_metadata},
                name=f"{metric}_n",
                value=float(n),
            )
        )
        scores.append(
            client.create_score(
                **{**score_kwargs_base, "metadata": base_metadata},
                name=f"{metric}_ci_low",
                value=summary["ci_low"],
            )
        )
        scores.append(
            client.create_score(
                **{**score_kwargs_base, "metadata": base_metadata},
                name=f"{metric}_ci_high",
                value=summary["ci_high"],
            )
        )

    # Publish gold_set_exposure score if exposure info is available
    if exposure_info is not None:
        exposure_comment = f"Gold set fingerprint: {exposure_info.fingerprint[:16]}..."
        if exposure_info.exposure_count > 0:
            cycles = "cycle" if exposure_info.exposure_count == 1 else "cycles"
            exposure_comment += (
                f" Used for {exposure_info.exposure_count} fix {cycles}; "
                "interval likely optimistic."
            )
        exposure_kwargs: dict[str, Any] = {
            "name": "gold_set_exposure",
            "value": float(exposure_info.exposure_count),
            "data_type": "NUMERIC",
            "comment": exposure_comment,
            "metadata": {
                **base_metadata,
                "fingerprint": exposure_info.fingerprint,
                "entries": exposure_info.entries,
            },
        }
        if dataset_run_id:
            exposure_kwargs["dataset_run_id"] = dataset_run_id
        if trace_id:
            exposure_kwargs["trace_id"] = trace_id

        scores.append(client.create_score(**exposure_kwargs))

    return scores
