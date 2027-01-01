"""Acceptance testing and sign-off for AI POCs.

setec-evals provides statistical tools for evaluating AI system quality:
Wilson score intervals, exact McNemar tests, sample-size planning, and
acceptance gates with pass/fail/inconclusive verdicts.
"""

from __future__ import annotations

from setec_evals.comparison import compare_runs
from setec_evals.core import (
    DEFAULT_ALPHA,
    VERDICT_BETTER,
    VERDICT_INDISTINGUISHABLE,
    VERDICT_WORSE,
    Z_95,
    compare_metric,
    experiment_summary_text,
    interval_spans_threshold,
    mcnemar_exact_p,
    minimum_sample_size,
    minimum_sample_size_for_gate,
    paired_counts,
    paired_verdict,
    plain_english_summary,
    proportion_summary,
    sample_size_table,
    wilson_interval,
)
from setec_evals.exposure import (
    ExposureInfo,
    exposure_caveat,
    get_exposure_count,
    gold_set_fingerprint,
    load_exposure_info,
    record_exposure,
)
from setec_evals.gates import (
    AcceptanceResult,
    CaseResult,
    Criterion,
    GateConfig,
    SampleSuggestion,
    evaluate_acceptance,
    judge_criterion,
    suggest_next_samples,
)
from setec_evals.report import render_markdown_report, render_text_report

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # Constants
    "Z_95",
    "DEFAULT_ALPHA",
    "VERDICT_BETTER",
    "VERDICT_WORSE",
    "VERDICT_INDISTINGUISHABLE",
    # Core statistics
    "wilson_interval",
    "proportion_summary",
    "interval_spans_threshold",
    "mcnemar_exact_p",
    "paired_verdict",
    "paired_counts",
    "compare_metric",
    "minimum_sample_size",
    "minimum_sample_size_for_gate",
    "sample_size_table",
    "plain_english_summary",
    "experiment_summary_text",
    # Exposure tracking
    "gold_set_fingerprint",
    "ExposureInfo",
    "record_exposure",
    "get_exposure_count",
    "load_exposure_info",
    "exposure_caveat",
    # Gates
    "Criterion",
    "GateConfig",
    "CaseResult",
    "AcceptanceResult",
    "SampleSuggestion",
    "judge_criterion",
    "evaluate_acceptance",
    "suggest_next_samples",
    # Comparison
    "compare_runs",
    # Reports
    "render_text_report",
    "render_markdown_report",
]
