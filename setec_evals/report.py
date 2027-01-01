"""Text and Markdown report generation for acceptance results."""

from __future__ import annotations

from setec_evals.exposure import exposure_caveat
from setec_evals.gates import AcceptanceResult, SampleSuggestion, suggest_next_samples


def _get_sample_suggestions(result: AcceptanceResult) -> list[SampleSuggestion]:
    """Extract sample suggestions from an acceptance result if any verdict is inconclusive.

    Returns an empty list if all verdicts are decisive.
    """
    has_inconclusive = result.overall == "inconclusive" or any(
        c["verdict"] == "inconclusive" for c in result.criteria_results
    )
    if not has_inconclusive:
        return []

    per_subset_counts: dict[str, tuple[int, int]] = {}
    thresholds: dict[str, float] = {}
    for c in result.criteria_results:
        if c.get("hard_gate"):
            continue
        per_subset_counts[c["id"]] = (c["successes"], c["n"])
        thresholds[c["id"]] = c["threshold"]

    if not per_subset_counts:
        return []

    first_threshold = next(iter(thresholds.values()))
    if all(t == first_threshold for t in thresholds.values()):
        return suggest_next_samples(per_subset_counts, first_threshold)

    all_suggestions: list[SampleSuggestion] = []
    for subset_id, (successes, n) in per_subset_counts.items():
        threshold = thresholds[subset_id]
        suggestions = suggest_next_samples({subset_id: (successes, n)}, threshold)
        all_suggestions.extend(suggestions)

    all_suggestions.sort(
        key=lambda s: (
            0 if s.current_verdict == "inconclusive" else 1,
            s.extra_needed if s.extra_needed is not None else float("inf"),
            s.subset,
        )
    )
    return all_suggestions


def _render_suggestions_text(suggestions: list[SampleSuggestion]) -> list[str]:
    """Render sample suggestions as plain text lines."""
    lines: list[str] = []
    lines.append("Where to sample next")
    lines.append("-" * 20)
    lines.append(
        "Recommendation: collect FRESH cases; do not reuse spent holdout "
        "data, as this would optimistically bias the interval."
    )
    lines.append("")

    inconclusive = [s for s in suggestions if s.current_verdict == "inconclusive"]
    for s in inconclusive[:5]:
        if s.direction == "unreachable":
            lines.append(f"  {s.subset}: UNREACHABLE")
            lines.append(f"      {s.note}")
        else:
            direction_arrow = "-> pass" if s.direction == "pass" else "-> fail"
            lines.append(f"  {s.subset}: need {s.extra_needed} more samples {direction_arrow}")
            lines.append(
                f"      Current: {s.successes}/{s.n} ({s.rate:.1%}), CI: {s.lower:.3f}-{s.upper:.3f}"
            )
    lines.append("")
    return lines


def render_text_report(result: AcceptanceResult) -> str:
    """Render an acceptance result as plain text.

    Args:
        result: The acceptance evaluation result.

    Returns:
        Human-readable plain text report.
    """
    lines: list[str] = []
    verdict_str = result.overall.upper()
    if result.fresh_holdout_required:
        verdict_str += " (fresh holdout required)"
    lines.append(f"Overall verdict: {verdict_str}")
    lines.append("")

    # Add exposure warning if applicable
    if result.exposure_info is not None and result.exposure_info.exposure_count > 0:
        caveat = exposure_caveat(result.exposure_info.exposure_count)
        lines.append(f"WARNING: {caveat}")
        lines.append("")

    for criterion in result.criteria_results:
        verdict_symbol = {"pass": "[PASS]", "fail": "[FAIL]", "inconclusive": "[????]"}.get(
            criterion["verdict"], "[????]"
        )
        lines.append(f"{verdict_symbol} {criterion['id']} ({criterion['metric']})")
        lines.append(
            f"    Rate: {criterion['rate']:.4f} ({criterion['successes']}/{criterion['n']})"
        )
        lines.append(f"    95% Wilson CI: {criterion['ci_low']:.4f} - {criterion['ci_high']:.4f}")
        lines.append(f"    Threshold: {criterion['threshold']:.4f}")
        gate_type = "hard gate" if criterion.get("hard_gate") else "statistical gate"
        lines.append(f"    Type: {gate_type}, minimum n={criterion['minimum_n']}")
        if "note" in criterion:
            lines.append(f"    Note: {criterion['note']}")
        lines.append("")

    # Add sample suggestions if any verdict is inconclusive
    suggestions = _get_sample_suggestions(result)
    if suggestions:
        lines.extend(_render_suggestions_text(suggestions))

    lines.append(f"Note: {result.note}")
    return "\n".join(lines)


def _render_suggestions_markdown(suggestions: list[SampleSuggestion]) -> list[str]:
    """Render sample suggestions as Markdown lines."""
    lines: list[str] = []
    lines.append("### Where to sample next")
    lines.append("")
    lines.append(
        "> **Important:** Collect FRESH cases; do not reuse spent holdout data, "
        "as this would optimistically bias the interval."
    )
    lines.append("")

    inconclusive = [s for s in suggestions if s.current_verdict == "inconclusive"]
    if not inconclusive:
        return []

    lines.append("| Subset | Current | Rate | CI | Extra needed | Direction |")
    lines.append("|--------|--------:|-----:|---:|-------------:|-----------|")
    for s in inconclusive[:5]:
        if s.direction == "unreachable":
            extra_str = "—"
            dir_str = "unreachable"
        else:
            extra_str = str(s.extra_needed)
            dir_str = f"→ {s.direction}"
        lines.append(
            f"| {s.subset} | {s.successes}/{s.n} | {s.rate:.1%} | "
            f"{s.lower:.3f}-{s.upper:.3f} | {extra_str} | {dir_str} |"
        )
    lines.append("")
    return lines


def render_markdown_report(result: AcceptanceResult) -> str:
    """Render an acceptance result as Markdown.

    Args:
        result: The acceptance evaluation result.

    Returns:
        Markdown-formatted report suitable for documentation or PRs.
    """
    lines: list[str] = []

    # Overall verdict with emoji
    verdict_emoji = {"pass": "✅", "fail": "❌", "inconclusive": "⚠️"}.get(result.overall, "❓")
    verdict_str = result.overall.upper()
    if result.fresh_holdout_required:
        verdict_str += " (fresh holdout required)"
    lines.append(f"## Acceptance Result: {verdict_emoji} {verdict_str}")
    lines.append("")

    # Add exposure warning if applicable
    if result.exposure_info is not None and result.exposure_info.exposure_count > 0:
        caveat = exposure_caveat(result.exposure_info.exposure_count)
        lines.append(f"> ⚠️ **Warning:** {caveat}")
        lines.append("")

    # Summary table
    lines.append("### Criteria Summary")
    lines.append("")
    lines.append("| Criterion | Metric | Rate | 95% Wilson CI | Threshold | Verdict |")
    lines.append("|-----------|--------|-----:|---------------|----------:|---------|")

    for criterion in result.criteria_results:
        rate_str = f"{criterion['rate']:.4f}" if criterion["n"] > 0 else "N/A"
        ci_str = (
            f"{criterion['ci_low']:.4f}-{criterion['ci_high']:.4f}" if criterion["n"] > 0 else "N/A"
        )
        verdict_symbol = {"pass": "✅", "fail": "❌", "inconclusive": "⚠️"}.get(
            criterion["verdict"], "❓"
        )
        lines.append(
            f"| {criterion['id']} | `{criterion['metric']}` | "
            f"{rate_str} | {ci_str} | {criterion['threshold']:.2f} | "
            f"{verdict_symbol} {criterion['verdict']} |"
        )

    lines.append("")

    # Detailed results
    lines.append("### Detailed Results")
    lines.append("")

    for criterion in result.criteria_results:
        gate_type = "Hard gate" if criterion.get("hard_gate") else "Statistical gate"
        lines.append(f"**{criterion['id']}** (`{criterion['metric']}`)")
        lines.append("")
        lines.append(f"- {gate_type}, minimum n = {criterion['minimum_n']}")
        lines.append(f"- Sample: {criterion['successes']}/{criterion['n']} correct")
        if criterion["n"] > 0:
            lines.append(f"- Rate: {criterion['rate']:.4f}")
            lines.append(
                f"- 95% Wilson interval: {criterion['ci_low']:.4f} - {criterion['ci_high']:.4f}"
            )
        lines.append(f"- Threshold: {criterion['threshold']:.4f}")
        lines.append(f"- **Verdict: {criterion['verdict']}**")
        if "note" in criterion:
            lines.append(f"- Note: {criterion['note']}")
        lines.append("")

    # Add sample suggestions if any verdict is inconclusive
    suggestions = _get_sample_suggestions(result)
    if suggestions:
        lines.extend(_render_suggestions_markdown(suggestions))

    # Note
    lines.append("---")
    lines.append("")
    lines.append(f"*{result.note}*")

    return "\n".join(lines)
