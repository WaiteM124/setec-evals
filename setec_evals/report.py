"""Text and Markdown report generation for acceptance results."""

from __future__ import annotations

from setec_evals.exposure import exposure_caveat
from setec_evals.gates import AcceptanceResult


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

    lines.append(f"Note: {result.note}")
    return "\n".join(lines)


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

    # Note
    lines.append("---")
    lines.append("")
    lines.append(f"*{result.note}*")

    return "\n".join(lines)
