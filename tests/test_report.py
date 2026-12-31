"""Tests for report rendering."""

from __future__ import annotations

from setec_evals.gates import AcceptanceResult
from setec_evals.report import render_markdown_report, render_text_report


class TestRenderTextReport:
    """Tests for plain text report rendering."""

    def test_basic_structure(self) -> None:
        """Report should have overall verdict and criterion details."""
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[
                {
                    "id": "accuracy",
                    "metric": "accuracy",
                    "rate": 0.95,
                    "successes": 95,
                    "n": 100,
                    "ci_low": 0.90,
                    "ci_high": 0.98,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "hard_gate": False,
                    "verdict": "pass",
                }
            ],
            note="Test note",
        )
        text = render_text_report(result)
        assert "PASS" in text
        assert "accuracy" in text
        assert "0.9500" in text
        assert "95/100" in text
        assert "0.9000 - 0.9800" in text
        assert "statistical gate" in text

    def test_hard_gate_label(self) -> None:
        """Hard gate should be labelled."""
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[
                {
                    "id": "exact",
                    "metric": "exact_match",
                    "rate": 1.0,
                    "successes": 100,
                    "n": 100,
                    "ci_low": 0.97,
                    "ci_high": 1.0,
                    "threshold": 1.0,
                    "minimum_n": 50,
                    "hard_gate": True,
                    "verdict": "pass",
                }
            ],
            note="Test note",
        )
        text = render_text_report(result)
        assert "hard gate" in text

    def test_all_verdicts(self) -> None:
        """All verdict types should render correctly."""
        result = AcceptanceResult(
            overall="fail",
            criteria_results=[
                {
                    "id": "passed",
                    "metric": "passed",
                    "rate": 0.95,
                    "successes": 95,
                    "n": 100,
                    "ci_low": 0.90,
                    "ci_high": 0.98,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "verdict": "pass",
                },
                {
                    "id": "failed",
                    "metric": "failed",
                    "rate": 0.80,
                    "successes": 80,
                    "n": 100,
                    "ci_low": 0.72,
                    "ci_high": 0.86,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "verdict": "fail",
                },
                {
                    "id": "unclear",
                    "metric": "unclear",
                    "rate": 0.90,
                    "successes": 9,
                    "n": 10,
                    "ci_low": 0.60,
                    "ci_high": 0.98,
                    "threshold": 0.85,
                    "minimum_n": 5,
                    "verdict": "inconclusive",
                },
            ],
            note="Test note",
        )
        text = render_text_report(result)
        assert "[PASS]" in text
        assert "[FAIL]" in text
        assert "[????]" in text


class TestRenderMarkdownReport:
    """Tests for Markdown report rendering."""

    def test_markdown_structure(self) -> None:
        """Report should have proper Markdown structure."""
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[
                {
                    "id": "accuracy",
                    "metric": "accuracy",
                    "rate": 0.95,
                    "successes": 95,
                    "n": 100,
                    "ci_low": 0.90,
                    "ci_high": 0.98,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "hard_gate": False,
                    "verdict": "pass",
                }
            ],
            note="Test note",
        )
        md = render_markdown_report(result)
        # Should have headers
        assert "##" in md
        # Should have table
        assert "|" in md
        # Should have emoji
        assert "✅" in md
        # Should have code formatting for metric
        assert "`accuracy`" in md

    def test_all_verdict_emojis(self) -> None:
        """All verdict types should have appropriate emoji."""
        result = AcceptanceResult(
            overall="fail",
            criteria_results=[
                {
                    "id": "passed",
                    "metric": "passed",
                    "rate": 0.95,
                    "successes": 95,
                    "n": 100,
                    "ci_low": 0.90,
                    "ci_high": 0.98,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "verdict": "pass",
                },
                {
                    "id": "failed",
                    "metric": "failed",
                    "rate": 0.80,
                    "successes": 80,
                    "n": 100,
                    "ci_low": 0.72,
                    "ci_high": 0.86,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "verdict": "fail",
                },
                {
                    "id": "unclear",
                    "metric": "unclear",
                    "rate": 0.90,
                    "successes": 9,
                    "n": 10,
                    "ci_low": 0.60,
                    "ci_high": 0.98,
                    "threshold": 0.85,
                    "minimum_n": 5,
                    "verdict": "inconclusive",
                },
            ],
            note="Test note",
        )
        md = render_markdown_report(result)
        assert "✅" in md  # pass
        assert "❌" in md  # fail
        assert "⚠️" in md  # inconclusive

    def test_zero_n_handling(self) -> None:
        """Criteria with n=0 should show N/A."""
        result = AcceptanceResult(
            overall="inconclusive",
            criteria_results=[
                {
                    "id": "empty",
                    "metric": "empty",
                    "rate": 0.0,
                    "successes": 0,
                    "n": 0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "threshold": 0.90,
                    "minimum_n": 1,
                    "verdict": "inconclusive",
                    "note": "no cases have this metric",
                }
            ],
            note="Test note",
        )
        md = render_markdown_report(result)
        assert "N/A" in md
