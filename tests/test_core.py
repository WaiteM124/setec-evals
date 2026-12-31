"""Tests for core statistical functions with known-value verification."""

from __future__ import annotations

import pytest

from setec_evals.core import (
    DEFAULT_ALPHA,
    VERDICT_BETTER,
    VERDICT_INDISTINGUISHABLE,
    VERDICT_WORSE,
    Z_95,
    compare_metric,
    interval_spans_threshold,
    mcnemar_exact_p,
    minimum_sample_size,
    minimum_sample_size_for_gate,
    paired_counts,
    paired_verdict,
    proportion_summary,
    sample_size_table,
    wilson_interval,
)


class TestWilsonInterval:
    """Known-value tests for Wilson score intervals."""

    def test_wilson_81_263(self) -> None:
        """Wilson 81/263 -> 0.2553-0.3662 (from requirement)."""
        low, high = wilson_interval(81, 263)
        assert abs(low - 0.2553) < 0.0001, f"expected low ~0.2553, got {low}"
        assert abs(high - 0.3662) < 0.0001, f"expected high ~0.3662, got {high}"

    def test_wilson_10_10(self) -> None:
        """Wilson 10/10 -> 0.7225-1.0 (from requirement)."""
        low, high = wilson_interval(10, 10)
        assert abs(low - 0.7225) < 0.0001, f"expected low ~0.7225, got {low}"
        assert high == 1.0, f"expected high 1.0, got {high}"

    def test_wilson_45_50(self) -> None:
        """Wilson 45/50 -> about 0.785-0.957 (from requirement)."""
        low, high = wilson_interval(45, 50)
        assert 0.78 < low < 0.80, f"expected low ~0.785, got {low}"
        assert 0.95 < high < 0.96, f"expected high ~0.957, got {high}"

    def test_wilson_zero_successes(self) -> None:
        """Zero successes should have low=0.0."""
        low, high = wilson_interval(0, 100)
        assert low == 0.0
        assert 0 < high < 0.1

    def test_wilson_all_successes(self) -> None:
        """All successes should have high=1.0."""
        low, high = wilson_interval(100, 100)
        assert 0.9 < low < 1.0
        assert high == 1.0

    def test_wilson_invalid_n(self) -> None:
        """n <= 0 should raise."""
        with pytest.raises(ValueError, match="n must be positive"):
            wilson_interval(5, 0)
        with pytest.raises(ValueError, match="n must be positive"):
            wilson_interval(5, -1)

    def test_wilson_invalid_successes(self) -> None:
        """successes outside [0, n] should raise."""
        with pytest.raises(ValueError, match="successes must be between"):
            wilson_interval(-1, 10)
        with pytest.raises(ValueError, match="successes must be between"):
            wilson_interval(11, 10)


class TestProportionSummary:
    """Tests for proportion_summary helper."""

    def test_summary_structure(self) -> None:
        """Should return dict with expected keys."""
        result = proportion_summary(80, 100)
        assert set(result.keys()) == {"successes", "n", "rate", "ci_low", "ci_high", "level"}
        assert result["successes"] == 80
        assert result["n"] == 100
        assert result["rate"] == 0.8
        assert result["level"] == 0.95


class TestIntervalSpansThreshold:
    """Tests for interval_spans_threshold."""

    def test_threshold_inside(self) -> None:
        """Threshold inside interval returns True."""
        assert interval_spans_threshold(0.7, 0.9, 0.8) is True

    def test_threshold_at_low(self) -> None:
        """Threshold at lower bound returns True."""
        assert interval_spans_threshold(0.8, 0.9, 0.8) is True

    def test_threshold_at_high(self) -> None:
        """Threshold at upper bound returns True."""
        assert interval_spans_threshold(0.7, 0.8, 0.8) is True

    def test_threshold_below(self) -> None:
        """Threshold below interval returns False."""
        assert interval_spans_threshold(0.7, 0.9, 0.5) is False

    def test_threshold_above(self) -> None:
        """Threshold above interval returns False."""
        assert interval_spans_threshold(0.7, 0.9, 0.95) is False


class TestMcNemarExact:
    """Known-value tests for exact McNemar test."""

    def test_mcnemar_5_0(self) -> None:
        """McNemar 5/0 -> p=0.0625 (from requirement)."""
        p = mcnemar_exact_p(5, 0)
        assert abs(p - 0.0625) < 0.0001, f"expected 0.0625, got {p}"

    def test_mcnemar_6_0(self) -> None:
        """McNemar 6/0 -> p=0.03125 (from requirement)."""
        p = mcnemar_exact_p(6, 0)
        assert abs(p - 0.03125) < 0.0001, f"expected 0.03125, got {p}"

    def test_mcnemar_8_2(self) -> None:
        """McNemar 8/2 -> p=0.109375 (from requirement)."""
        p = mcnemar_exact_p(8, 2)
        assert abs(p - 0.109375) < 0.0001, f"expected 0.109375, got {p}"

    def test_mcnemar_no_discordant(self) -> None:
        """No discordant pairs returns p=1.0."""
        assert mcnemar_exact_p(0, 0) == 1.0

    def test_mcnemar_symmetric(self) -> None:
        """Test should be symmetric in fixed/broken."""
        assert mcnemar_exact_p(5, 3) == mcnemar_exact_p(3, 5)

    def test_mcnemar_negative_raises(self) -> None:
        """Negative counts should raise."""
        with pytest.raises(ValueError, match="non-negative"):
            mcnemar_exact_p(-1, 0)
        with pytest.raises(ValueError, match="non-negative"):
            mcnemar_exact_p(0, -1)


class TestPairedVerdict:
    """Tests for paired_verdict function."""

    def test_better_verdict(self) -> None:
        """More fixed than broken, significant -> better."""
        # 6 fixed, 0 broken -> p=0.03125 < 0.05
        assert paired_verdict(6, 0) == VERDICT_BETTER

    def test_worse_verdict(self) -> None:
        """More broken than fixed, significant -> worse."""
        assert paired_verdict(0, 6) == VERDICT_WORSE

    def test_indistinguishable_not_significant(self) -> None:
        """Not significant -> indistinguishable."""
        # 5 fixed, 0 broken -> p=0.0625 >= 0.05
        assert paired_verdict(5, 0) == VERDICT_INDISTINGUISHABLE

    def test_indistinguishable_equal(self) -> None:
        """Equal counts -> indistinguishable."""
        assert paired_verdict(10, 10) == VERDICT_INDISTINGUISHABLE

    def test_custom_alpha(self) -> None:
        """Custom alpha changes threshold."""
        # 5/0 is p=0.0625, so with alpha=0.1 it's significant
        assert paired_verdict(5, 0, alpha=0.1) == VERDICT_BETTER


class TestPairedCounts:
    """Tests for paired_counts function."""

    def test_all_categories(self) -> None:
        """Test counting all four categories."""
        first = [True, True, False, False]
        second = [True, False, True, False]
        counts = paired_counts(first, second)
        assert counts["both_right"] == 1
        assert counts["broken"] == 1
        assert counts["fixed"] == 1
        assert counts["both_wrong"] == 1

    def test_mismatched_length_raises(self) -> None:
        """Different length lists should raise."""
        with pytest.raises(ValueError, match="same number"):
            paired_counts([True, True], [True])


class TestCompareMetric:
    """Tests for compare_metric function."""

    def test_compare_metric_structure(self) -> None:
        """Should return dict with expected keys."""
        first = [True, True, False, False, True]
        second = [True, False, True, True, True]
        result = compare_metric(first, second)
        expected_keys = {
            "fixed",
            "broken",
            "both_right",
            "both_wrong",
            "n",
            "p_value",
            "alpha",
            "verdict",
        }
        assert set(result.keys()) == expected_keys
        assert result["n"] == 5
        assert result["alpha"] == DEFAULT_ALPHA


class TestMinimumSampleSize:
    """Known-value tests for sample size planning."""

    def test_sample_size_5_points(self) -> None:
        """Sample size at p=0.9 for ±5 points -> 139 (from requirement)."""
        n = minimum_sample_size(0.05, p=0.9)
        assert n == 139, f"expected 139, got {n}"

    def test_sample_size_3_points(self) -> None:
        """Sample size at p=0.9 for ±3 points -> 385 (from requirement)."""
        n = minimum_sample_size(0.03, p=0.9)
        assert n == 385, f"expected 385, got {n}"

    def test_sample_size_2_points(self) -> None:
        """Sample size at p=0.9 for ±2 points -> 865 (from requirement)."""
        n = minimum_sample_size(0.02, p=0.9)
        assert n == 865, f"expected 865, got {n}"

    def test_invalid_margin(self) -> None:
        """Margin outside (0, 1) should raise."""
        with pytest.raises(ValueError, match="margin"):
            minimum_sample_size(0)
        with pytest.raises(ValueError, match="margin"):
            minimum_sample_size(1.0)
        with pytest.raises(ValueError, match="margin"):
            minimum_sample_size(-0.1)

    def test_invalid_p(self) -> None:
        """p outside (0, 1) should raise."""
        with pytest.raises(ValueError, match="p must be"):
            minimum_sample_size(0.05, p=0)
        with pytest.raises(ValueError, match="p must be"):
            minimum_sample_size(0.05, p=1.0)


class TestMinimumSampleSizeForGate:
    """Tests for sample size planning for gates."""

    def test_gate_planning(self) -> None:
        """Should return reasonable sample size for gate clearance."""
        n = minimum_sample_size_for_gate(0.85, 0.92)
        # With 7% margin and 92% expected accuracy:
        # n = z² × p × (1-p) / (p - threshold)²
        # n = 3.84 × 0.92 × 0.08 / 0.0049 ≈ 58
        assert 50 < n < 70

    def test_expected_at_threshold_raises(self) -> None:
        """Expected accuracy at or below threshold should raise."""
        with pytest.raises(ValueError, match="must exceed threshold"):
            minimum_sample_size_for_gate(0.9, 0.9)
        with pytest.raises(ValueError, match="must exceed threshold"):
            minimum_sample_size_for_gate(0.9, 0.85)

    def test_invalid_threshold(self) -> None:
        """Invalid threshold should raise."""
        with pytest.raises(ValueError, match="threshold"):
            minimum_sample_size_for_gate(0, 0.9)
        with pytest.raises(ValueError, match="threshold"):
            minimum_sample_size_for_gate(1.0, 0.95)


class TestSampleSizeTable:
    """Tests for sample_size_table function."""

    def test_default_table(self) -> None:
        """Default table should have correct values."""
        table = sample_size_table()
        assert len(table) == 3
        margins = [row["margin"] for row in table]
        assert margins == [0.05, 0.03, 0.02]
        # Check known values
        assert table[0]["n"] == 139
        assert table[1]["n"] == 385
        assert table[2]["n"] == 865

    def test_custom_margins(self) -> None:
        """Custom margins should work."""
        table = sample_size_table(margins=(0.1, 0.05))
        assert len(table) == 2
        assert table[0]["margin"] == 0.1
        assert table[1]["margin"] == 0.05


class TestConstants:
    """Tests for module constants."""

    def test_z_95(self) -> None:
        """Z_95 should be approximately 1.96."""
        assert abs(Z_95 - 1.96) < 0.01

    def test_default_alpha(self) -> None:
        """DEFAULT_ALPHA should be 0.05."""
        assert DEFAULT_ALPHA == 0.05
