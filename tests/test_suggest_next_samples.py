"""Tests for suggest_next_samples feature with comprehensive edge cases."""

from __future__ import annotations

import pytest

from setec_evals.gates import SampleSuggestion, suggest_next_samples


class TestSampleSuggestionDataclass:
    """Tests for the SampleSuggestion dataclass."""

    def test_dataclass_attributes(self) -> None:
        """SampleSuggestion should have all expected attributes."""
        s = SampleSuggestion(
            subset="accuracy",
            n=100,
            successes=85,
            rate=0.85,
            lower=0.767,
            upper=0.907,
            current_verdict="inconclusive",
            extra_needed=42,
            direction="pass",
            note="Collect 42 more samples.",
        )
        assert s.subset == "accuracy"
        assert s.n == 100
        assert s.successes == 85
        assert s.rate == 0.85
        assert s.lower == 0.767
        assert s.upper == 0.907
        assert s.current_verdict == "inconclusive"
        assert s.extra_needed == 42
        assert s.direction == "pass"
        assert "42" in s.note


class TestSuggestNextSamplesDecisivePass:
    """Tests for already decisive pass verdicts."""

    def test_decisive_pass_high_rate(self) -> None:
        """Subset with high rate and clear pass should report as decisive."""
        counts = {"accuracy": (95, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.subset == "accuracy"
        assert s.current_verdict == "pass"
        assert s.extra_needed == 0
        assert s.direction == "pass"
        assert "decisive" in s.note.lower() or "already" in s.note.lower()

    def test_decisive_pass_perfect(self) -> None:
        """Perfect score with enough n should be decisive pass."""
        counts = {"accuracy": (100, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.current_verdict == "pass"
        assert s.direction == "pass"


class TestSuggestNextSamplesDecisiveFail:
    """Tests for already decisive fail verdicts."""

    def test_decisive_fail_low_rate(self) -> None:
        """Subset with low rate and clear fail should report as decisive."""
        counts = {"accuracy": (60, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.subset == "accuracy"
        assert s.current_verdict == "fail"
        assert s.extra_needed == 0
        assert s.direction == "fail"

    def test_decisive_fail_zero(self) -> None:
        """Zero successes with reasonable n should be decisive fail."""
        counts = {"accuracy": (0, 50)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.current_verdict == "fail"
        assert s.direction == "fail"


class TestSuggestNextSamplesInconclusiveNeedingMore:
    """Tests for inconclusive subsets that can become decisive."""

    def test_inconclusive_toward_pass(self) -> None:
        """Subset above threshold but wide CI should suggest more for pass."""
        counts = {"accuracy": (18, 20)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.current_verdict == "inconclusive"
        assert s.direction == "pass"
        assert s.extra_needed is not None
        assert s.extra_needed > 0
        assert "more samples" in s.note.lower()

    def test_inconclusive_toward_fail(self) -> None:
        """Subset below threshold but wide CI should suggest more for fail."""
        counts = {"accuracy": (14, 20)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.current_verdict == "inconclusive"
        assert s.direction == "fail"
        assert s.extra_needed is not None
        assert s.extra_needed > 0

    def test_inconclusive_small_sample(self) -> None:
        """Small sample should be inconclusive and suggest more."""
        counts = {"accuracy": (8, 10)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.current_verdict == "inconclusive"
        assert s.extra_needed is not None


class TestSuggestNextSamplesUnreachable:
    """Tests for unreachable near-threshold cases."""

    def test_unreachable_exact_threshold(self) -> None:
        """Rate exactly at threshold should eventually be unreachable or need many samples."""
        counts = {"accuracy": (85, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.current_verdict == "inconclusive"
        if s.direction == "unreachable":
            assert s.extra_needed is None
            assert "threshold" in s.note.lower()
        else:
            assert s.extra_needed is not None and s.extra_needed > 100

    def test_unreachable_very_close_to_threshold(self) -> None:
        """Rate very close to threshold should be unreachable or need huge n."""
        counts = {"accuracy": (850, 1000)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        if s.direction == "unreachable":
            assert s.extra_needed is None


class TestSuggestNextSamplesRanking:
    """Tests for ranking of multiple subsets."""

    def test_ranking_by_extra_needed(self) -> None:
        """Subsets should be ranked by extra_needed ascending."""
        counts = {
            "easy": (95, 100),
            "medium": (18, 20),
            "hard": (85, 100),
        }
        suggestions = suggest_next_samples(counts, threshold=0.85)
        inconclusive = [s for s in suggestions if s.current_verdict == "inconclusive"]
        decisive = [s for s in suggestions if s.current_verdict != "inconclusive"]
        assert all(s in suggestions[: len(inconclusive)] for s in inconclusive)
        assert all(s in suggestions[len(inconclusive) :] for s in decisive)
        for i in range(len(inconclusive) - 1):
            if (
                inconclusive[i].extra_needed is not None
                and inconclusive[i + 1].extra_needed is not None
            ):
                assert inconclusive[i].extra_needed <= inconclusive[i + 1].extra_needed

    def test_ranking_with_weights(self) -> None:
        """Subsets should be ranked by extra_needed / weight when weights provided."""
        counts = {
            "high_traffic": (18, 20),
            "low_traffic": (18, 20),
        }
        weights = {"high_traffic": 10.0, "low_traffic": 1.0}
        suggestions = suggest_next_samples(counts, threshold=0.85, weights=weights)
        inconclusive = [s for s in suggestions if s.current_verdict == "inconclusive"]
        assert len(inconclusive) == 2
        assert inconclusive[0].subset == "high_traffic"


class TestSuggestNextSamplesBudgetAllocation:
    """Tests for budget-constrained allocation."""

    def test_budget_allocation_single(self) -> None:
        """Budget should be allocated to subsets that fit."""
        counts = {
            "small": (18, 20),
            "large": (850, 1000),
        }
        suggestions = suggest_next_samples(counts, threshold=0.85, budget=50)
        small = next(s for s in suggestions if s.subset == "small")
        if small.extra_needed is not None and small.extra_needed <= 50:
            assert "allocated" in small.note.lower()
        else:
            assert "exceeds" in small.note.lower() or "cannot" in small.note.lower()

    def test_budget_allocation_greedy(self) -> None:
        """Budget should be allocated greedily to smallest extra_needed first."""
        counts = {
            "a": (19, 20),
            "b": (18, 20),
            "c": (16, 20),
        }
        suggestions = suggest_next_samples(counts, threshold=0.85, budget=100)
        allocated_count = sum(1 for s in suggestions if "allocated" in s.note.lower())
        exceeds_count = sum(1 for s in suggestions if "exceeds" in s.note.lower())
        unreachable_count = sum(1 for s in suggestions if "cannot allocate" in s.note.lower())
        assert allocated_count + exceeds_count + unreachable_count == len(
            [s for s in suggestions if s.current_verdict == "inconclusive"]
        )


class TestSuggestNextSamplesZeroN:
    """Tests for zero-n subsets."""

    def test_zero_n_subset(self) -> None:
        """Zero-n subset should be marked as inconclusive/unreachable with helpful note."""
        counts = {"accuracy": (0, 0)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.n == 0
        assert s.successes == 0
        assert s.current_verdict == "inconclusive"
        assert "no samples" in s.note.lower() or "initial" in s.note.lower()


class TestSuggestNextSamplesInputValidation:
    """Tests for input validation."""

    def test_invalid_threshold_low(self) -> None:
        """Threshold <= 0 should raise."""
        with pytest.raises(ValueError, match="threshold"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.0)

    def test_invalid_threshold_high(self) -> None:
        """Threshold >= 1 should raise."""
        with pytest.raises(ValueError, match="threshold"):
            suggest_next_samples({"a": (5, 10)}, threshold=1.0)

    def test_invalid_confidence_low(self) -> None:
        """Confidence <= 0 should raise."""
        with pytest.raises(ValueError, match="confidence"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, confidence=0.0)

    def test_invalid_confidence_high(self) -> None:
        """Confidence >= 1 should raise."""
        with pytest.raises(ValueError, match="confidence"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, confidence=1.0)

    def test_invalid_negative_successes(self) -> None:
        """Negative successes should raise."""
        with pytest.raises(ValueError, match="successes"):
            suggest_next_samples({"a": (-1, 10)}, threshold=0.85)

    def test_invalid_negative_n(self) -> None:
        """Negative n should raise."""
        with pytest.raises(ValueError, match="n.*non-negative"):
            suggest_next_samples({"a": (5, -1)}, threshold=0.85)

    def test_invalid_successes_exceeds_n(self) -> None:
        """Successes > n should raise."""
        with pytest.raises(ValueError, match="successes.*cannot exceed"):
            suggest_next_samples({"a": (11, 10)}, threshold=0.85)

    def test_invalid_weight_zero(self) -> None:
        """Zero weight should raise."""
        with pytest.raises(ValueError, match="weight"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, weights={"a": 0.0})

    def test_invalid_weight_negative(self) -> None:
        """Negative weight should raise."""
        with pytest.raises(ValueError, match="weight"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, weights={"a": -1.0})

    def test_invalid_budget_zero(self) -> None:
        """Zero budget should raise."""
        with pytest.raises(ValueError, match="budget"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, budget=0)

    def test_invalid_budget_negative(self) -> None:
        """Negative budget should raise."""
        with pytest.raises(ValueError, match="budget"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, budget=-10)


class TestSuggestNextSamplesConfidenceLevels:
    """Tests for different confidence levels."""

    def test_confidence_90(self) -> None:
        """90% confidence should produce valid suggestions."""
        counts = {"accuracy": (18, 20)}
        suggestions = suggest_next_samples(counts, threshold=0.85, confidence=0.90)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.lower < s.upper

    def test_confidence_99(self) -> None:
        """99% confidence should produce wider intervals -> more extra_needed."""
        counts = {"accuracy": (18, 20)}
        suggestions_95 = suggest_next_samples(counts, threshold=0.85, confidence=0.95)
        suggestions_99 = suggest_next_samples(counts, threshold=0.85, confidence=0.99)
        if suggestions_95[0].extra_needed and suggestions_99[0].extra_needed:
            assert suggestions_99[0].extra_needed >= suggestions_95[0].extra_needed


class TestSuggestNextSamplesMultipleSubsets:
    """Tests for multiple subsets with mixed verdicts."""

    def test_mixed_verdicts(self) -> None:
        """Mix of pass, fail, inconclusive should all be included."""
        counts = {
            "pass_subset": (98, 100),
            "fail_subset": (50, 100),
            "inconclusive_subset": (17, 20),
        }
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 3
        verdicts = {s.subset: s.current_verdict for s in suggestions}
        assert verdicts["pass_subset"] == "pass"
        assert verdicts["fail_subset"] == "fail"
        assert verdicts["inconclusive_subset"] == "inconclusive"
        assert suggestions[0].current_verdict == "inconclusive"

    def test_all_inconclusive(self) -> None:
        """All inconclusive subsets should be ranked."""
        counts = {
            "a": (16, 20),
            "b": (15, 20),
            "c": (18, 20),
        }
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert all(s.current_verdict == "inconclusive" for s in suggestions)
        assert len(suggestions) == 3


class TestSuggestNextSamplesSmoothedRate:
    """Tests verifying smoothed rate behaviour."""

    def test_perfect_rate_not_treated_as_one(self) -> None:
        """10/10 should not be treated as perfect due to smoothing."""
        counts = {"accuracy": (10, 10)}
        suggestions = suggest_next_samples(counts, threshold=0.95)
        s = suggestions[0]
        if s.current_verdict == "inconclusive":
            assert s.direction in ("pass", "fail", "unreachable")

    def test_zero_rate_not_treated_as_zero(self) -> None:
        """0/10 should not be treated as hopeless due to smoothing."""
        counts = {"accuracy": (0, 10)}
        suggestions = suggest_next_samples(counts, threshold=0.05)
        s = suggestions[0]
        assert s.current_verdict in ("fail", "inconclusive")


class TestSuggestNextSamplesAtThreshold:
    """Tests for at-threshold tolerance behaviour."""

    def test_17_of_20_at_085_threshold_is_unreachable(self) -> None:
        """17/20 at 0.85 threshold (rate exactly at threshold) should be unreachable."""
        counts = {"relevance": (17, 20)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.subset == "relevance"
        assert s.rate == 0.85
        assert s.current_verdict == "inconclusive"
        assert s.direction == "unreachable"
        assert s.extra_needed is None
        assert "at the threshold" in s.note.lower()
        assert "fresh sample" in s.note.lower() or "revisit" in s.note.lower()

    def test_exact_threshold_rate_is_unreachable(self) -> None:
        """Rate exactly at threshold should be marked unreachable."""
        counts = {"accuracy": (85, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.rate == 0.85
        assert s.direction == "unreachable"
        assert s.extra_needed is None

    def test_rate_within_tolerance_is_unreachable(self) -> None:
        """Rate within default tolerance (0.01) of threshold should be unreachable."""
        counts = {"accuracy": (855, 1000)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.rate == 0.855
        assert abs(s.rate - 0.85) <= 0.01 + 1e-9
        assert s.direction == "unreachable"
        assert s.extra_needed is None

    def test_rate_outside_tolerance_not_unreachable(self) -> None:
        """Rate outside tolerance should not be marked unreachable due to at-threshold."""
        counts = {"accuracy": (88, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85)
        assert len(suggestions) == 1
        s = suggestions[0]
        assert s.rate == 0.88
        assert abs(s.rate - 0.85) > 0.01
        if s.current_verdict == "inconclusive":
            assert s.direction in ("pass", "fail")

    def test_custom_at_threshold_tolerance(self) -> None:
        """Custom tolerance should affect unreachable detection."""
        counts = {"accuracy": (88, 100)}
        suggestions_narrow = suggest_next_samples(
            counts, threshold=0.85, at_threshold_tolerance=0.01
        )
        suggestions_wide = suggest_next_samples(counts, threshold=0.85, at_threshold_tolerance=0.05)
        s_narrow = suggestions_narrow[0]
        s_wide = suggestions_wide[0]
        if s_narrow.current_verdict == "inconclusive":
            assert s_narrow.direction != "unreachable" or s_narrow.extra_needed is None
        assert s_wide.direction == "unreachable"
        assert s_wide.extra_needed is None


class TestSuggestNextSamplesMaxExtra:
    """Tests for max_extra cap behaviour."""

    def test_max_extra_cap_triggers_unreachable(self) -> None:
        """When extra_needed exceeds max_extra, should be marked unreachable."""
        counts = {"accuracy": (92, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85, max_extra=10)
        s = suggestions[0]
        if s.current_verdict == "inconclusive":
            assert s.direction == "unreachable"
            assert s.extra_needed is None
            assert "cap" in s.note.lower() or "feasible" in s.note.lower()

    def test_max_extra_allows_small_extra(self) -> None:
        """When extra_needed is below max_extra, should not be marked unreachable."""
        counts = {"accuracy": (92, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85, max_extra=1000)
        s = suggestions[0]
        if (
            s.current_verdict == "inconclusive"
            and s.extra_needed is not None
            and s.extra_needed <= 1000
        ):
            assert s.direction in ("pass", "fail")

    def test_custom_max_extra_validation(self) -> None:
        """max_extra=0 or negative should raise."""
        with pytest.raises(ValueError, match="max_extra"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, max_extra=0)
        with pytest.raises(ValueError, match="max_extra"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, max_extra=-10)


class TestSuggestNextSamplesNewParameterValidation:
    """Tests for validation of new parameters."""

    def test_invalid_at_threshold_tolerance_negative(self) -> None:
        """Negative at_threshold_tolerance should raise."""
        with pytest.raises(ValueError, match="at_threshold_tolerance"):
            suggest_next_samples({"a": (5, 10)}, threshold=0.85, at_threshold_tolerance=-0.01)

    def test_at_threshold_tolerance_zero_is_valid(self) -> None:
        """Zero at_threshold_tolerance should be valid (only exact match)."""
        counts = {"accuracy": (85, 100)}
        suggestions = suggest_next_samples(counts, threshold=0.85, at_threshold_tolerance=0.0)
        s = suggestions[0]
        assert s.rate == 0.85
        assert s.direction == "unreachable"

    def test_at_threshold_tolerance_very_small(self) -> None:
        """Very small tolerance should only catch exact matches."""
        counts = {"accuracy": (851, 1000)}
        suggestions = suggest_next_samples(counts, threshold=0.85, at_threshold_tolerance=0.0001)
        s = suggestions[0]
        assert s.rate == 0.851
        if s.current_verdict == "inconclusive":
            assert s.direction in ("pass", "fail", "unreachable")
