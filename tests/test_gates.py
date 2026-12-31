"""Tests for acceptance gates with edge cases and fixes."""

from __future__ import annotations

import pytest

from setec_evals.gates import (
    AcceptanceResult,
    CaseResult,
    Criterion,
    GateConfig,
    evaluate_acceptance,
    judge_criterion,
)


class TestCriterion:
    """Tests for Criterion dataclass validation."""

    def test_valid_criterion(self) -> None:
        """Valid criterion should be created."""
        c = Criterion(id="test", metric="accuracy", threshold=0.9, minimum_n=10)
        assert c.id == "test"
        assert c.threshold == 0.9

    def test_threshold_1_statistical_gate_raises(self) -> None:
        """Statistical gate with threshold=1.0 must be rejected (from requirement)."""
        with pytest.raises(ValueError) as exc_info:
            Criterion(id="test", metric="accuracy", threshold=1.0, hard_gate=False)
        assert "threshold=1.0 can never pass" in str(exc_info.value)
        assert "Wilson interval" in str(exc_info.value)

    def test_threshold_1_hard_gate_allowed(self) -> None:
        """Hard gate with threshold=1.0 is allowed."""
        c = Criterion(id="test", metric="accuracy", threshold=1.0, hard_gate=True)
        assert c.threshold == 1.0
        assert c.hard_gate is True

    def test_invalid_threshold_range(self) -> None:
        """Threshold outside [0, 1] should raise."""
        with pytest.raises(ValueError, match="threshold must be between"):
            Criterion(id="test", metric="accuracy", threshold=1.1)
        with pytest.raises(ValueError, match="threshold must be between"):
            Criterion(id="test", metric="accuracy", threshold=-0.1)

    def test_invalid_minimum_n(self) -> None:
        """minimum_n < 1 should raise."""
        with pytest.raises(ValueError, match="minimum_n must be at least 1"):
            Criterion(id="test", metric="accuracy", threshold=0.9, minimum_n=0)


class TestGateConfig:
    """Tests for GateConfig validation."""

    def test_empty_criteria_raises(self) -> None:
        """Empty criteria list must not pass (from requirement)."""
        with pytest.raises(ValueError, match="criteria list must not be empty"):
            GateConfig(criteria=[])

    def test_valid_config(self) -> None:
        """Valid config should be created."""
        config = GateConfig(
            criteria=[Criterion(id="test", metric="accuracy", threshold=0.9)],
            stop_rule="Stop on failure",
        )
        assert len(config.criteria) == 1


class TestJudgeCriterion:
    """Tests for judge_criterion function."""

    def test_statistical_pass(self) -> None:
        """Statistical gate passes when CI lower bound >= threshold."""
        verdict = judge_criterion(
            rate=0.95,
            n=100,
            ci_low=0.90,
            ci_high=0.98,
            threshold=0.85,
            minimum_n=50,
            hard_gate=False,
        )
        assert verdict == "pass"

    def test_statistical_fail(self) -> None:
        """Statistical gate fails when rate < threshold and CI doesn't span."""
        verdict = judge_criterion(
            rate=0.80,
            n=100,
            ci_low=0.72,
            ci_high=0.86,
            threshold=0.90,
            minimum_n=50,
            hard_gate=False,
        )
        assert verdict == "fail"

    def test_statistical_inconclusive_ci_spans(self) -> None:
        """Statistical gate inconclusive when CI spans threshold."""
        verdict = judge_criterion(
            rate=0.90,
            n=20,
            ci_low=0.70,
            ci_high=0.97,
            threshold=0.85,
            minimum_n=10,
            hard_gate=False,
        )
        assert verdict == "inconclusive"

    def test_statistical_inconclusive_low_n(self) -> None:
        """Statistical gate inconclusive when n < minimum_n."""
        verdict = judge_criterion(
            rate=0.95,
            n=10,
            ci_low=0.90,
            ci_high=0.98,
            threshold=0.85,
            minimum_n=50,
            hard_gate=False,
        )
        assert verdict == "inconclusive"

    def test_hard_gate_pass(self) -> None:
        """Hard gate passes when rate >= threshold and n >= minimum_n."""
        verdict = judge_criterion(
            rate=0.90,
            n=100,
            ci_low=0.85,
            ci_high=0.95,
            threshold=0.90,
            minimum_n=50,
            hard_gate=True,
        )
        assert verdict == "pass"

    def test_hard_gate_fail(self) -> None:
        """Hard gate fails when rate < threshold."""
        verdict = judge_criterion(
            rate=0.89,
            n=100,
            ci_low=0.85,
            ci_high=0.95,
            threshold=0.90,
            minimum_n=50,
            hard_gate=True,
        )
        assert verdict == "fail"

    def test_hard_gate_n_zero_fails(self) -> None:
        """Hard gate with n=0 must fail, not pass (from requirement)."""
        verdict = judge_criterion(
            rate=0.0,
            n=0,
            ci_low=0.0,
            ci_high=0.0,
            threshold=0.90,
            minimum_n=1,
            hard_gate=True,
        )
        assert verdict == "fail"

    def test_statistical_gate_n_zero_inconclusive(self) -> None:
        """Statistical gate with n=0 is inconclusive."""
        verdict = judge_criterion(
            rate=0.0,
            n=0,
            ci_low=0.0,
            ci_high=0.0,
            threshold=0.90,
            minimum_n=1,
            hard_gate=False,
        )
        assert verdict == "inconclusive"


class TestEvaluateAcceptance:
    """Tests for evaluate_acceptance function."""

    def test_all_pass(self) -> None:
        """All criteria passing -> overall pass."""
        cases = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(100)]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.95, minimum_n=50)]
        )
        result = evaluate_acceptance(cases, config)
        assert result.overall == "pass"

    def test_one_fails(self) -> None:
        """One criterion failing -> overall fail."""
        cases = [
            CaseResult(case_id=f"case_{i}", outcomes={"accuracy": i < 80, "other": True})
            for i in range(100)
        ]
        config = GateConfig(
            criteria=[
                Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50),
                Criterion(id="other", metric="other", threshold=0.90, minimum_n=50),
            ]
        )
        result = evaluate_acceptance(cases, config)
        assert result.overall == "fail"
        # Find accuracy criterion
        acc_result = next(c for c in result.criteria_results if c["id"] == "acc")
        assert acc_result["verdict"] == "fail"

    def test_inconclusive(self) -> None:
        """Low n -> inconclusive."""
        cases = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50)]
        )
        result = evaluate_acceptance(cases, config)
        assert result.overall == "inconclusive"

    def test_duplicate_case_ids_raise(self) -> None:
        """Duplicate case IDs must raise (from requirement)."""
        cases = [
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
        ]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=1)]
        )
        with pytest.raises(ValueError, match="duplicate case IDs"):
            evaluate_acceptance(cases, config)

    def test_missing_metric(self) -> None:
        """Metric not in any case -> fail for hard gate, inconclusive otherwise."""
        cases = [CaseResult(case_id=f"case_{i}", outcomes={"other": True}) for i in range(10)]
        # Statistical gate
        config_stat = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=1)]
        )
        result_stat = evaluate_acceptance(cases, config_stat)
        acc_result_stat = next(c for c in result_stat.criteria_results if c["id"] == "acc")
        assert acc_result_stat["verdict"] == "inconclusive"

        # Hard gate
        config_hard = GateConfig(
            criteria=[
                Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=1, hard_gate=True)
            ]
        )
        result_hard = evaluate_acceptance(cases, config_hard)
        acc_result_hard = next(c for c in result_hard.criteria_results if c["id"] == "acc")
        assert acc_result_hard["verdict"] == "fail"

    def test_subset_metrics(self) -> None:
        """Metrics that don't appear on all cases use their own n."""
        cases = [
            CaseResult(case_id="case_0", outcomes={"common": True, "rare": True}),
            CaseResult(case_id="case_1", outcomes={"common": True, "rare": True}),
            CaseResult(case_id="case_2", outcomes={"common": True}),  # No "rare"
            CaseResult(case_id="case_3", outcomes={"common": True}),
        ]
        config = GateConfig(
            criteria=[
                Criterion(id="common", metric="common", threshold=0.90, minimum_n=1),
                Criterion(id="rare", metric="rare", threshold=0.90, minimum_n=1),
            ]
        )
        result = evaluate_acceptance(cases, config)
        common_result = next(c for c in result.criteria_results if c["id"] == "common")
        rare_result = next(c for c in result.criteria_results if c["id"] == "rare")
        assert common_result["n"] == 4
        assert rare_result["n"] == 2

    def test_case_with_tags(self) -> None:
        """Cases can have tags for filtering."""
        # Use 100 cases to get a clear pass with 95% CI above threshold
        cases = [
            CaseResult(
                case_id=f"case_{i}",
                outcomes={"accuracy": True},
                tags=["edge"] if i < 10 else ["normal"],
            )
            for i in range(100)
        ]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50)]
        )
        result = evaluate_acceptance(cases, config)
        assert result.overall == "pass"
        # Verify tags are preserved on cases
        assert cases[0].tags == ["edge"]
        assert cases[50].tags == ["normal"]


class TestAcceptanceResult:
    """Tests for AcceptanceResult dataclass."""

    def test_result_attributes(self) -> None:
        """Result should have expected attributes."""
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[{"id": "test", "verdict": "pass"}],
            note="Test note",
        )
        assert result.overall == "pass"
        assert len(result.criteria_results) == 1
        assert result.note == "Test note"
