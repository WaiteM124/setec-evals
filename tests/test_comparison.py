"""Tests for run comparison functionality."""

from __future__ import annotations

import pytest

from setec_evals.comparison import compare_runs
from setec_evals.gates import CaseResult


class TestCompareRuns:
    """Tests for compare_runs function."""

    def test_identical_runs(self) -> None:
        """Identical runs should show no difference."""
        cases = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        result = compare_runs(cases, cases)
        assert result["n_shared"] == 10
        assert result["metrics"]["accuracy"]["fixed"] == 0
        assert result["metrics"]["accuracy"]["broken"] == 0
        assert result["metrics"]["accuracy"]["both_right"] == 10
        assert result["metrics"]["accuracy"]["verdict"] == "not distinguishable at this sample size"

    def test_run_b_better(self) -> None:
        """Run B fixing errors should show better verdict."""
        run_a = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": i >= 6}) for i in range(10)]
        run_b = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        result = compare_runs(run_a, run_b)
        # 6 cases were wrong in A, right in B -> fixed=6
        assert result["metrics"]["accuracy"]["fixed"] == 6
        assert result["metrics"]["accuracy"]["broken"] == 0
        assert result["metrics"]["accuracy"]["verdict"] == "better"

    def test_run_b_worse(self) -> None:
        """Run B breaking things should show worse verdict."""
        run_a = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        run_b = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": i >= 6}) for i in range(10)]
        result = compare_runs(run_a, run_b)
        # 6 cases were right in A, wrong in B -> broken=6
        assert result["metrics"]["accuracy"]["fixed"] == 0
        assert result["metrics"]["accuracy"]["broken"] == 6
        assert result["metrics"]["accuracy"]["verdict"] == "worse"

    def test_partial_overlap(self) -> None:
        """Runs with partial case overlap should report exclusions."""
        run_a = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        run_b = [
            CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True})
            for i in range(5, 15)  # Cases 5-14
        ]
        result = compare_runs(run_a, run_b)
        assert result["n_shared"] == 5  # Cases 5-9
        assert result["n_excluded_from_a"] == 5  # Cases 10-14 (only in B)
        assert result["n_excluded_from_b"] == 5  # Cases 0-4 (only in A)

    def test_no_shared_cases_raises(self) -> None:
        """Runs with no shared cases should raise."""
        run_a = [CaseResult(case_id=f"a_{i}", outcomes={"accuracy": True}) for i in range(5)]
        run_b = [CaseResult(case_id=f"b_{i}", outcomes={"accuracy": True}) for i in range(5)]
        with pytest.raises(ValueError, match="runs share no cases"):
            compare_runs(run_a, run_b)

    def test_duplicate_ids_in_run_a_raises(self) -> None:
        """Duplicate IDs in run_a should raise."""
        run_a = [
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
        ]
        run_b = [
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
        ]
        with pytest.raises(ValueError, match="run_a contains duplicate"):
            compare_runs(run_a, run_b)

    def test_duplicate_ids_in_run_b_raises(self) -> None:
        """Duplicate IDs in run_b should raise."""
        run_a = [
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
        ]
        run_b = [
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
            CaseResult(case_id="same_id", outcomes={"accuracy": True}),
        ]
        with pytest.raises(ValueError, match="run_b contains duplicate"):
            compare_runs(run_a, run_b)

    def test_multiple_metrics(self) -> None:
        """Should compare all metrics."""
        run_a = [
            CaseResult(case_id=f"case_{i}", outcomes={"metric1": True, "metric2": i < 5})
            for i in range(10)
        ]
        run_b = [
            CaseResult(case_id=f"case_{i}", outcomes={"metric1": True, "metric2": True})
            for i in range(10)
        ]
        result = compare_runs(run_a, run_b)
        assert "metric1" in result["metrics"]
        assert "metric2" in result["metrics"]
        assert result["metrics"]["metric1"]["verdict"] == "not distinguishable at this sample size"
        assert result["metrics"]["metric2"]["fixed"] == 5

    def test_explicit_metrics_list(self) -> None:
        """Should only compare specified metrics."""
        run_a = [
            CaseResult(case_id=f"case_{i}", outcomes={"metric1": True, "metric2": True})
            for i in range(10)
        ]
        run_b = [
            CaseResult(case_id=f"case_{i}", outcomes={"metric1": True, "metric2": True})
            for i in range(10)
        ]
        result = compare_runs(run_a, run_b, metrics=["metric1"])
        assert "metric1" in result["metrics"]
        assert "metric2" not in result["metrics"]

    def test_missing_metric_in_paired_cases(self) -> None:
        """Metric missing from all shared cases should report n=0."""
        run_a = [CaseResult(case_id=f"case_{i}", outcomes={"metric1": True}) for i in range(10)]
        run_b = [CaseResult(case_id=f"case_{i}", outcomes={"metric1": True}) for i in range(10)]
        result = compare_runs(run_a, run_b, metrics=["metric1", "metric2"])
        assert result["metrics"]["metric2"]["n"] == 0
        assert "absent" in result["metrics"]["metric2"]["note"]

    def test_custom_alpha(self) -> None:
        """Custom alpha should be used."""
        run_a = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": i >= 5}) for i in range(10)]
        run_b = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        # 5 fixed, 0 broken -> p=0.0625
        result_005 = compare_runs(run_a, run_b, alpha=0.05)
        result_010 = compare_runs(run_a, run_b, alpha=0.10)
        # At alpha=0.05, 0.0625 is not significant
        assert (
            result_005["metrics"]["accuracy"]["verdict"]
            == "not distinguishable at this sample size"
        )
        # At alpha=0.10, 0.0625 is significant
        assert result_010["metrics"]["accuracy"]["verdict"] == "better"
