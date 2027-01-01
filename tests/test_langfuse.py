"""Tests for Langfuse integration (mocked, no actual Langfuse required)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from setec_evals.gates import AcceptanceResult, CaseResult

# Check if langfuse is available
try:
    import langfuse  # noqa: F401

    HAS_LANGFUSE = True
except ImportError:
    HAS_LANGFUSE = False


class TestLangfuseImport:
    """Tests for Langfuse import checking."""

    def test_import_error_when_missing(self) -> None:
        """Should raise ImportError with helpful message when langfuse not installed."""
        from setec_evals.langfuse import _check_langfuse_available

        # This will either pass (if langfuse is installed) or raise ImportError
        try:
            _check_langfuse_available()
        except ImportError as e:
            assert "setec-evals[langfuse]" in str(e)


@pytest.mark.skipif(not HAS_LANGFUSE, reason="langfuse not installed")
class TestPublishAcceptanceScores:
    """Tests for publish_acceptance_scores with mocked client."""

    def test_requires_id(self) -> None:
        """Should require either dataset_run_id or trace_id."""
        from setec_evals.langfuse import publish_acceptance_scores

        mock_client = MagicMock()
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[],
            note="Test",
        )

        with pytest.raises(ValueError, match="either dataset_run_id or trace_id"):
            publish_acceptance_scores(mock_client, result)

    def test_creates_scores_for_criteria(self) -> None:
        """Should create score for each criterion plus overall."""
        from setec_evals.langfuse import publish_acceptance_scores

        mock_client = MagicMock()
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[
                {
                    "id": "accuracy",
                    "metric": "accuracy",
                    "rate": 0.95,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "n": 100,
                    "ci_low": 0.90,
                    "ci_high": 0.98,
                    "verdict": "pass",
                },
                {
                    "id": "precision",
                    "metric": "precision",
                    "rate": 0.92,
                    "threshold": 0.85,
                    "minimum_n": 50,
                    "n": 100,
                    "ci_low": 0.86,
                    "ci_high": 0.96,
                    "verdict": "pass",
                },
            ],
            note="Test",
        )

        publish_acceptance_scores(mock_client, result, trace_id="test-trace")

        # 2 criteria + 1 overall = 3 scores
        assert mock_client.create_score.call_count == 3

    def test_overall_score_values(self) -> None:
        """Overall score should map verdicts to numeric values."""
        from setec_evals.langfuse import publish_acceptance_scores

        for overall, expected_value in [("pass", 1.0), ("fail", 0.0), ("inconclusive", 0.5)]:
            mock_client = MagicMock()
            result = AcceptanceResult(
                overall=overall,  # type: ignore[arg-type]
                criteria_results=[],
                note="Test",
            )

            publish_acceptance_scores(mock_client, result, trace_id="test-trace")

            # Find the overall score call
            overall_call = mock_client.create_score.call_args
            assert overall_call.kwargs["value"] == expected_value


@pytest.mark.skipif(not HAS_LANGFUSE, reason="langfuse not installed")
class TestPublishCaseScores:
    """Tests for publish_case_scores with mocked client."""

    def test_creates_score_per_metric(self) -> None:
        """Should create score for each metric on each case."""
        from setec_evals.langfuse import publish_case_scores

        mock_client = MagicMock()
        cases = [
            CaseResult(case_id="case_1", outcomes={"metric1": True, "metric2": False}),
            CaseResult(case_id="case_2", outcomes={"metric1": True, "metric2": True}),
        ]

        publish_case_scores(mock_client, cases, trace_id="test-trace")

        # 2 cases × 2 metrics = 4 scores
        assert mock_client.create_score.call_count == 4

    def test_respects_metric_filter(self) -> None:
        """Should only publish specified metrics."""
        from setec_evals.langfuse import publish_case_scores

        mock_client = MagicMock()
        cases = [
            CaseResult(case_id="case_1", outcomes={"metric1": True, "metric2": False}),
        ]

        publish_case_scores(mock_client, cases, trace_id="test-trace", metric_names=["metric1"])

        # 1 case × 1 metric = 1 score
        assert mock_client.create_score.call_count == 1


@pytest.mark.skipif(not HAS_LANGFUSE, reason="langfuse not installed")
class TestPublishWilsonScores:
    """Tests for publish_wilson_scores with mocked client."""

    def test_requires_id(self) -> None:
        """Should require either dataset_run_id or trace_id."""
        from setec_evals.langfuse import publish_wilson_scores

        mock_client = MagicMock()
        cases: list[CaseResult] = []

        with pytest.raises(ValueError, match="either dataset_run_id or trace_id"):
            publish_wilson_scores(mock_client, cases, ["metric1"])

    def test_creates_wilson_scores(self) -> None:
        """Should create rate plus bounds for each metric."""
        from setec_evals.langfuse import publish_wilson_scores

        mock_client = MagicMock()
        cases = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": i < 90}) for i in range(100)]

        publish_wilson_scores(mock_client, cases, ["accuracy"], dataset_run_id="test-run")

        # 1 metric × 4 scores (rate, n, ci_low, ci_high)
        assert mock_client.create_score.call_count == 4

    def test_skips_empty_metrics(self) -> None:
        """Should skip metrics with no cases."""
        from setec_evals.langfuse import publish_wilson_scores

        mock_client = MagicMock()
        cases = [
            CaseResult(case_id="case_1", outcomes={"metric1": True}),
        ]

        publish_wilson_scores(mock_client, cases, ["metric1", "metric2"], dataset_run_id="test-run")

        # Only metric1 has cases, so 4 scores
        assert mock_client.create_score.call_count == 4


@pytest.mark.skipif(not HAS_LANGFUSE, reason="langfuse not installed")
class TestLangfuseExposureIntegration:
    """Tests for exposure info integration with Langfuse publishing."""

    def test_acceptance_scores_include_exposure(self) -> None:
        """Should create gold_set_exposure score when exposure_info provided."""
        from setec_evals.exposure import ExposureInfo
        from setec_evals.langfuse import publish_acceptance_scores

        mock_client = MagicMock()
        exposure_info = ExposureInfo(
            fingerprint="abc123def456",
            exposure_count=2,
            entries=[{"timestamp": "2024-01-15T10:00:00Z"}],
        )
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[],
            note="Test",
            exposure_info=exposure_info,
            fresh_holdout_required=True,
        )

        publish_acceptance_scores(mock_client, result, trace_id="test-trace")

        # 1 overall + 1 exposure = 2 scores
        assert mock_client.create_score.call_count == 2

        # Check that the exposure score was created with correct name and value
        calls = mock_client.create_score.call_args_list
        exposure_call = [c for c in calls if c.kwargs.get("name") == "gold_set_exposure"]
        assert len(exposure_call) == 1
        assert exposure_call[0].kwargs["value"] == 2.0
        assert "abc123def456" in exposure_call[0].kwargs["metadata"]["fingerprint"]

    def test_acceptance_scores_include_fingerprint_in_metadata(self) -> None:
        """Should include fingerprint in base metadata when exposure_info provided."""
        from setec_evals.exposure import ExposureInfo
        from setec_evals.langfuse import publish_acceptance_scores

        mock_client = MagicMock()
        exposure_info = ExposureInfo(fingerprint="testfingerprint123", exposure_count=1)
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[
                {
                    "id": "acc",
                    "metric": "accuracy",
                    "rate": 0.95,
                    "threshold": 0.90,
                    "minimum_n": 50,
                    "n": 100,
                    "ci_low": 0.90,
                    "ci_high": 0.98,
                    "verdict": "pass",
                }
            ],
            note="Test",
            exposure_info=exposure_info,
        )

        publish_acceptance_scores(mock_client, result, trace_id="test-trace")

        # Check that fingerprint is in the metadata of criterion scores
        calls = mock_client.create_score.call_args_list
        criterion_call = [c for c in calls if c.kwargs.get("name") == "accuracy_acceptance"]
        assert len(criterion_call) == 1
        assert criterion_call[0].kwargs["metadata"]["gold_set_fingerprint"] == "testfingerprint123"

    def test_fresh_holdout_required_in_overall_comment(self) -> None:
        """Should include fresh holdout required note in overall score comment."""
        from setec_evals.exposure import ExposureInfo
        from setec_evals.langfuse import publish_acceptance_scores

        mock_client = MagicMock()
        exposure_info = ExposureInfo(fingerprint="abc123", exposure_count=1)
        result = AcceptanceResult(
            overall="pass",
            criteria_results=[],
            note="Test",
            exposure_info=exposure_info,
            fresh_holdout_required=True,
        )

        publish_acceptance_scores(mock_client, result, trace_id="test-trace")

        calls = mock_client.create_score.call_args_list
        overall_call = [c for c in calls if c.kwargs.get("name") == "acceptance_overall"]
        assert len(overall_call) == 1
        assert "fresh holdout required" in overall_call[0].kwargs["comment"]

    def test_wilson_scores_include_exposure(self) -> None:
        """Should create gold_set_exposure score when exposure_info provided."""
        from setec_evals.exposure import ExposureInfo
        from setec_evals.langfuse import publish_wilson_scores

        mock_client = MagicMock()
        cases = [CaseResult(case_id=f"case_{i}", outcomes={"accuracy": True}) for i in range(10)]
        exposure_info = ExposureInfo(fingerprint="xyz789", exposure_count=3)

        publish_wilson_scores(
            mock_client, cases, ["accuracy"], dataset_run_id="test-run", exposure_info=exposure_info
        )

        # 4 Wilson scores + 1 exposure = 5 scores
        assert mock_client.create_score.call_count == 5

        calls = mock_client.create_score.call_args_list
        exposure_call = [c for c in calls if c.kwargs.get("name") == "gold_set_exposure"]
        assert len(exposure_call) == 1
        assert exposure_call[0].kwargs["value"] == 3.0
