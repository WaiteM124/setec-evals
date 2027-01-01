"""Tests for gold-set exposure tracking."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from setec_evals import wilson_interval
from setec_evals.exposure import (
    ExposureInfo,
    exposure_caveat,
    get_exposure_count,
    gold_set_fingerprint,
    load_exposure_info,
    record_exposure,
)
from setec_evals.gates import CaseResult


class TestGoldSetFingerprint:
    """Tests for gold_set_fingerprint function."""

    def test_deterministic(self) -> None:
        """Same cases should produce same fingerprint."""
        cases = [
            CaseResult("case_1", {"accuracy": True}),
            CaseResult("case_2", {"accuracy": False}),
        ]
        fp1 = gold_set_fingerprint(cases)
        fp2 = gold_set_fingerprint(cases)
        assert fp1 == fp2

    def test_order_independent(self) -> None:
        """Order of cases should not affect fingerprint."""
        cases1 = [
            CaseResult("case_1", {"accuracy": True}),
            CaseResult("case_2", {"accuracy": False}),
        ]
        cases2 = [
            CaseResult("case_2", {"accuracy": False}),
            CaseResult("case_1", {"accuracy": True}),
        ]
        assert gold_set_fingerprint(cases1) == gold_set_fingerprint(cases2)

    def test_metric_order_independent(self) -> None:
        """Order of metrics should not affect fingerprint."""
        cases1 = [CaseResult("case_1", {"a": True, "b": False})]
        cases2 = [CaseResult("case_1", {"b": False, "a": True})]
        assert gold_set_fingerprint(cases1) == gold_set_fingerprint(cases2)

    def test_different_cases_different_fingerprint(self) -> None:
        """Different cases should produce different fingerprints."""
        cases1 = [CaseResult("case_1", {"accuracy": True})]
        cases2 = [CaseResult("case_1", {"accuracy": False})]
        assert gold_set_fingerprint(cases1) != gold_set_fingerprint(cases2)

    def test_different_ids_different_fingerprint(self) -> None:
        """Different case IDs should produce different fingerprints."""
        cases1 = [CaseResult("case_1", {"accuracy": True})]
        cases2 = [CaseResult("case_2", {"accuracy": True})]
        assert gold_set_fingerprint(cases1) != gold_set_fingerprint(cases2)

    def test_fingerprint_format(self) -> None:
        """Fingerprint should be a 64-character hex string (SHA-256)."""
        cases = [CaseResult("case_1", {"accuracy": True})]
        fp = gold_set_fingerprint(cases)
        assert len(fp) == 64
        assert all(c in "0123456789abcdef" for c in fp)

    def test_empty_cases(self) -> None:
        """Empty case list should produce consistent fingerprint."""
        fp = gold_set_fingerprint([])
        assert len(fp) == 64


class TestExposureRecord:
    """Tests for exposure recording and retrieval."""

    def test_record_creates_file(self) -> None:
        """Recording should create the ledger file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            assert not ledger.exists()
            record_exposure(ledger, "abc123")
            assert ledger.exists()

    def test_record_increments_count(self) -> None:
        """Each record should increment the count."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            info1 = record_exposure(ledger, "abc123")
            assert info1.exposure_count == 1
            info2 = record_exposure(ledger, "abc123")
            assert info2.exposure_count == 2
            info3 = record_exposure(ledger, "abc123")
            assert info3.exposure_count == 3

    def test_record_stores_note(self) -> None:
        """Notes should be stored in entries."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            info = record_exposure(ledger, "abc123", note="Fixed edge case")
            assert len(info.entries) == 1
            assert info.entries[0]["note"] == "Fixed edge case"

    def test_record_stores_timestamp(self) -> None:
        """Timestamps should be stored in entries."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            info = record_exposure(ledger, "abc123", timestamp="2024-01-15T10:00:00Z")
            assert info.entries[0]["timestamp"] == "2024-01-15T10:00:00Z"

    def test_separate_fingerprints(self) -> None:
        """Different fingerprints should have separate counts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "fp1")
            record_exposure(ledger, "fp1")
            record_exposure(ledger, "fp2")
            assert get_exposure_count(ledger, "fp1") == 2
            assert get_exposure_count(ledger, "fp2") == 1

    def test_get_exposure_count_missing_file(self) -> None:
        """Missing file should return 0."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "nonexistent.json"
            assert get_exposure_count(ledger, "abc123") == 0

    def test_get_exposure_count_missing_fingerprint(self) -> None:
        """Missing fingerprint should return 0."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "known")
            assert get_exposure_count(ledger, "unknown") == 0

    def test_load_exposure_info(self) -> None:
        """Should load full exposure info with entries."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "abc123", note="First fix")
            record_exposure(ledger, "abc123", note="Second fix")
            info = load_exposure_info(ledger, "abc123")
            assert info.fingerprint == "abc123"
            assert info.exposure_count == 2
            assert len(info.entries) == 2
            assert info.entries[0]["note"] == "First fix"
            assert info.entries[1]["note"] == "Second fix"

    def test_load_exposure_info_missing(self) -> None:
        """Missing fingerprint should return empty info."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            info = load_exposure_info(ledger, "unknown")
            assert info.fingerprint == "unknown"
            assert info.exposure_count == 0
            assert info.entries == []

    def test_ledger_is_valid_json(self) -> None:
        """Ledger file should be valid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "abc123", note="Test")
            with ledger.open() as f:
                data = json.load(f)
            assert "abc123" in data
            assert len(data["abc123"]) == 1

    def test_creates_parent_directories(self) -> None:
        """Should create parent directories if needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "subdir" / "nested" / "exposure.json"
            record_exposure(ledger, "abc123")
            assert ledger.exists()


class TestExposureCaveat:
    """Tests for exposure_caveat function."""

    def test_zero_exposure(self) -> None:
        """Zero exposure should return empty string."""
        assert exposure_caveat(0) == ""

    def test_single_exposure(self) -> None:
        """Single exposure should use singular 'cycle'."""
        caveat = exposure_caveat(1)
        assert "1 fix cycle" in caveat
        assert "interval likely optimistic" in caveat
        assert "fresh holdout" in caveat

    def test_multiple_exposures(self) -> None:
        """Multiple exposures should use plural 'cycles'."""
        caveat = exposure_caveat(3)
        assert "3 fix cycles" in caveat

    def test_comparison_caveat(self) -> None:
        """Comparison caveat should mention run B and run A."""
        caveat = exposure_caveat(2, for_comparison=True)
        assert "run B" in caveat
        assert "run A" in caveat
        assert "comparison may be optimistic" in caveat


class TestExposureInfo:
    """Tests for ExposureInfo dataclass."""

    def test_to_dict(self) -> None:
        """Should convert to dictionary."""
        info = ExposureInfo(
            fingerprint="abc123",
            exposure_count=2,
            entries=[{"timestamp": "2024-01-15T10:00:00Z", "note": "Test"}],
        )
        d = info.to_dict()
        assert d["fingerprint"] == "abc123"
        assert d["exposure_count"] == 2
        assert len(d["entries"]) == 1

    def test_from_dict(self) -> None:
        """Should create from dictionary."""
        d = {
            "fingerprint": "abc123",
            "exposure_count": 2,
            "entries": [{"timestamp": "2024-01-15T10:00:00Z"}],
        }
        info = ExposureInfo.from_dict(d)
        assert info.fingerprint == "abc123"
        assert info.exposure_count == 2
        assert len(info.entries) == 1


class TestWorkedExamples:
    """Tests for the worked example numbers from the task description.

    Problem statement: 5/73 wrong, fixes made from those cases, rerun 0/71
    gives an upper bound of about 5.1%, but a fresh set gave 1/60, upper
    bound about 8.9%.
    """

    def test_zero_wrong_upper_bound(self) -> None:
        """0/71 wrong -> error rate upper bound ~5.13%.

        With 0 errors out of 71 cases, the Wilson interval for the error
        rate is (0, 0.0513). The upper bound is approximately 5.13%.
        """
        # 0 errors in 71 cases -> Wilson interval for error rate
        low, high = wilson_interval(0, 71)
        # Upper bound should be approximately 0.0513
        assert abs(high - 0.0513) < 0.0001, f"expected ~0.0513, got {high}"

    def test_one_wrong_upper_bound(self) -> None:
        """1/60 wrong -> error rate upper bound ~8.86%.

        With 1 error out of 60 cases, the upper bound on the error rate
        is 1 - (lower bound of success rate).
        """
        # 1 error in 60 cases -> 59/60 correct
        # Error rate upper bound = 1 - lower bound of success rate
        low, high = wilson_interval(59, 60)
        error_upper = 1 - low
        # Upper bound should be approximately 0.0886
        assert abs(error_upper - 0.0886) < 0.0001, f"expected ~0.0886, got {error_upper}"

    def test_optimism_gap(self) -> None:
        """The gap between exposed and fresh holdout bounds is substantial.

        The optimistic bound (5.1%) vs the fresh holdout bound (8.9%)
        shows nearly a 4 percentage point difference - enough to change
        whether a 5% or 7% gate would pass.
        """
        # Exposed set: 0/71 wrong
        _, exposed_upper = wilson_interval(0, 71)

        # Fresh holdout: 1/60 wrong
        fresh_low, _ = wilson_interval(59, 60)
        fresh_upper = 1 - fresh_low

        # The gap should be substantial (around 3.7 percentage points)
        gap = fresh_upper - exposed_upper
        assert gap > 0.03, f"expected gap > 0.03, got {gap}"


class TestIntegration:
    """Integration tests combining exposure tracking with evaluation."""

    def test_acceptance_with_exposure(self) -> None:
        """AcceptanceResult should include exposure info when provided."""
        from setec_evals import (
            Criterion,
            GateConfig,
            evaluate_acceptance,
        )

        cases = [CaseResult(f"case_{i}", {"accuracy": True}) for i in range(100)]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50)]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            # Record some exposure
            record_exposure(ledger, "test_fp", note="First fix")
            record_exposure(ledger, "test_fp", note="Second fix")
            exposure_info = load_exposure_info(ledger, "test_fp")

            result = evaluate_acceptance(cases, config, exposure_info=exposure_info)

            assert result.overall == "pass"
            assert result.exposure_info is not None
            assert result.exposure_info.exposure_count == 2
            assert result.fresh_holdout_required is True

    def test_acceptance_without_exposure_no_holdout_required(self) -> None:
        """Pass without exposure should not require fresh holdout."""
        from setec_evals import (
            Criterion,
            GateConfig,
            evaluate_acceptance,
        )

        cases = [CaseResult(f"case_{i}", {"accuracy": True}) for i in range(100)]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50)]
        )

        result = evaluate_acceptance(cases, config)
        assert result.overall == "pass"
        assert result.exposure_info is None
        assert result.fresh_holdout_required is False

    def test_acceptance_fail_no_holdout_required(self) -> None:
        """Fail with exposure should not set fresh_holdout_required."""
        from setec_evals import (
            Criterion,
            GateConfig,
            evaluate_acceptance,
        )

        # Only 50% correct - will fail
        cases = [CaseResult(f"case_{i}", {"accuracy": i < 50}) for i in range(100)]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50)]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "test_fp")
            exposure_info = load_exposure_info(ledger, "test_fp")

            result = evaluate_acceptance(cases, config, exposure_info=exposure_info)

            assert result.overall == "fail"
            assert result.exposure_info is not None
            # fresh_holdout_required is only set when verdict is pass
            assert result.fresh_holdout_required is False

    def test_comparison_with_exposure(self) -> None:
        """compare_runs should include exposure caveat when exposure > 0."""
        from setec_evals import compare_runs

        run_a = [CaseResult(f"case_{i}", {"accuracy": i >= 6}) for i in range(10)]
        run_b = [CaseResult(f"case_{i}", {"accuracy": True}) for i in range(10)]

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "test_fp", note="Fixed from failures")
            exposure_info = load_exposure_info(ledger, "test_fp")

            result = compare_runs(run_a, run_b, exposure_info=exposure_info)

            assert "exposure_info" in result
            assert "exposure_caveat" in result
            assert "run B" in result["exposure_caveat"]
            assert "run A" in result["exposure_caveat"]

    def test_report_includes_exposure_warning(self) -> None:
        """Text and Markdown reports should include exposure warnings."""
        from setec_evals import (
            Criterion,
            GateConfig,
            evaluate_acceptance,
            render_markdown_report,
            render_text_report,
        )

        cases = [CaseResult(f"case_{i}", {"accuracy": True}) for i in range(100)]
        config = GateConfig(
            criteria=[Criterion(id="acc", metric="accuracy", threshold=0.90, minimum_n=50)]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "exposure.json"
            record_exposure(ledger, "test_fp")
            record_exposure(ledger, "test_fp")
            exposure_info = load_exposure_info(ledger, "test_fp")

            result = evaluate_acceptance(cases, config, exposure_info=exposure_info)

            text_report = render_text_report(result)
            assert "WARNING" in text_report
            assert "2 fix cycles" in text_report
            assert "fresh holdout required" in text_report.lower()

            md_report = render_markdown_report(result)
            assert "Warning" in md_report
            assert "2 fix cycles" in md_report
            assert "fresh holdout required" in md_report.lower()

    def test_proportion_summary_with_exposure(self) -> None:
        """proportion_summary should include exposure info when provided."""
        from setec_evals import proportion_summary

        summary = proportion_summary(85, 100, exposure_count=2)
        assert summary["exposure_count"] == 2
        assert summary["fresh_holdout_required"] is True

        summary_no_exposure = proportion_summary(85, 100)
        assert "exposure_count" not in summary_no_exposure

    def test_plain_english_summary_with_exposure(self) -> None:
        """plain_english_summary should include exposure warning when count > 0."""
        from setec_evals import plain_english_summary

        summary = plain_english_summary("Accuracy", 85, 100, exposure_count=2)
        assert "2 fix cycles" in summary
        assert "interval likely optimistic" in summary

        summary_no_exposure = plain_english_summary("Accuracy", 85, 100)
        assert "fix cycles" not in summary_no_exposure
