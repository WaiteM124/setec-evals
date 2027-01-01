"""Gold-set exposure tracking for evaluation validity.

A Wilson interval (and McNemar test) assumes the test cases are independent
of the system under test. When a team fixes failures by reading a gold set's
cases and reruns on the same set, the set has effectively become training
data and the bound is optimistic.

This module provides:
- Deterministic fingerprinting of gold sets
- File-based exposure ledger for tracking fix/tuning cycles
- Exposure information for inclusion in results and reports
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from setec_evals.gates import CaseResult


@dataclass
class ExposureInfo:
    """Exposure information for a gold set.

    Attributes:
        fingerprint: SHA-256 fingerprint of the gold set.
        exposure_count: Number of fix/tuning cycles this gold set has informed.
        entries: List of exposure entries with timestamps and notes.
    """

    fingerprint: str
    exposure_count: int = 0
    entries: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialisation."""
        return {
            "fingerprint": self.fingerprint,
            "exposure_count": self.exposure_count,
            "entries": self.entries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ExposureInfo:
        """Create from dictionary."""
        fp = data.get("fingerprint", "")
        count = data.get("exposure_count", 0)
        raw_entries = data.get("entries", [])
        # Type-safe conversions
        fingerprint = str(fp) if fp is not None else ""
        exposure_count = int(count) if isinstance(count, (int, float)) else 0
        entries = list(raw_entries) if isinstance(raw_entries, list) else []
        return cls(
            fingerprint=fingerprint,
            exposure_count=exposure_count,
            entries=entries,
        )


def gold_set_fingerprint(cases: list[CaseResult]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a gold set.

    The fingerprint is computed over a canonical representation of:
    - Sorted case IDs
    - For each case, sorted metric names and their expected boolean outcomes

    This allows detecting when the same gold set is reused across runs,
    even if the order of cases or outcomes differs.

    Args:
        cases: List of case results representing the gold set.

    Returns:
        Hex-encoded SHA-256 fingerprint.

    Example:
        >>> from setec_evals import CaseResult
        >>> cases = [
        ...     CaseResult("case_1", {"accuracy": True}),
        ...     CaseResult("case_2", {"accuracy": False}),
        ... ]
        >>> fp = gold_set_fingerprint(cases)
        >>> len(fp)
        64
    """
    canonical: list[tuple[str, list[tuple[str, bool]]]] = []
    for case in cases:
        sorted_outcomes = sorted(case.outcomes.items())
        canonical.append((case.case_id, sorted_outcomes))
    canonical.sort(key=lambda x: x[0])

    content = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _load_ledger(ledger_path: Path) -> dict[str, list[dict[str, str]]]:
    """Load the exposure ledger from a JSON file."""
    if not ledger_path.exists():
        return {}
    with ledger_path.open("r", encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def _save_ledger(ledger_path: Path, ledger: dict[str, list[dict[str, str]]]) -> None:
    """Save the exposure ledger to a JSON file."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2, sort_keys=True)


def record_exposure(
    ledger_path: str | Path,
    fingerprint: str,
    *,
    note: str | None = None,
    timestamp: str | None = None,
) -> ExposureInfo:
    """Record a fix/tuning cycle for a gold set.

    Each call to this function records that the gold set identified by
    the fingerprint was used to inform fixes or tuning. The exposure
    count increments with each call.

    Args:
        ledger_path: Path to the JSON ledger file.
        fingerprint: SHA-256 fingerprint of the gold set.
        note: Optional note describing the fix cycle.
        timestamp: Optional ISO 8601 timestamp; defaults to current UTC time.

    Returns:
        Updated ExposureInfo for the gold set.

    Example:
        >>> import tempfile
        >>> import os
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     ledger = os.path.join(tmpdir, "exposure.json")
        ...     info = record_exposure(ledger, "abc123", note="Fixed prompt edge case")
        ...     info.exposure_count
        1
    """
    path = Path(ledger_path)
    ledger = _load_ledger(path)

    if timestamp is None:
        timestamp = datetime.now(UTC).isoformat()

    entry: dict[str, str] = {"timestamp": timestamp}
    if note:
        entry["note"] = note

    if fingerprint not in ledger:
        ledger[fingerprint] = []
    ledger[fingerprint].append(entry)

    _save_ledger(path, ledger)

    return ExposureInfo(
        fingerprint=fingerprint,
        exposure_count=len(ledger[fingerprint]),
        entries=ledger[fingerprint],
    )


def get_exposure_count(ledger_path: str | Path, fingerprint: str) -> int:
    """Get the exposure count for a gold set.

    Args:
        ledger_path: Path to the JSON ledger file.
        fingerprint: SHA-256 fingerprint of the gold set.

    Returns:
        Number of fix/tuning cycles recorded for this gold set.
        Returns 0 if the ledger does not exist or the fingerprint is not found.

    Example:
        >>> import tempfile
        >>> import os
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     ledger = os.path.join(tmpdir, "exposure.json")
        ...     get_exposure_count(ledger, "unknown")
        0
    """
    path = Path(ledger_path)
    ledger = _load_ledger(path)
    return len(ledger.get(fingerprint, []))


def load_exposure_info(ledger_path: str | Path, fingerprint: str) -> ExposureInfo:
    """Load full exposure information for a gold set.

    Args:
        ledger_path: Path to the JSON ledger file.
        fingerprint: SHA-256 fingerprint of the gold set.

    Returns:
        ExposureInfo with the fingerprint, count, and all recorded entries.

    Example:
        >>> import tempfile
        >>> import os
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     ledger = os.path.join(tmpdir, "exposure.json")
        ...     info = load_exposure_info(ledger, "abc123")
        ...     info.exposure_count
        0
    """
    path = Path(ledger_path)
    ledger = _load_ledger(path)
    entries = ledger.get(fingerprint, [])
    return ExposureInfo(
        fingerprint=fingerprint,
        exposure_count=len(entries),
        entries=entries,
    )


def exposure_caveat(exposure_count: int, *, for_comparison: bool = False) -> str:
    """Generate a caveat message for exposed gold sets.

    Args:
        exposure_count: Number of fix/tuning cycles.
        for_comparison: If True, tailor the message for McNemar comparisons.

    Returns:
        Caveat message string, or empty string if exposure_count is 0.
    """
    if exposure_count == 0:
        return ""
    cycles = "cycle" if exposure_count == 1 else "cycles"
    if for_comparison:
        return (
            f"Gold set used for {exposure_count} fix {cycles}: "
            "if run B was built from run A's failures on this set, "
            "the comparison may be optimistic. Confirm on a fresh holdout."
        )
    return (
        f"Gold set used for {exposure_count} fix {cycles}: "
        "interval likely optimistic; confirm on a fresh holdout."
    )
