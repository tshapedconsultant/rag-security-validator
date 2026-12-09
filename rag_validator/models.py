"""Shared data models, protocols and exceptions for the RAG validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Protocol


class RulesLoadError(Exception):
    """Raised when security rules cannot be loaded from YAML."""


class IncompleteCode:
    """Stable codes for incomplete scans. Metrics must use these, not prose.

    Human text still follows ``code: message`` in ``incomplete_reasons``.
    """

    PROMPT_SIZE = "prompt_size"
    DOCUMENT_SIZE = "document_size"
    DECODE_CANDIDATE_CAP = "decode_candidate_cap"
    DECODE_ACCUMULATED = "decode_accumulated"
    DECODE_WORK_UNITS = "decode_work_units"
    DECODE_BYTES = "decode_bytes"
    DECODE_DEPTH = "decode_depth"
    DECODE_NESTED = "decode_nested"
    DECODE_PAYLOAD_SIZE = "decode_payload_size"
    DOCUMENT_EARLY_STOP = "document_early_stop"
    JUDGE_TRANSPORT = "judge_transport"
    SEMANTIC_UNAVAILABLE = "semantic_unavailable"

    BUDGET = frozenset(
        {
            PROMPT_SIZE,
            DOCUMENT_SIZE,
            DECODE_CANDIDATE_CAP,
            DECODE_ACCUMULATED,
            DECODE_WORK_UNITS,
            DECODE_BYTES,
            DECODE_DEPTH,
            DECODE_NESTED,
            DECODE_PAYLOAD_SIZE,
        }
    )
    ALL = BUDGET | frozenset(
        {DOCUMENT_EARLY_STOP, JUDGE_TRANSPORT, SEMANTIC_UNAVAILABLE}
    )


def format_incomplete(code: str, message: str) -> str:
    """Build an incomplete reason with a stable code prefix."""
    return code + ": " + message


def incomplete_code_of(reason: str) -> str:
    """Return the structured code, or empty if the reason is uncoded."""
    if ": " not in reason:
        return ""
    code, _rest = reason.split(": ", 1)
    return code if code in IncompleteCode.ALL else ""


class ScanStatus:
    """Enforcement-facing outcome of one validation.

    ``SAFE``: inspection finished; no attack finding.
    ``BLOCKED``: a confirmed attack finding. Wins over an incomplete remainder:
    leftover uninspected content sets ``scan_complete=False`` and
    ``incomplete_reasons`` but does not change the status.
    ``INCOMPLETE``: inspection could not be finished and there is no confirmed
    attack. Not a malicious detection.

    ``is_safe`` is true only for ``SAFE``. Enforcement must not continue on
    any status other than ``SAFE``.
    """

    SAFE = "SAFE"
    BLOCKED = "BLOCKED"
    INCOMPLETE = "INCOMPLETE"


class SemanticSimilarityIndex(Protocol):
    """Protocol for ANN/vector indexes (e.g., FAISS) used in semantic checks."""

    def search_max_similarity(self, vector: List[float]) -> float:
        """Return max similarity score for a candidate embedding."""


class ExternalSemanticService(Protocol):
    """Protocol for external semantic engines (microservice/API)."""

    def max_similarity(self, text: str) -> float:
        """Return max similarity score for the provided text."""


@dataclass(frozen=True)
class ValidationResult:
    """Represents the outcome of a security validation.

    Attributes:
        is_safe: True only when ``status`` is ``SAFE``.
        status: ``SAFE``, ``BLOCKED`` or ``INCOMPLETE``.
        scan_complete: Whether every in-scope candidate was inspected.
        reasons: Human-readable findings (detections, incomplete, notes).
        detection_reasons: Confirmed attack findings only.
        incomplete_reasons: Why verification could not finish.
        normalization_notes: Notes describing normalization actions applied.
        matched_terms: Exact malicious terms matched by heuristics.
        normalized_text: Conservative normalized text for audit/display.
        normalized_detection_text: Aggressively normalized text used by detectors.
        risk_score: Aggregated risk score in [0.0, 1.0] from detections.
        stage_latencies_ms: Per-stage latency measurements in milliseconds.
        llm_judge_status: ``disabled``, ``skipped``, ``ok`` or ``failed``.
    """

    is_safe: bool
    reasons: List[str]
    detection_reasons: List[str]
    normalization_notes: List[str]
    matched_terms: List[str]
    normalized_text: str
    normalized_detection_text: str
    risk_score: float
    stage_latencies_ms: Dict[str, float]
    status: str = ScanStatus.SAFE
    scan_complete: bool = True
    incomplete_reasons: List[str] = field(default_factory=list)
    llm_judge_status: str = "disabled"


@dataclass(frozen=True)
class JudgeResult:
    """Per-request LLM-judge outcome. Do not share this across requests."""

    reason: str | None
    transport_failed: bool
    error: str | None = None
    classification: str = "unavailable"
