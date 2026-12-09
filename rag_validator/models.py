"""Shared data models, protocols and exceptions for the RAG validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Protocol


class RulesLoadError(Exception):
    """Raised when security rules cannot be loaded from YAML."""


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
