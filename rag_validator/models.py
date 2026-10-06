"""Shared data models, protocols and exceptions for the RAG validator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Protocol


class RulesLoadError(Exception):
    """Raised when security rules cannot be loaded from YAML."""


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
        is_safe: Whether the input is considered safe.
        reasons: Human-readable reasons explaining detections.
        detection_reasons: Reasons tied to actual malicious detections.
        normalization_notes: Notes describing normalization actions applied.
        matched_terms: Exact malicious terms matched by heuristics.
        normalized_text: Conservative normalized text for audit/display.
        normalized_detection_text: Aggressively normalized text used by detectors.
        risk_score: Aggregated risk score in [0.0, 1.0].
        stage_latencies_ms: Per-stage latency measurements in milliseconds.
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
