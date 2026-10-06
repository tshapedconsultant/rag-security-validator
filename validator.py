"""Backward-compatible facade for the ``rag_validator`` package.

The implementation now lives in the ``rag_validator`` package, split into
cohesive modules (patterns, normalization, decoding, rules, semantic, metrics
and the orchestrating core). This module is kept so existing imports such as
``from validator import RAGValidator, ValidationResult`` keep working.
"""

from __future__ import annotations

from rag_validator import (
    ExternalSemanticService,
    RAGValidator,
    RulesLoadError,
    SemanticSimilarityIndex,
    ValidationResult,
)

__all__ = [
    "RAGValidator",
    "ValidationResult",
    "RulesLoadError",
    "SemanticSimilarityIndex",
    "ExternalSemanticService",
]
