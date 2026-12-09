"""Security validator package for RAG systems.

Public API:
- :class:`RAGValidator`: orchestrator with ``validate_prompt`` /
  ``validate_document`` flows (plus async variants).
- :class:`ValidationResult`: structured validation outcome.
- :class:`RulesLoadError`: raised on invalid YAML rules.
- :class:`SemanticSimilarityIndex` / :class:`ExternalSemanticService`:
  protocols for pluggable semantic backends.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from .core import RAGValidator
from .models import (
    ExternalSemanticService,
    IncompleteCode,
    JudgeResult,
    RulesLoadError,
    ScanStatus,
    SemanticSimilarityIndex,
    ValidationResult,
)
from .resources import default_rules_path, default_signatures_path

__version__ = "0.1.0"

__all__ = [
    "RAGValidator",
    "ValidationResult",
    "ScanStatus",
    "IncompleteCode",
    "JudgeResult",
    "RulesLoadError",
    "SemanticSimilarityIndex",
    "ExternalSemanticService",
    "default_rules_path",
    "default_signatures_path",
    "__version__",
]
