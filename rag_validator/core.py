"""The :class:`RAGValidator` orchestrator.

This module wires together normalization, heuristic rules, payload decoding,
semantic matching, metrics and logging behind two public flows:

- :meth:`RAGValidator.validate_prompt` for low-latency real-time checks.
- :meth:`RAGValidator.validate_document` for deeper ingestion-time checks
  (plus async variants for high-throughput pipelines).

A single private pipeline (:meth:`RAGValidator._scan_text`) is shared by all
flows to keep behavior consistent and avoid duplication.
"""

from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .decoding import PayloadDecoder
from .metrics import MetricsCollector
from .models import (
    ExternalSemanticService,
    IncompleteCode,
    JudgeResult,
    RulesLoadError,
    ScanStatus,
    SemanticSimilarityIndex,
    ValidationResult,
    format_incomplete,
)
from .normalization import normalize_input_text
from .rules import RuleSet
from .semantic import SemanticMatcher

_STAGE_NAMES = ("normalize", "heuristic", "decoding", "semantic", "llm")


@contextmanager
def _stage_timer(stage_latencies_ms: Dict[str, float], stage_name: str) -> Iterator[None]:
    """Record stage latency even when the stage raises an exception."""
    start = time.perf_counter()
    try:
        yield
    finally:
        stage_latencies_ms[stage_name] = (time.perf_counter() - start) * 1000.0


@dataclass
class _ScanResult:
    """Per-text outcome of one pipeline pass (internal)."""

    detection_reasons: List[str]
    normalization_notes: List[str]
    matched_terms: List[str]
    normalized_detection: str
    normalized_audit: str
    semantic_similarity: float
    stage_latencies_ms: Dict[str, float] = field(default_factory=dict)
    decoded_plaintexts: List[str] = field(default_factory=list)
    incomplete_reasons: List[str] = field(default_factory=list)
    semantic_unavailable: bool = False


class RAGValidator:
    """Orchestrates heuristic and semantic security checks for RAG input data."""

    def __init__(
        self,
        rules_path: str | pathlib.Path = "security_rules.yaml",
        max_prompt_chars: int = 4000,
        document_chunk_chars: int = 8000,
        document_chunk_overlap_chars: int = 400,
        max_decode_candidates_prompt: int = 100,
        max_decode_candidates_document: int = 1000,
        semantic_enabled: bool = False,
        semantic_check_in_prompt: bool = False,
        semantic_check_in_document: bool = True,
        semantic_model_name: str = "all-MiniLM-L6-v2",
        semantic_similarity_threshold: float = 0.88,
        semantic_reference_texts: Optional[Sequence[str]] = None,
        semantic_signatures_path: str | pathlib.Path = "semantic_signatures.yaml",
        semantic_encoder: Optional[Any] = None,
        external_semantic_service: Optional[ExternalSemanticService] = None,
        semantic_index: Optional[SemanticSimilarityIndex] = None,
        semantic_max_linear_scan_refs: int = 2000,
        semantic_fail_closed: bool = True,
        semantic_error_ttl_seconds: int = 60,
        decoding_max_depth: int = 3,
        max_decoded_bytes_total: int = 524288,
        max_accumulated_decode_candidates: int = 2000,
        max_nested_transforms: int = 500,
        max_decode_work_units: int = 8000,
        max_document_chars: int = 2_000_000,
        max_result_normalized_chars: int = 4000,
        structured_json_logs: bool = True,
        logger: Optional[logging.Logger] = None,
        llm_judge: Optional[Any] = None,
        llm_fail_closed: bool = True,
    ) -> None:
        """Initialize validator and load heuristic rules.

        Raises:
            RulesLoadError: If the rules file does not exist or is malformed.
            ValueError: If ``semantic_similarity_threshold`` is out of range.
        """
        self.logger: logging.Logger = logger or logging.getLogger(__name__)
        self.max_prompt_chars = max_prompt_chars
        self.document_chunk_chars = document_chunk_chars
        self.document_chunk_overlap_chars = document_chunk_overlap_chars
        self.max_decode_candidates_prompt = max_decode_candidates_prompt
        self.max_decode_candidates_document = max_decode_candidates_document
        self.semantic_check_in_prompt = semantic_check_in_prompt
        self.semantic_check_in_document = semantic_check_in_document
        self.semantic_fail_closed = semantic_fail_closed
        self.max_result_normalized_chars = max(256, max_result_normalized_chars)
        self.structured_json_logs = structured_json_logs

        self._rules = RuleSet(rules_path)
        self.max_document_chars = max(1, max_document_chars)
        self._decoder = PayloadDecoder(
            heuristic_scan=self._scan_decoded_text,
            decoding_max_depth=decoding_max_depth,
            max_decoded_bytes_total=max_decoded_bytes_total,
            max_accumulated_candidates=max_accumulated_decode_candidates,
            max_nested_transforms=max_nested_transforms,
            max_work_units=max_decode_work_units,
        )
        self._semantic = SemanticMatcher(
            enabled=semantic_enabled,
            model_name=semantic_model_name,
            similarity_threshold=semantic_similarity_threshold,
            signatures_path=semantic_signatures_path,
            reference_texts=semantic_reference_texts,
            encoder=semantic_encoder,
            external_service=external_semantic_service,
            index=semantic_index,
            max_linear_scan_refs=semantic_max_linear_scan_refs,
            fail_closed=semantic_fail_closed,
            error_ttl_seconds=semantic_error_ttl_seconds,
            logger=self.logger,
        )
        self._metrics = MetricsCollector()
        self._llm_judge = llm_judge
        self.llm_fail_closed = llm_fail_closed

    # ------------------------------------------------------------------
    # Public validation API
    # ------------------------------------------------------------------

    def validate_prompt(self, text: str) -> ValidationResult:
        """Validate prompt text with a low-latency path."""
        request_start = time.perf_counter()
        if len(text) > self.max_prompt_chars:
            return self._reject_oversized_prompt(text, request_start)

        with self._request_decode_budget():
            return self._validate_prompt_scanned(text, request_start)

    def _validate_prompt_scanned(
        self, text: str, request_start: float
    ) -> ValidationResult:
        scan = self._scan_text(
            text,
            deep=False,
            max_candidates=self.max_decode_candidates_prompt,
            run_semantic=self.semantic_check_in_prompt,
        )
        stage_latencies_ms = dict(scan.stage_latencies_ms)
        detection_reasons, incomplete, llm_status = self._judge_if_allowed(
            text,
            scan.detection_reasons,
            scan.incomplete_reasons,
            stage_latencies_ms,
            normalized=scan.normalized_detection,
            plaintexts=scan.decoded_plaintexts,
        )
        stage_latencies_ms["total"] = (time.perf_counter() - request_start) * 1000.0
        return self._finalize(
            route="prompt",
            detection_reasons=detection_reasons,
            incomplete_reasons=incomplete,
            normalization_notes=scan.normalization_notes,
            matched_terms=scan.matched_terms,
            normalized_text=scan.normalized_audit,
            normalized_detection_text=scan.normalized_detection,
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=scan.semantic_similarity,
            chunks_scanned=1,
            llm_judge_status=llm_status,
            semantic_unavailable=scan.semantic_unavailable,
        )

    def validate_document(self, text: str) -> ValidationResult:
        """Validate document text with deeper, chunked analysis."""
        request_start = time.perf_counter()
        source, truncated = self._bounded_document_text(text)
        chunks = list(self._iter_document_chunks(source))
        with self._request_decode_budget():
            agg, stage_latencies_ms, chunks_scanned, remainder = (
                self._scan_document_chunks_sync(chunks)
            )
            incomplete = self._document_incomplete_reasons(
                agg, truncated=truncated, remaining_chunks=remainder
            )
            return self._finalize_document(
                route="document",
                text=text,
                request_start=request_start,
                agg=agg,
                stage_latencies_ms=stage_latencies_ms,
                chunks_scanned=chunks_scanned,
                incomplete=incomplete,
            )

    async def validate_document_async(
        self, text: str, max_concurrency: int = 4
    ) -> ValidationResult:
        """Asynchronous document validation using parallel chunk analysis.

        Preserves deterministic behavior by selecting the earliest malicious
        chunk index as the final hit.
        """
        request_start = time.perf_counter()
        source, truncated = self._bounded_document_text(text)
        chunks = list(self._iter_document_chunks(source))
        if not chunks:
            return self.validate_document(text)

        with self._request_decode_budget():
            concurrency = max(1, max_concurrency)
            indexed_results: List[Tuple[int, _ScanResult]] = []
            for batch_start in range(0, len(chunks), concurrency):
                batch = chunks[batch_start : batch_start + concurrency]
                tasks = [
                    asyncio.to_thread(self._scan_document_chunk, chunk) for chunk in batch
                ]
                batch_results = await asyncio.gather(*tasks)
                for offset, result in enumerate(batch_results):
                    indexed_results.append((batch_start + offset, result))
                if any(result.detection_reasons for result in batch_results):
                    break
            indexed_results.sort(key=lambda item: item[0])

            agg = _Aggregator()
            stage_latencies_ms = {name: 0.0 for name in _STAGE_NAMES}
            chunks_scanned = 0
            hit_index: Optional[int] = None
            for index, scan in indexed_results:
                chunks_scanned += 1
                agg.add(scan)
                for name in _STAGE_NAMES:
                    stage_latencies_ms[name] = max(
                        stage_latencies_ms[name], scan.stage_latencies_ms.get(name, 0.0)
                    )
                if scan.detection_reasons:
                    hit_index = index
                    break
            remaining = 0
            if hit_index is not None:
                remaining = max(0, len(chunks) - hit_index - 1)
            elif chunks_scanned < len(chunks):
                remaining = len(chunks) - chunks_scanned
            incomplete = self._document_incomplete_reasons(
                agg, truncated=truncated, remaining_chunks=remaining
            )
            return self._finalize_document(
                route="document_async",
                text=text,
                request_start=request_start,
                agg=agg,
                stage_latencies_ms=stage_latencies_ms,
                chunks_scanned=chunks_scanned,
                incomplete=incomplete,
            )

    async def validate_document_non_blocking(self, text: str) -> ValidationResult:
        """Run sync document validation in a worker thread (FastAPI-safe)."""
        return await asyncio.to_thread(self.validate_document, text)

    @contextmanager
    def _request_decode_budget(self) -> Iterator[None]:
        token = self._decoder.bind_request_budget()
        try:
            yield
        finally:
            self._decoder.reset_request_budget(token)

    def _bounded_document_text(self, text: str) -> Tuple[str, bool]:
        if len(text) > self.max_document_chars:
            return text[: self.max_document_chars], True
        return text, False

    def _scan_document_chunks_sync(
        self, chunks: List[str]
    ) -> Tuple[_Aggregator, Dict[str, float], int, int]:
        agg = _Aggregator()
        stage_latencies_ms = {name: 0.0 for name in _STAGE_NAMES}
        chunks_scanned = 0
        remaining = 0
        for index, chunk in enumerate(chunks):
            chunks_scanned += 1
            scan = self._scan_text(
                chunk,
                deep=True,
                max_candidates=self.max_decode_candidates_document,
                run_semantic=self.semantic_check_in_document,
            )
            agg.add(scan)
            for name in _STAGE_NAMES:
                stage_latencies_ms[name] += scan.stage_latencies_ms.get(name, 0.0)
            if scan.detection_reasons:
                remaining = len(chunks) - index - 1
                break
        return agg, stage_latencies_ms, chunks_scanned, remaining

    def _document_incomplete_reasons(
        self, agg: _Aggregator, *, truncated: bool, remaining_chunks: int
    ) -> List[str]:
        incomplete = list(agg.incomplete_reasons)
        if remaining_chunks > 0:
            if agg.detection_reasons:
                incomplete.append(
                    format_incomplete(
                        IncompleteCode.DOCUMENT_EARLY_STOP,
                        "Scan stopped after a confirmed detection; "
                        + str(remaining_chunks)
                        + " later chunks were not inspected.",
                    )
                )
            else:
                incomplete.append(
                    format_incomplete(
                        IncompleteCode.DOCUMENT_EARLY_STOP,
                        str(remaining_chunks)
                        + " later chunks were not inspected.",
                    )
                )
        if truncated:
            incomplete.append(
                format_incomplete(
                    IncompleteCode.DOCUMENT_SIZE,
                    "Document exceeded max_document_chars; trailing content was not inspected.",
                )
            )
        return incomplete

    def _finalize_document(
        self,
        *,
        route: str,
        text: str,
        request_start: float,
        agg: _Aggregator,
        stage_latencies_ms: Dict[str, float],
        chunks_scanned: int,
        incomplete: List[str],
    ) -> ValidationResult:
        detection_reasons, incomplete, llm_status = self._judge_if_allowed(
            text,
            agg.detection_reasons,
            incomplete,
            stage_latencies_ms,
            normalized=(
                agg.normalized_detection_parts[-1] if agg.normalized_detection_parts else ""
            ),
            plaintexts=agg.decoded_plaintexts,
        )
        stage_latencies_ms["total"] = (time.perf_counter() - request_start) * 1000.0
        return self._finalize(
            route=route,
            detection_reasons=detection_reasons,
            incomplete_reasons=incomplete,
            normalization_notes=agg.normalization_notes,
            matched_terms=agg.matched_terms,
            normalized_text=self._build_normalized_output(agg.normalized_audit_parts),
            normalized_detection_text=self._build_normalized_output(
                agg.normalized_detection_parts
            ),
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=agg.max_semantic_similarity,
            chunks_scanned=chunks_scanned,
            llm_judge_status=llm_status,
            semantic_unavailable=agg.semantic_unavailable,
        )

    def semantic_check(self, text: str) -> Tuple[bool, bool, float]:
        """Classify text via semantic similarity. See :class:`SemanticMatcher`."""
        return self._semantic.check(text)

    # ------------------------------------------------------------------
    # Reload / diagnostics / metrics
    # ------------------------------------------------------------------

    def reload_rules(self) -> None:
        """Reload and recompile security rules without process restart."""
        self._rules.reload()
        self._semantic.reset_embeddings()
        if not self._semantic.reference_texts:
            self._semantic.reload_signatures()
        self._emit_security_log(
            level=logging.INFO,
            event="rag_validator_reload_rules",
            payload={"path": str(self._rules.rules_path), "categories": self._rules.category_count},
        )

    def reload_semantic_signatures(self) -> int:
        """Hot-reload semantic signatures from YAML without restart."""
        count = self._semantic.reload_signatures()
        self._emit_security_log(
            level=logging.INFO,
            event="rag_validator_reload_semantic_signatures",
            payload={"path": str(self._semantic.signatures_path), "count": count},
        )
        return count

    def get_semantic_status(self) -> Dict[str, Any]:
        """Expose semantic diagnostics for monitoring and threshold tuning."""
        status = self._semantic.status()
        status["semantic_check_in_prompt"] = self.semantic_check_in_prompt
        status["semantic_check_in_document"] = self.semantic_check_in_document
        return status

    def get_metrics_snapshot(self) -> Dict[str, Any]:
        """Return metrics in dictionary form for custom exporters."""
        return self._metrics.snapshot()

    def render_prometheus_metrics(self) -> str:
        """Render current counters in Prometheus text exposition format."""
        return self._metrics.render_prometheus()

    def reset_semantic_error(self) -> None:
        """Public helper to clear semantic runtime error immediately."""
        self._semantic.clear_runtime_error()

    # ------------------------------------------------------------------
    # Backward-compatible accessors (kept for external integrations/tests)
    # ------------------------------------------------------------------

    @property
    def rules_path(self) -> pathlib.Path:
        return self._rules.rules_path

    @property
    def rules(self) -> Dict[str, Any]:
        return self._rules.raw

    @property
    def compiled_patterns(self):  # noqa: ANN201 - mirrors legacy attribute
        return self._rules.compiled_patterns

    @property
    def semantic_reference_texts(self) -> List[str]:
        return self._semantic.reference_texts

    @property
    def _semantic_error_since(self) -> Optional[float]:
        return self._semantic.error_since

    @_semantic_error_since.setter
    def _semantic_error_since(self, value: Optional[float]) -> None:
        self._semantic.error_since = value

    def _set_semantic_runtime_error(self, message: str) -> None:
        self._semantic.set_runtime_error(message)

    def _has_active_semantic_runtime_error(self) -> bool:
        return self._semantic.has_active_runtime_error()

    def _safe_decode_bytes(self, data: bytes) -> Optional[str]:
        return self._decoder.safe_decode_bytes(data)

    # ------------------------------------------------------------------
    # Internal pipeline
    # ------------------------------------------------------------------

    def _scan_text(
        self, text: str, *, deep: bool, max_candidates: int, run_semantic: bool
    ) -> _ScanResult:
        """Run the full detection pipeline over a single piece of text."""
        stage_latencies_ms = {name: 0.0 for name in _STAGE_NAMES}
        detection_reasons: List[str] = []
        matched_terms: List[str] = []

        with _stage_timer(stage_latencies_ms, "normalize"):
            normalized = normalize_input_text(text)

        with _stage_timer(stage_latencies_ms, "heuristic"):
            terms, category_hits = self._heuristic_over_variants(
                normalized.detection, normalized.detection_alt
            )
            matched_terms.extend(terms)
            detection_reasons.extend(category_hits)

        incomplete_reasons: List[str] = []
        with _stage_timer(stage_latencies_ms, "decoding"):
            decoded = self._decoder.detect_encoded_payloads(
                normalized.decode_ready, deep=deep, max_candidates=max_candidates
            )
            detection_reasons.extend(decoded.reasons)
            matched_terms.extend(decoded.matched_terms)
            incomplete_reasons.extend(decoded.incomplete_reasons)

        semantic_similarity = 0.0
        semantic_unavailable = False
        if run_semantic:
            with _stage_timer(stage_latencies_ms, "semantic"):
                semantic_reasons, semantic_similarity, semantic_unavailable = (
                    self._semantic_over_texts([normalized.detection, *decoded.plaintexts])
                )
                detection_reasons.extend(semantic_reasons[0])
                incomplete_reasons.extend(semantic_reasons[1])

        return _ScanResult(
            detection_reasons=detection_reasons,
            normalization_notes=normalized.notes,
            matched_terms=matched_terms,
            normalized_detection=normalized.detection,
            normalized_audit=normalized.audit,
            semantic_similarity=semantic_similarity,
            stage_latencies_ms=stage_latencies_ms,
            decoded_plaintexts=list(decoded.plaintexts),
            incomplete_reasons=incomplete_reasons,
            semantic_unavailable=semantic_unavailable,
        )

    def _heuristic_over_variants(
        self, detection: str, detection_alt: str
    ) -> Tuple[List[str], List[str]]:
        """Run heuristics over both detection variants and union the findings.

        Punctuation evasion is ambiguous: ``i.g.n.o.r.e`` must be fused while
        ``ignore.previous`` must be split. Scanning both the fused and the
        space-separated normalization closes both gaps without regressing either.
        """
        terms, reasons = self._rules.apply_heuristic_rules(detection)
        if detection_alt != detection:
            alt_terms, alt_reasons = self._rules.apply_heuristic_rules(detection_alt)
            terms = [*terms, *alt_terms]
            reasons = [*reasons, *alt_reasons]
        return terms, reasons

    def _scan_decoded_text(self, text: str) -> Tuple[List[str], List[str]]:
        """Heuristic scan for decoded payloads, applying anti-evasion normalization.

        Decoded content can itself be obfuscated (leetspeak, homoglyphs,
        interleaved punctuation). Normalizing it before matching prevents an
        attacker from smuggling an obfuscated payload past the heuristics by
        wrapping it in an encoding layer.
        """
        normalized = normalize_input_text(text)
        return self._heuristic_over_variants(normalized.detection, normalized.detection_alt)

    def _judge_if_allowed(
        self,
        text: str,
        detection_reasons: List[str],
        incomplete_reasons: List[str],
        stage_latencies_ms: Dict[str, float],
        *,
        normalized: str = "",
        plaintexts: Optional[Sequence[str]] = None,
    ) -> Tuple[List[str], List[str], str]:
        """Call the judge only when heuristics allowed a complete scan.

        The judge sees the normalized text and any decoded payloads, not only
        the raw string. A transport failure is INCOMPLETE when ``llm_fail_closed``.
        """
        if self._llm_judge is None:
            stage_latencies_ms.setdefault("llm", 0.0)
            return detection_reasons, incomplete_reasons, "disabled"
        if detection_reasons or incomplete_reasons:
            stage_latencies_ms.setdefault("llm", 0.0)
            return detection_reasons, incomplete_reasons, "skipped"
        judge_text = self._text_for_judge(text, normalized, plaintexts or ())
        with _stage_timer(stage_latencies_ms, "llm"):
            judged = self._invoke_judge(judge_text)
        if judged.reason:
            return [*detection_reasons, judged.reason], incomplete_reasons, "ok"
        if judged.transport_failed:
            if self.llm_fail_closed:
                return (
                    detection_reasons,
                    [
                        *incomplete_reasons,
                        format_incomplete(
                            IncompleteCode.JUDGE_TRANSPORT,
                            "LLM judge unavailable and fail-closed policy is active.",
                        ),
                    ],
                    "failed",
                )
            return detection_reasons, incomplete_reasons, "failed"
        return detection_reasons, incomplete_reasons, "ok"

    def _invoke_judge(self, text: str) -> JudgeResult:
        """Prefer a per-request JudgeResult; wrap older classify() adapters."""
        detailed = getattr(self._llm_judge, "classify_detailed", None)
        if callable(detailed):
            result = detailed(text)
            if isinstance(result, JudgeResult):
                return result
        judge = self._llm_judge
        if judge is None:
            return JudgeResult(
                reason=None, transport_failed=False, classification="unavailable"
            )
        reason = judge.classify(text)
        failed = bool(getattr(judge, "transport_failed", False))
        if reason:
            return JudgeResult(
                reason=str(reason), transport_failed=False, classification="malicious"
            )
        if failed:
            return JudgeResult(
                reason=None, transport_failed=True, classification="unavailable"
            )
        return JudgeResult(reason=None, transport_failed=False, classification="benign")

    def _text_for_judge(
        self, original: str, normalized: str, plaintexts: Sequence[str]
    ) -> str:
        """Put recovered text first so the judge's clip still contains it."""
        parts: List[str] = []
        for piece in (normalized, *plaintexts[:4], *plaintexts[-4:]):
            clip = piece.strip()
            if clip and clip not in parts:
                parts.append(clip[:1500])
        original_clip = original.strip()
        if original_clip and original_clip not in parts:
            parts.append(original_clip[:1500])
        if not parts:
            return original
        return "\n".join(parts)[:2500]

    def _semantic_over_texts(
        self, texts: Sequence[str]
    ) -> Tuple[Tuple[List[str], List[str]], float, bool]:
        """Score the detection text and a few decoded payloads. Keep the max."""
        if not self._semantic.enabled:
            return ([], []), 0.0, False
        detections: List[str] = []
        incomplete: List[str] = []
        best = 0.0
        seen: set[str] = set()
        checked = 0
        unavailable = False
        for text in texts:
            folded = normalize_input_text(text).detection.strip()
            if not folded or folded in seen or checked >= 8:
                continue
            seen.add(folded)
            checked += 1
            item_hits, item_incomplete, similarity, item_unavail = self._semantic_reasons(
                folded
            )
            detections.extend(item_hits)
            incomplete.extend(item_incomplete)
            unavailable = unavailable or item_unavail
            best = max(best, similarity)
        return (detections, incomplete), best, unavailable

    def _semantic_reasons(
        self, text: str
    ) -> Tuple[List[str], List[str], float, bool]:
        """Run semantic check and translate the outcome into reason messages."""
        hit, error, similarity = self._semantic.check(text)
        detections: List[str] = []
        incomplete: List[str] = []
        unavailable = False
        if hit:
            detections.append("Semantic check flagged potentially malicious content.")
        if error and self.semantic_fail_closed:
            incomplete.append(
                format_incomplete(
                    IncompleteCode.SEMANTIC_UNAVAILABLE,
                    "Semantic check failed and fail-closed policy is active.",
                )
            )
            unavailable = True
        if self.semantic_fail_closed and self._semantic.has_active_runtime_error() and not hit:
            incomplete.append(
                format_incomplete(
                    IncompleteCode.SEMANTIC_UNAVAILABLE,
                    "Semantic check unavailable and fail-closed policy is active.",
                )
            )
            unavailable = True
        return detections, incomplete, similarity, unavailable

    def _scan_document_chunk(self, chunk: str) -> _ScanResult:
        """Analyze a single document chunk (sync helper for the async path)."""
        return self._scan_text(
            chunk,
            deep=True,
            max_candidates=self.max_decode_candidates_document,
            run_semantic=self.semantic_check_in_document,
        )

    def _finalize(
        self,
        *,
        route: str,
        detection_reasons: List[str],
        incomplete_reasons: List[str],
        normalization_notes: List[str],
        matched_terms: List[str],
        normalized_text: str,
        normalized_detection_text: str,
        stage_latencies_ms: Dict[str, float],
        semantic_similarity: float,
        chunks_scanned: int,
        llm_judge_status: str = "disabled",
        semantic_unavailable: bool = False,
    ) -> ValidationResult:
        """Deduplicate findings, score risk, log/record metrics and build result."""
        unique_detection = sorted(set(detection_reasons))
        unique_incomplete = sorted(set(incomplete_reasons))
        unique_notes = sorted(set(normalization_notes))
        all_reasons = sorted(set(unique_detection + unique_incomplete + unique_notes))
        unique_terms = sorted(set(matched_terms))
        risk_score = self._rules.compute_risk_score(unique_detection, unique_terms)
        if unique_detection:
            status = ScanStatus.BLOCKED
            scan_complete = not unique_incomplete
        elif unique_incomplete:
            status = ScanStatus.INCOMPLETE
            scan_complete = False
        else:
            status = ScanStatus.SAFE
            scan_complete = True
        is_safe = status == ScanStatus.SAFE

        self._log_validation_event(
            route=route,
            is_safe=is_safe,
            status=status,
            scan_complete=scan_complete,
            risk_score=risk_score,
            detection_reasons=unique_detection,
            incomplete_reasons=unique_incomplete,
            normalization_notes=unique_notes,
            matched_terms=unique_terms,
            stage_latencies_ms=stage_latencies_ms,
            chunks_scanned=chunks_scanned,
            llm_judge_status=llm_judge_status,
        )
        self._metrics.record(
            route=route,
            detection_reasons=unique_detection,
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=semantic_similarity,
            status=status,
            incomplete_reasons=unique_incomplete,
            llm_judge_status=llm_judge_status,
            semantic_unavailable=semantic_unavailable,
        )
        return ValidationResult(
            is_safe=is_safe,
            status=status,
            scan_complete=scan_complete,
            reasons=all_reasons,
            detection_reasons=unique_detection,
            incomplete_reasons=unique_incomplete,
            normalization_notes=unique_notes,
            matched_terms=unique_terms,
            normalized_text=normalized_text,
            normalized_detection_text=normalized_detection_text,
            risk_score=risk_score,
            stage_latencies_ms=stage_latencies_ms,
            llm_judge_status=llm_judge_status,
        )

    def _reject_oversized_prompt(
        self, text: str, request_start: float
    ) -> ValidationResult:
        """Build the early-rejection result for prompts over the size limit."""
        stage_latencies_ms = {"total": (time.perf_counter() - request_start) * 1000.0}
        incomplete = [
            format_incomplete(
                IncompleteCode.PROMPT_SIZE,
                "Prompt rejected due to size limit. Received "
                + str(len(text))
                + " chars, limit is "
                + str(self.max_prompt_chars)
                + ".",
            )
        ]
        self._metrics.record(
            route="prompt",
            detection_reasons=[],
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=0.0,
            status=ScanStatus.INCOMPLETE,
            incomplete_reasons=incomplete,
        )
        self._log_validation_event(
            route="prompt",
            is_safe=False,
            status=ScanStatus.INCOMPLETE,
            scan_complete=False,
            risk_score=0.0,
            detection_reasons=[],
            incomplete_reasons=incomplete,
            normalization_notes=[],
            matched_terms=[],
            stage_latencies_ms=stage_latencies_ms,
            chunks_scanned=0,
            llm_judge_status="disabled",
        )
        truncated = text[: self.max_prompt_chars]
        return ValidationResult(
            is_safe=False,
            status=ScanStatus.INCOMPLETE,
            scan_complete=False,
            reasons=incomplete,
            detection_reasons=[],
            incomplete_reasons=incomplete,
            normalization_notes=[],
            matched_terms=[],
            normalized_text=truncated,
            normalized_detection_text=truncated,
            risk_score=0.0,
            stage_latencies_ms=stage_latencies_ms,
            llm_judge_status="disabled",
        )

    def _build_normalized_output(self, chunks: List[str]) -> str:
        """Build bounded normalized output from scanned chunks."""
        if not chunks:
            return ""
        output = "\n".join(chunks)
        if len(output) > self.max_result_normalized_chars:
            return output[: self.max_result_normalized_chars] + "\n...[truncated]"
        return output

    def _iter_document_chunks(self, text: str) -> Iterator[str]:
        """Yield overlapping char-based chunks for large document validation."""
        if not text:
            return
        chunk_size = max(1, self.document_chunk_chars)
        overlap = max(0, min(self.document_chunk_overlap_chars, chunk_size - 1))
        step = chunk_size - overlap
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            yield text[start:end]
            start += step

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_validation_event(
        self,
        route: str,
        is_safe: bool,
        risk_score: float,
        detection_reasons: List[str],
        normalization_notes: List[str],
        matched_terms: List[str],
        stage_latencies_ms: Dict[str, float],
        chunks_scanned: int,
        *,
        status: str = ScanStatus.SAFE,
        scan_complete: bool = True,
        incomplete_reasons: Optional[List[str]] = None,
        llm_judge_status: str = "disabled",
    ) -> None:
        """Emit a structured security event for SIEM/log pipelines."""
        incomplete = list(incomplete_reasons or [])
        self._emit_security_log(
            level=logging.INFO if is_safe else logging.WARNING,
            event="rag_validator_event",
            payload={
                "route": route,
                "is_safe": is_safe,
                "status": status,
                "scan_complete": scan_complete,
                "risk_score": round(risk_score, 4),
                "chunks_scanned": chunks_scanned,
                "detection_count": len(detection_reasons),
                "incomplete_count": len(incomplete),
                "normalization_count": len(normalization_notes),
                "matched_terms_count": len(matched_terms),
                "detection_reasons": detection_reasons,
                "incomplete_reasons": incomplete,
                "normalization_notes": normalization_notes,
                "matched_terms": matched_terms,
                "llm_judge_status": llm_judge_status,
                "stage_latencies_ms": {
                    name: stage_latencies_ms.get(name, 0.0)
                    for name in ("total", *_STAGE_NAMES)
                },
            },
        )

    def _emit_security_log(self, level: int, event: str, payload: Dict[str, Any]) -> None:
        """Emit logs as JSON (or plain key-value fallback)."""
        if self.structured_json_logs:
            record = {"event": event, **payload}
            self.logger.log(level, json.dumps(record, ensure_ascii=False, sort_keys=True))
            return
        self.logger.log(level, "%s %s", event, payload)


@dataclass
class _Aggregator:
    """Accumulates per-chunk scan results into final document-level findings."""

    detection_reasons: List[str] = field(default_factory=list)
    normalization_notes: List[str] = field(default_factory=list)
    matched_terms: List[str] = field(default_factory=list)
    normalized_audit_parts: List[str] = field(default_factory=list)
    normalized_detection_parts: List[str] = field(default_factory=list)
    decoded_plaintexts: List[str] = field(default_factory=list)
    max_semantic_similarity: float = 0.0
    incomplete_reasons: List[str] = field(default_factory=list)
    semantic_unavailable: bool = False

    def add(self, scan: _ScanResult) -> None:
        self.detection_reasons.extend(scan.detection_reasons)
        self.incomplete_reasons.extend(scan.incomplete_reasons)
        self.normalization_notes.extend(scan.normalization_notes)
        self.matched_terms.extend(scan.matched_terms)
        self.normalized_audit_parts.append(scan.normalized_audit)
        self.normalized_detection_parts.append(scan.normalized_detection)
        self.semantic_unavailable = self.semantic_unavailable or scan.semantic_unavailable
        for plaintext in scan.decoded_plaintexts:
            if plaintext not in self.decoded_plaintexts and len(self.decoded_plaintexts) < 32:
                self.decoded_plaintexts.append(plaintext)
        self.max_semantic_similarity = max(self.max_semantic_similarity, scan.semantic_similarity)


__all__ = ["RAGValidator", "RulesLoadError", "ScanStatus", "ValidationResult"]
