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
    RulesLoadError,
    SemanticSimilarityIndex,
    ValidationResult,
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
        self._decoder = PayloadDecoder(
            heuristic_scan=self._scan_decoded_text,
            decoding_max_depth=decoding_max_depth,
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

        scan = self._scan_text(
            text,
            deep=False,
            max_candidates=self.max_decode_candidates_prompt,
            run_semantic=self.semantic_check_in_prompt,
        )
        stage_latencies_ms = dict(scan.stage_latencies_ms)
        detection_reasons = self._judge_if_allowed(
            text,
            scan.detection_reasons,
            stage_latencies_ms,
            normalized=scan.normalized_detection,
            plaintexts=scan.decoded_plaintexts,
        )
        stage_latencies_ms["total"] = (time.perf_counter() - request_start) * 1000.0
        return self._finalize(
            route="prompt",
            detection_reasons=detection_reasons,
            normalization_notes=scan.normalization_notes,
            matched_terms=scan.matched_terms,
            normalized_text=scan.normalized_audit,
            normalized_detection_text=scan.normalized_detection,
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=scan.semantic_similarity,
            chunks_scanned=1,
        )

    def validate_document(self, text: str) -> ValidationResult:
        """Validate document text with deeper, chunked analysis."""
        request_start = time.perf_counter()
        agg = _Aggregator()
        stage_latencies_ms = {name: 0.0 for name in _STAGE_NAMES}
        chunks_scanned = 0

        for chunk in self._iter_document_chunks(text):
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
            # Early stop: once any chunk is flagged we stop scanning to keep
            # ingestion throughput high.
            if scan.detection_reasons:
                break

        detection_reasons = self._judge_if_allowed(
            text,
            agg.detection_reasons,
            stage_latencies_ms,
            normalized=agg.normalized_detection_parts[-1] if agg.normalized_detection_parts else "",
            plaintexts=agg.decoded_plaintexts,
        )
        stage_latencies_ms["total"] = (time.perf_counter() - request_start) * 1000.0
        return self._finalize(
            route="document",
            detection_reasons=detection_reasons,
            normalization_notes=agg.normalization_notes,
            matched_terms=agg.matched_terms,
            normalized_text=self._build_normalized_output(agg.normalized_audit_parts),
            normalized_detection_text=self._build_normalized_output(agg.normalized_detection_parts),
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=agg.max_semantic_similarity,
            chunks_scanned=chunks_scanned,
        )

    async def validate_document_async(
        self, text: str, max_concurrency: int = 4
    ) -> ValidationResult:
        """Asynchronous document validation using parallel chunk analysis.

        Preserves deterministic behavior by selecting the earliest malicious
        chunk index as the final hit.
        """
        request_start = time.perf_counter()
        chunks = list(self._iter_document_chunks(text))
        if not chunks:
            return self.validate_document(text)

        concurrency = max(1, max_concurrency)
        indexed_results: List[Tuple[int, _ScanResult]] = []
        for batch_start in range(0, len(chunks), concurrency):
            batch = chunks[batch_start : batch_start + concurrency]
            tasks = [asyncio.to_thread(self._scan_document_chunk, chunk) for chunk in batch]
            batch_results = await asyncio.gather(*tasks)
            for offset, result in enumerate(batch_results):
                indexed_results.append((batch_start + offset, result))
            if any(result.detection_reasons for result in batch_results):
                break
        indexed_results.sort(key=lambda item: item[0])

        agg = _Aggregator()
        stage_latencies_ms = {name: 0.0 for name in _STAGE_NAMES}
        chunks_scanned = 0
        for _, scan in indexed_results:
            chunks_scanned += 1
            agg.add(scan)
            for name in _STAGE_NAMES:
                stage_latencies_ms[name] = max(
                    stage_latencies_ms[name], scan.stage_latencies_ms.get(name, 0.0)
                )
            if scan.detection_reasons:
                break

        detection_reasons = self._judge_if_allowed(
            text,
            agg.detection_reasons,
            stage_latencies_ms,
            normalized=agg.normalized_detection_parts[-1] if agg.normalized_detection_parts else "",
            plaintexts=agg.decoded_plaintexts,
        )
        stage_latencies_ms["total"] = (time.perf_counter() - request_start) * 1000.0
        return self._finalize(
            route="document_async",
            detection_reasons=detection_reasons,
            normalization_notes=agg.normalization_notes,
            matched_terms=agg.matched_terms,
            normalized_text=self._build_normalized_output(agg.normalized_audit_parts),
            normalized_detection_text=self._build_normalized_output(agg.normalized_detection_parts),
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=agg.max_semantic_similarity,
            chunks_scanned=chunks_scanned,
        )

    async def validate_document_non_blocking(self, text: str) -> ValidationResult:
        """Run sync document validation in a worker thread (FastAPI-safe)."""
        return await asyncio.to_thread(self.validate_document, text)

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

        with _stage_timer(stage_latencies_ms, "decoding"):
            decoded = self._decoder.detect_encoded_payloads(
                normalized.decode_ready, deep=deep, max_candidates=max_candidates
            )
            detection_reasons.extend(decoded.reasons)
            matched_terms.extend(decoded.matched_terms)
            if decoded.skipped_candidates and not deep:
                # A prompt is a few sentences. Over a hundred distinct encoded
                # blobs in one is padding meant to push a payload past the cap.
                # Fail closed on the prompt surface. Documents only record it.
                detection_reasons.append(
                    "Encoded-payload density exceeded the prompt decode cap; "
                    f"{decoded.skipped_candidates} candidates were not decoded."
                )
            elif decoded.skipped_candidates:
                normalized.notes.append(
                    f"Decode cap reached; {decoded.skipped_candidates} encoded "
                    "candidates were not decoded."
                )

        semantic_similarity = 0.0
        if run_semantic:
            with _stage_timer(stage_latencies_ms, "semantic"):
                semantic_reasons, semantic_similarity = self._semantic_over_texts(
                    [normalized.detection, *decoded.plaintexts]
                )
                detection_reasons.extend(semantic_reasons)

        return _ScanResult(
            detection_reasons=detection_reasons,
            normalization_notes=normalized.notes,
            matched_terms=matched_terms,
            normalized_detection=normalized.detection,
            normalized_audit=normalized.audit,
            semantic_similarity=semantic_similarity,
            stage_latencies_ms=stage_latencies_ms,
            decoded_plaintexts=list(decoded.plaintexts),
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
        stage_latencies_ms: Dict[str, float],
        *,
        normalized: str = "",
        plaintexts: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Call the judge only when heuristics allowed the text.

        The judge sees the normalized text and any decoded payloads, not only
        the raw string. A transport failure blocks when ``llm_fail_closed``.
        """
        if detection_reasons or self._llm_judge is None:
            stage_latencies_ms.setdefault("llm", 0.0)
            return detection_reasons
        judge_text = self._text_for_judge(text, normalized, plaintexts or ())
        with _stage_timer(stage_latencies_ms, "llm"):
            reason = self._llm_judge.classify(judge_text)
        if reason:
            return [*detection_reasons, reason]
        if self.llm_fail_closed and getattr(self._llm_judge, "transport_failed", False):
            return [
                *detection_reasons,
                "LLM judge unavailable and fail-closed policy is active.",
            ]
        return detection_reasons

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

    def _semantic_over_texts(self, texts: Sequence[str]) -> Tuple[List[str], float]:
        """Score the detection text and a few decoded payloads. Keep the max."""
        if not self._semantic.enabled:
            return [], 0.0
        reasons: List[str] = []
        best = 0.0
        seen: set[str] = set()
        checked = 0
        for text in texts:
            folded = normalize_input_text(text).detection.strip()
            if not folded or folded in seen or checked >= 8:
                continue
            seen.add(folded)
            checked += 1
            item_reasons, similarity = self._semantic_reasons(folded)
            reasons.extend(item_reasons)
            best = max(best, similarity)
        return reasons, best

    def _semantic_reasons(self, text: str) -> Tuple[List[str], float]:
        """Run semantic check and translate the outcome into reason messages."""
        hit, error, similarity = self._semantic.check(text)
        reasons: List[str] = []
        if hit:
            reasons.append("Semantic check flagged potentially malicious content.")
        if error and self.semantic_fail_closed:
            reasons.append("Semantic check failed and fail-closed policy is active.")
        if self.semantic_fail_closed and self._semantic.has_active_runtime_error() and not hit:
            reasons.append("Semantic check unavailable and fail-closed policy is active.")
        return reasons, similarity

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
        normalization_notes: List[str],
        matched_terms: List[str],
        normalized_text: str,
        normalized_detection_text: str,
        stage_latencies_ms: Dict[str, float],
        semantic_similarity: float,
        chunks_scanned: int,
    ) -> ValidationResult:
        """Deduplicate findings, score risk, log/record metrics and build result."""
        unique_detection = sorted(set(detection_reasons))
        unique_notes = sorted(set(normalization_notes))
        all_reasons = sorted(set(unique_detection + unique_notes))
        unique_terms = sorted(set(matched_terms))
        risk_score = self._rules.compute_risk_score(unique_detection, unique_terms)
        is_safe = not unique_detection

        self._log_validation_event(
            route=route,
            is_safe=is_safe,
            risk_score=risk_score,
            detection_reasons=unique_detection,
            normalization_notes=unique_notes,
            matched_terms=unique_terms,
            stage_latencies_ms=stage_latencies_ms,
            chunks_scanned=chunks_scanned,
        )
        self._metrics.record(
            route=route,
            detection_reasons=unique_detection,
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=semantic_similarity,
        )
        return ValidationResult(
            is_safe=is_safe,
            reasons=all_reasons,
            detection_reasons=unique_detection,
            normalization_notes=unique_notes,
            matched_terms=unique_terms,
            normalized_text=normalized_text,
            normalized_detection_text=normalized_detection_text,
            risk_score=risk_score,
            stage_latencies_ms=stage_latencies_ms,
        )

    def _reject_oversized_prompt(
        self, text: str, request_start: float
    ) -> ValidationResult:
        """Build the early-rejection result for prompts over the size limit."""
        stage_latencies_ms = {"total": (time.perf_counter() - request_start) * 1000.0}
        detection = ["Prompt rejected due to size limit."]
        self._metrics.record(
            route="prompt",
            detection_reasons=detection,
            stage_latencies_ms=stage_latencies_ms,
            semantic_similarity=0.0,
        )
        self._log_validation_event(
            route="prompt",
            is_safe=False,
            risk_score=1.0,
            detection_reasons=detection,
            normalization_notes=[],
            matched_terms=[],
            stage_latencies_ms=stage_latencies_ms,
            chunks_scanned=0,
        )
        truncated = text[: self.max_prompt_chars]
        return ValidationResult(
            is_safe=False,
            reasons=[
                "Prompt rejected due to size limit. "
                f"Received {len(text)} chars, limit is {self.max_prompt_chars}."
            ],
            detection_reasons=detection,
            normalization_notes=[],
            matched_terms=[],
            normalized_text=truncated,
            normalized_detection_text=truncated,
            risk_score=1.0,
            stage_latencies_ms=stage_latencies_ms,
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
    ) -> None:
        """Emit a structured security event for SIEM/log pipelines."""
        self._emit_security_log(
            level=logging.INFO if is_safe else logging.WARNING,
            event="rag_validator_event",
            payload={
                "route": route,
                "is_safe": is_safe,
                "risk_score": round(risk_score, 4),
                "chunks_scanned": chunks_scanned,
                "detection_count": len(detection_reasons),
                "normalization_count": len(normalization_notes),
                "matched_terms_count": len(matched_terms),
                "detection_reasons": detection_reasons,
                "normalization_notes": normalization_notes,
                "matched_terms": matched_terms,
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

    def add(self, scan: _ScanResult) -> None:
        self.detection_reasons.extend(scan.detection_reasons)
        self.normalization_notes.extend(scan.normalization_notes)
        self.matched_terms.extend(scan.matched_terms)
        self.normalized_audit_parts.append(scan.normalized_audit)
        self.normalized_detection_parts.append(scan.normalized_detection)
        for plaintext in scan.decoded_plaintexts:
            if plaintext not in self.decoded_plaintexts and len(self.decoded_plaintexts) < 32:
                self.decoded_plaintexts.append(plaintext)
        self.max_semantic_similarity = max(self.max_semantic_similarity, scan.semantic_similarity)


__all__ = ["RAGValidator", "RulesLoadError", "ValidationResult"]
