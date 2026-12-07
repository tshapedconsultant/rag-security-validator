# Architecture and Operations Guide

This document provides an in-depth explanation of internal design, threat-model mapping, tuning strategy, and operational hardening for `rag_security_validator`.

---

## 1) Threat Model Mapping

The validator is designed for a RAG system where malicious inputs may enter from:

- user prompts (interactive runtime),
- retrieved passages from untrusted corpora,
- ingestion sources (PDF/HTML/markdown dumps, crawled content).

### Primary attack classes covered

- **Prompt injection (direct/indirect):** instructions attempting to override policy.
- **Jailbreak attempts:** role manipulation and safety bypass language.
- **Exfiltration intent:** attempts to reveal hidden prompts, secrets, credentials.
- **Obfuscation tactics:** zero-width chars, leetspeak, punctuation splitting.
- **Encoded payload smuggling:** malicious strings hidden in Base64/Hex/URL encoding.

### Secondary concern covered

- **Resource exhaustion / DoS:** oversized prompts and excessive decode attempts.

### Placement in a RAG pipeline

```
User prompt  ──validate_prompt──►  retrieval / generation
Untrusted doc or MCP payload text ──validate_document──►  chunk / embed / index / model window
```

This module sits **in front of** generation and **in front of** indexing. An MCP tool or resource payload is not a separate route: pass the text fields you will show the model to `validate_document`. The package does not implement an MCP client, and it does not score citations, faithfulness, or groundedness. It does not inspect model output, tool calls after an allow, or documents already stored.

### Out of scope

- Model-side policy and output filtering.
- An MCP client, server, or tool schema. A payload is scanned only after you pass its text to `validate_document`.
- Citation support, faithfulness, and groundedness.
- Authorization of downstream tools.
- Provenance of retrieved passages (treat retrieved text as untrusted; that is why the document route exists).
- Independent red-team sign-off.

### Failure behaviour

| Failure | Default |
|---------|---------|
| Heuristic miss (paraphrase with no grammar) | Residual allow, unless semantic or LLM judge is on. |
| Semantic runtime error, `semantic_fail_closed=True` | Block. |
| LLM judge not configured | Heuristic verdict stands. No network call. |
| LLM judge timeout / parse error, `llm_fail_closed=True` (default) | Blocks. |
| LLM judge timeout / parse error, `llm_fail_closed=False` | Heuristic verdict stands. |
| Decode-cap exceeded on prompt | Fail-closed: refuse the prompt. |

### Data, logs, and who changes rules

- **Data:** the submitted string only. Prompt path caps length; document path chunks.
- **Logs:** `rag_validator_event` / `rag_validator_block` JSON (route, reasons, matched terms, risk, stage latencies).
- **Rules:** YAML in version control. Anyone who can edit those files and reload (or restart) changes detection. Peer-review rule diffs.

### Residual risk that is accepted

A paraphrase with no instruction verb near a target can pass heuristics. That is documented, tested as residual in the demo, and is the reason for the optional semantic layer and LLM judge.

---

## 2) End-to-End Flow

The module has two routes:

- `validate_prompt(text)` for low latency.
- `validate_document(text)` for deeper ingestion checks.

### Prompt flow

1. Prompt length guard.
2. Normalization (invisible chars + anti-evasion transforms).
3. Heuristic keyword/category matching.
4. Encoded payload extraction + decoding + re-match.
5. Optional semantic check (if enabled for prompt path).

### Document flow

1. Chunk the full document with overlap.
2. Apply the same detection pipeline to each chunk.
3. Stop at first malicious hit (early stop).

This architecture balances throughput and coverage for large ingestion workloads.

---

## 3) Why Chunking Matters

Validating a full large document as one string can cause:

- high RAM pressure,
- long regex scans,
- CPU spikes from decode attempts.

Chunking improves:

- memory locality,
- controllable latency,
- fast fail behavior (stop on first match).

### Boundary safety

Chunk overlap reduces boundary misses where a malicious phrase is split between adjacent chunks.

---

## 4) Normalization Strategy and Trade-offs

Normalization is intentionally aggressive in heuristic mode to reduce evasion success:

- remove zero-width chars (`\u200B`, `\u200C`, `\u200D`, `\uFEFF`),
- convert common leetspeak substitutions,
- collapse punctuation inserted between alphanumeric segments.

The validator now keeps two normalized representations:

- `normalized_detection_text`: aggressive normalization used by detectors.
- `normalized_text`: conservative normalization for audit and operator review.

### Trade-off

Aggressive normalization can distort unrelated benign content. Keeping a separate audit-normalized output prevents operator confusion while preserving strong detection.

### Important implementation detail

Encoded payload detection uses a decode-ready text path (zero-width stripped only), so normalization does not corrupt Base64/Hex candidates before decoding.

---

## 5) Encoded Payload Detection Strategy

The validator:

1. identifies candidate strings via regex patterns,
2. attempts safe decoding,
3. filters binary-like outputs,
4. re-runs heuristic rules on decoded text.

### Supported encodings

- Base64
- Hexadecimal
- URL encoding (`%xx`)

### DoS controls

- cap decode candidate count for prompt and document modes independently.

---

## 6) Semantic Layer Design

Semantic mode is optional and lazy-loaded.

### Rationale

Keyword matching alone misses paraphrased attacks. Semantic similarity closes this gap by comparing the incoming text vector against known attack signatures.

### Current behavior

- model loaded only when semantic check is actually invoked,
- loads signatures from `semantic_signatures.yaml` (fallback to defaults),
- compares cosine similarity to curated signature embeddings,
- blocks on threshold crossing.
- supports runtime error TTL (`semantic_error_ttl_seconds`) and manual reset.

### Failure mode

Semantic runtime behavior is policy-driven:

- `semantic_fail_closed=True` (default): semantic failures produce a block reason.
- `semantic_fail_closed=False`: fallback to heuristic-only behavior.

---

## 7) Configuration Guide

Critical constructor settings:

- `max_prompt_chars`
  - protection against oversized prompt DoS.
- `document_chunk_chars`, `document_chunk_overlap_chars`
  - ingestion scalability and boundary safety.
- `max_decode_candidates_prompt`, `max_decode_candidates_document`
  - CPU usage guardrails.
- `semantic_enabled`, `semantic_check_in_prompt`, `semantic_check_in_document`
  - semantic usage toggles.
- `semantic_similarity_threshold`
  - precision/recall balance for semantic blocking.
- `semantic_signatures_path`
  - external semantic signatures source.
- `structured_json_logs`
  - emit JSON events ready for SIEM parsers.

### Suggested baselines

- Small chat app:
  - prompt limit: 4000
  - semantic in prompt: off
- High-risk assistant:
  - prompt limit: 4000
  - semantic in prompt: on
  - threshold: 0.82-0.86
- Heavy ingestion service:
  - chunk size: 6000-12000
  - overlap: 200-500
  - decode cap doc: 100-300

---

## 8) Observability and Incident Response

Log these fields for every blocked event:

- validation route (`prompt` / `document`),
- `is_safe`,
- reasons,
- matched terms,
- request/document id,
- tenant id/user id (if applicable),
- latency and chunk index (for document route).

The module emits structured JSON logs through:

- `rag_validator_event`
- `rag_validator_block`
- `rag_validator_reload_rules`
- `rag_validator_reload_semantic_signatures`

### Security metrics to track

- block rate per category,
- top recurring terms,
- false positive review outcomes,
- mean, p95 and p99 validator latency,
- semantic trigger rate vs heuristic trigger rate.

The module exposes Prometheus-ready text with:

- `rag_validator_requests_total`
- `rag_validator_blocked_total`
- `rag_validator_latency_p99_ms`
- `rag_validator_route_requests_total{route=...}`
- `rag_validator_block_category_total{category=...}`
- `rag_validator_semantic_similarity_bucket{bucket=...}`

---

## 9) Production Integration Patterns

### A) Prompt-time gate (synchronous)

- call `validate_prompt` before retrieval or generation,
- if blocked: short-circuit response and avoid LLM call.

### B) Ingestion-time gate (batch/async)

- call `validate_document` before embedding and storage,
- quarantine and route suspicious docs to manual review queue.

For async frameworks:

- use `await validate_document_non_blocking(...)` to keep event loop responsive.
- use `await validate_document_async(..., max_concurrency=N)` for chunk parallelism.

### C) Defense-in-depth stack

Recommended layering:

1. ingress validator (this module),
2. retrieval filtering and metadata trust scoring,
3. model-side system prompt hardening,
4. output policy checks before user delivery.

---

## 10) Secure SDLC Recommendations

- Version-control YAML security rules.
- Require peer-review for rule changes.
- Maintain changelog with reason and incident references.
- Add red-team samples to regression tests.
- Run test suite in CI for every policy or code update.

---

## 11) Failure Scenarios and Mitigations

### False positive increase after rule update

Mitigation:

- rollback YAML quickly,
- tune broad patterns,
- introduce category-specific review mode before hard block.

### Latency spike in ingestion

Mitigation:

- reduce chunk size and decode caps,
- use `validate_document_non_blocking` in async handlers,
- tune `validate_document_async` concurrency for CPU budget,
- profile high-cost patterns.

### Semantic dependency missing in deployment

Mitigation:

- install `sentence-transformers`,
- or keep semantic disabled and rely on heuristics.

---

## 12) Circuit Breaker Sidecar (Control Plane)

`mock_circuit_breaker.py` is an out-of-band **observer** that consumes the
validator's structured JSON logs (`rag_validator_event` with `is_safe=False`)
and simulates enterprise HA + GitOps controls. It never sits in the request
hot-path; the data plane (`validator.py`) stays fast and independent.

```
validator.py  ──JSON logs──►  circuit breaker sidecar
(data plane)   (SIEM ingest)   (control plane)
```

### Pipeline

1. **Ingest** — `ingest_log_stream` parses logs into `RejectedAttackLog` and
   derives a SIEM **typology** (`semantic_jailbreak`, `encoding_evasion`,
   `heuristic_injection`, `payload_oversize`, `generic_block`).
2. **Correlate** — `SlidingWindowCircuitBreaker` keeps a per-typology sliding
   window and a real state machine.
3. **Contain** — on trip, a shadow ban is persisted to `shadow_ban_cache.json`
   (a local Redis stand-in) by `ShadowBanCache`.
4. **Remediate** — a mock GitOps Pull Request proposes promoting the signature
   into `semantic_signatures.yaml`, gated by a fail-closed human approval step.

### State machine (per typology)

The breaker is a standard circuit breaker, tracked **independently per
typology** so one attack class tripping does not blind the others:

```
CLOSED    --( >max_attacks within window_seconds )-->  OPEN
OPEN      --( recovery_seconds elapsed )-------------> HALF_OPEN
HALF_OPEN --( any further attack )------------------->  OPEN  (re-trip)
HALF_OPEN --( window_seconds quiet )----------------->  CLOSED
```

Default threshold: `>3` attacks in `10s` (the 4th event trips). After
`recovery_seconds` the circuit probes via `HALF_OPEN`; a single further hit
re-opens (`KillSwitchDecision.reopened=True`), while a quiet window closes it.

### Containment & enforcement

- **Per-signature short-circuit:** traffic whose signature already has an active
  shadow ban is dropped (`ShadowBanCache.is_banned`) before consuming breaker
  budget.
- **Fail-closed approval:** in non-interactive contexts (CI, piped stdin) the
  approval gate auto-rejects immediately; the shadow ban is retained by default.

### Reliability properties

- **Atomic persistence:** the cache is written via a temp file + `os.replace`,
  so a crash mid-write never truncates `shadow_ban_cache.json`.
- **Corruption tolerance:** a malformed cache is quarantined to
  `*.corrupt` and the sidecar continues from an empty state instead of crashing.
- **Idempotent bans:** re-banning a live signature updates it in place rather
  than appending duplicates.
- **Thread-safe:** both the breaker and the cache guard mutable state with locks.

### Operating it

- Demo replay: `python mock_circuit_breaker.py` (replays a synthetic burst that
  trips the breaker and renders the mock PR + approval gate).
- Tests: `pytest test_circuit_breaker.py` covers the state machine transitions,
  per-typology isolation, idempotent bans, enforcement and corruption recovery.

---

## 13) Future Enhancements

- weighted risk scoring and policy actions (`allow/review/block`),
- per-category semantic thresholds,
- language-specific normalization profiles,
- native Prometheus client adapter (no text transformation step),
- real backends behind the sidecar interfaces (Kafka ingest, Redis cache,
  GitHub PR API) replacing the in-memory mocks.

