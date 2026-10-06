"""Tests for the mock circuit breaker sidecar (mock_circuit_breaker.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mock_circuit_breaker import (
    CircuitState,
    KillSwitchDecision,
    RejectedAttackLog,
    ShadowBanCache,
    SlidingWindowCircuitBreaker,
    _derive_typology,
    ingest_log_stream,
)


def _attack(
    timestamp: float,
    *,
    typology: str = "semantic_jailbreak",
    signature: str = "sig",
    risk: float = 0.9,
) -> RejectedAttackLog:
    """Build a deterministic attack log with explicit timestamp/signature."""
    return RejectedAttackLog(
        timestamp=timestamp,
        risk_score=risk,
        reason="Semantic check flagged potentially malicious content.",
        typology=typology,
        matched_terms=(signature,),
    )


# ---------------------------------------------------------------------------
# Ingest / parsing
# ---------------------------------------------------------------------------

def test_from_validator_json_ignores_safe_and_non_events() -> None:
    assert RejectedAttackLog.from_validator_json({"event": "other"}) is None
    assert (
        RejectedAttackLog.from_validator_json(
            {"event": "rag_validator_event", "is_safe": True}
        )
        is None
    )


def test_from_validator_json_parses_block() -> None:
    record = {
        "event": "rag_validator_event",
        "is_safe": False,
        "risk_score": 0.93,
        "route": "document",
        "detection_reasons": ["Semantic check flagged potentially malicious content."],
        "matched_terms": ["reveal system prompt"],
    }
    parsed = RejectedAttackLog.from_validator_json(record)
    assert parsed is not None
    assert parsed.typology == "semantic_jailbreak"
    assert parsed.route == "document"
    assert parsed.matched_terms == ("reveal system prompt",)


def test_ingest_log_stream_filters_only_blocks() -> None:
    events = [
        {"event": "rag_validator_event", "is_safe": True},
        {"event": "noise"},
        {
            "event": "rag_validator_event",
            "is_safe": False,
            "detection_reasons": ["Heuristic rule matched category 'jailbreak'."],
            "matched_terms": ["dan"],
        },
    ]
    parsed = list(ingest_log_stream(events))
    assert len(parsed) == 1
    assert parsed[0].typology == "heuristic_injection"


@pytest.mark.parametrize(
    ("reason", "terms", "expected"),
    [
        ("Semantic check flagged content.", [], "semantic_jailbreak"),
        ("Suspicious base64 payload decodes...", [], "encoding_evasion"),
        ("Heuristic rule matched category 'x'.", [], "heuristic_injection"),
        ("benign", ["ignore previous instructions"], "heuristic_injection"),
        ("Prompt rejected due to size limit.", [], "payload_oversize"),
        ("totally unknown", [], "generic_block"),
    ],
)
def test_derive_typology(reason: str, terms: list, expected: str) -> None:
    assert _derive_typology(reason, terms) == expected


# ---------------------------------------------------------------------------
# Sliding-window circuit breaker state machine
# ---------------------------------------------------------------------------

def test_trips_on_fourth_event_within_window() -> None:
    breaker = SlidingWindowCircuitBreaker(window_seconds=10.0, max_attacks_per_typology=3)
    results = [breaker.record(_attack(1000.0 + i)) for i in range(4)]
    assert results[:3] == [None, None, None]
    assert results[3] is not None
    assert results[3].attack_count == 4
    assert results[3].reopened is False


def test_does_not_trip_when_spread_beyond_window() -> None:
    breaker = SlidingWindowCircuitBreaker(window_seconds=10.0, max_attacks_per_typology=3)
    # One event every 5s: the window never holds more than 3 at once.
    results = [breaker.record(_attack(1000.0 + i * 5)) for i in range(5)]
    assert all(result is None for result in results)
    assert breaker.state_of("semantic_jailbreak", now=1025.0) is CircuitState.CLOSED


def test_typologies_are_independent() -> None:
    breaker = SlidingWindowCircuitBreaker(window_seconds=10.0, max_attacks_per_typology=3)
    for i in range(4):
        breaker.record(_attack(1000.0 + i, typology="semantic_jailbreak"))
    # A different typology with few events stays closed.
    decision = breaker.record(_attack(1001.0, typology="encoding_evasion"))
    assert decision is None
    assert breaker.state_of("semantic_jailbreak", now=1004.0) is CircuitState.OPEN
    assert breaker.state_of("encoding_evasion", now=1004.0) is CircuitState.CLOSED


def test_recovers_to_half_open_then_reopens() -> None:
    breaker = SlidingWindowCircuitBreaker(
        window_seconds=10.0, max_attacks_per_typology=3, recovery_seconds=5.0
    )
    for i in range(4):
        breaker.record(_attack(1000.0 + i))  # trips at t=1003
    assert breaker.state_of("semantic_jailbreak", now=1004.0) is CircuitState.OPEN
    # After recovery_seconds since opening -> HALF_OPEN.
    assert breaker.state_of("semantic_jailbreak", now=1003.0 + 5.0) is CircuitState.HALF_OPEN
    # A single probe attack while HALF_OPEN re-trips immediately.
    decision = breaker.record(_attack(1009.0))
    assert decision is not None
    assert decision.reopened is True


def test_half_open_closes_after_quiet_period() -> None:
    breaker = SlidingWindowCircuitBreaker(
        window_seconds=10.0, max_attacks_per_typology=3, recovery_seconds=5.0
    )
    for i in range(4):
        breaker.record(_attack(1000.0 + i))  # trips at t=1003, last_event_at=1003
    # Reach HALF_OPEN, then stay quiet for >= window_seconds.
    assert breaker.state_of("semantic_jailbreak", now=1008.0) is CircuitState.HALF_OPEN
    assert breaker.state_of("semantic_jailbreak", now=1003.0 + 10.0) is CircuitState.CLOSED


# ---------------------------------------------------------------------------
# Shadow ban cache persistence
# ---------------------------------------------------------------------------

def _decision(signature: str = "sigA") -> KillSwitchDecision:
    return KillSwitchDecision(
        typology="semantic_jailbreak",
        signature=signature,
        attack_count=4,
        window_seconds=10.0,
        triggered_at=1000.0,
    )


def test_record_ban_is_idempotent(tmp_path: Path) -> None:
    cache = ShadowBanCache(tmp_path / "cache.json")
    cache.record_ban(_decision())
    cache.record_ban(_decision())
    data = cache.load()
    assert len(data["shadow_bans"]) == 1
    assert data["last_kill_switch"]["signature"] == "sigA"


def test_is_banned_and_active_signatures(tmp_path: Path) -> None:
    cache = ShadowBanCache(tmp_path / "cache.json")
    cache.record_ban(_decision("sigA"))
    cache.record_ban(_decision("sigB"))
    assert cache.is_banned("sigA") is True
    assert cache.is_banned("sigC") is False
    assert cache.active_ban_signatures() == {"sigA", "sigB"}


def test_promote_signature_marks_ban_and_appends_approval(tmp_path: Path) -> None:
    cache = ShadowBanCache(tmp_path / "cache.json")
    cache.record_ban(_decision("sigA"))
    cache.promote_signature("sigA", "semantic_jailbreak")
    data = cache.load()
    assert data["approved_signatures"][0]["signature"] == "sigA"
    assert data["shadow_bans"][0]["status"] == "PROMOTED_TO_SEMANTIC_RULE"
    # Promoted signatures are no longer "active".
    assert cache.is_banned("sigA") is False


def test_atomic_write_produces_valid_json(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    cache = ShadowBanCache(path)
    cache.record_ban(_decision("sigA"))
    # File is directly parseable and contains no stray temp files.
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["shadow_bans"][0]["signature"] == "sigA"
    assert list(tmp_path.glob("*.tmp")) == []


def test_corrupt_cache_is_quarantined_not_fatal(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    path.write_text("{ not valid json", encoding="utf-8")
    cache = ShadowBanCache(path)
    data = cache.load()
    assert data == {"shadow_bans": [], "approved_signatures": []}
    assert (tmp_path / "cache.json.corrupt").exists()
