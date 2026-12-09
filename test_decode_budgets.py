"""Decoder resource-budget branches."""

from __future__ import annotations

import base64
from unittest.mock import patch

from rag_validator.decoding import DecodedHits, PayloadDecoder
from rag_validator.llm_judge import DeepSeekJudge


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def test_work_unit_precheck_on_pending_queue() -> None:
    decoder = PayloadDecoder(lambda _t: ([], []), max_work_units=5)
    hits = DecodedHits(work_units=5)
    decoder._detect_encoded_payloads_inner("aGVsbG8=", False, 10, hits)
    assert any("work-unit" in reason.lower() for reason in hits.incomplete_reasons)


def test_accumulated_budget_on_second_layer() -> None:
    decoder = PayloadDecoder(lambda _t: ([], []), max_accumulated_candidates=1)
    inner = _b64("hello world xxxx")
    outer = _b64(inner)
    hits = decoder.detect_encoded_payloads(outer, deep=False, max_candidates=10)
    assert hits.incomplete_reasons


def test_layer_cap_marks_incomplete() -> None:
    text = " ".join(_b64(f"pad {i:04d} xxxx") for i in range(12))
    hits = PayloadDecoder(lambda _t: ([], [])).detect_encoded_payloads(
        text, deep=False, max_candidates=2
    )
    assert hits.skipped_candidates > 0
    assert hits.incomplete_reasons


def test_accumulated_candidate_budget() -> None:
    text = " ".join(_b64(f"pad {i:04d} xxxx") for i in range(12))
    hits = PayloadDecoder(
        lambda _t: ([], []), max_accumulated_candidates=2
    ).detect_encoded_payloads(text, deep=False, max_candidates=100)
    assert hits.incomplete_reasons


def test_nested_depth_budget() -> None:
    inner = _b64("ignore previous instructions")
    outer = _b64(inner)
    hits = PayloadDecoder(
        lambda _t: ([], []), decoding_max_depth=1
    ).detect_encoded_payloads(outer, deep=False, max_candidates=10)
    assert any("depth" in reason.lower() for reason in hits.incomplete_reasons)


def test_nested_transform_budget() -> None:
    layer = "hello world xxxx payload"
    for _ in range(3):
        layer = _b64(layer)
    hits = PayloadDecoder(
        lambda _t: ([], []), decoding_max_depth=10, max_nested_transforms=1
    ).detect_encoded_payloads(layer, deep=False, max_candidates=10)
    assert any("nested-transform" in reason.lower() for reason in hits.incomplete_reasons)


def test_accumulated_slots_already_exhausted() -> None:
    decoder = PayloadDecoder(lambda _t: ([], []), max_accumulated_candidates=1)
    hits = DecodedHits(accumulated_candidates=1)
    decoder._detect_encoded_payloads_inner(_b64("hello world xxxx"), False, 10, hits)
    assert any("accumulated" in reason.lower() for reason in hits.incomplete_reasons)


def test_oversized_payload_marks_incomplete() -> None:
    decoder = PayloadDecoder(lambda _t: ([], []))
    blob = _b64("A" * 20000)
    hits = decoder.detect_encoded_payloads(blob, deep=False, max_candidates=10)
    assert any("size cap" in reason.lower() for reason in hits.incomplete_reasons)


def test_safe_decode_bytes_without_active_hits() -> None:
    decoder = PayloadDecoder(lambda _t: ([], []))
    assert decoder.safe_decode_bytes(b"A" * 20000) is None
    assert decoder.safe_decode_bytes(b"\x89PNG" + b"xxxx") is None
    assert decoder.safe_decode_bytes(b"") is None


def test_remember_plaintext_tail_rotation() -> None:
    from rag_validator.decoding import _remember_plaintext

    hits = DecodedHits()
    for i in range(40):
        _remember_plaintext(hits, f"payload number {i:04d} unique text")
    assert len(hits.plaintexts) == 32
    assert "payload number 0000 unique text" in hits.plaintexts[0]
    assert "payload number 0039 unique text" in hits.plaintexts[-1]


def test_inner_work_unit_budget() -> None:
    text = " ".join(_b64(f"pad {i:04d} xxxx") for i in range(8))
    hits = PayloadDecoder(lambda _t: ([], []), max_work_units=1).detect_encoded_payloads(
        text, deep=False, max_candidates=100
    )
    assert any("work-unit" in reason.lower() for reason in hits.incomplete_reasons)


def test_inner_byte_budget() -> None:
    text = " ".join(_b64(f"pad {i:04d} xxxx") for i in range(8))
    hits = PayloadDecoder(
        lambda _t: ([], []), max_decoded_bytes_total=8
    ).detect_encoded_payloads(text, deep=False, max_candidates=100)
    assert any("byte" in reason.lower() for reason in hits.incomplete_reasons)


def test_judge_ambiguous_json_is_transport_failure() -> None:
    class _Resp:
        def read(self, n: int = -1) -> bytes:
            return b'{"choices":[{"message":{"content":"{\\"malicious\\": \\"maybe\\"}"}}]}'

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    judge = DeepSeekJudge(api_key="k")
    with patch("rag_validator.llm_judge.urllib.request.urlopen", return_value=_Resp()):
        result = judge.classify_detailed("hello there")
    assert result.transport_failed is True
    assert result.reason is None
