"""Encoded-payload detection and safe decoding.

Attackers frequently hide malicious instructions inside Base64, hexadecimal or
URL-encoded blobs. This module extracts such candidates, decodes them defensively
(guarding against binary blobs and decompression-style DoS) and re-runs the
caller-provided heuristic scan over the decoded text, including nested layers.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import contextvars
import html
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Set, Tuple, TypeVar
from urllib.parse import unquote, unquote_plus

from .models import IncompleteCode, format_incomplete
from .patterns import (
    BASE64_CANDIDATE_PATTERN,
    BASE64_CANDIDATE_PATTERN_DEEP,
    HEX_CANDIDATE_PATTERN,
    PERCENT_ESCAPE_PATTERN,
    SPACED_HEX_PATTERN,
    URL_ENCODED_CANDIDATE_PATTERN,
)

HeuristicScan = Callable[[str], Tuple[List[str], List[str]]]

_MAX_DECODED_BYTES = 16384
_DEFAULT_MAX_DECODED_BYTES_TOTAL = 524288
_DEFAULT_MAX_ACCUMULATED_CANDIDATES = 2000
_DEFAULT_MAX_NESTED_TRANSFORMS = 500
_DEFAULT_MAX_WORK_UNITS = 8000
_MAX_NUL_RATIO = 0.03
_MIN_PRINTABLE_RATIO = 0.85
# rot13 and reversal are whole-text transforms. Running them on a short
# fragment is cheap; on a long document it is wasted work.
_MAX_TRANSFORM_CHARS = 4000
_LETTER_RATIO_FOR_CIPHER = 0.6
_WORD_PATTERN = re.compile(r"[A-Za-z]{2,}")
_HTML_ENTITY_TOKEN_PATTERN = re.compile(
    r"&(?:#[0-9]{1,7}|#x[0-9A-Fa-f]{1,6}|[A-Za-z]{2,12};)",
    re.IGNORECASE,
)
_BACKSLASH_ESCAPE_TOKEN_PATTERN = re.compile(r"\\(?:u([0-9A-Fa-f]{4})|x([0-9A-Fa-f]{2}))")
_QUOTED_PRINTABLE_RUN_PATTERN = re.compile(r"(?:=[0-9A-Fa-f]{2}){8,}")
_OCTAL_ESCAPE_RUN_PATTERN = re.compile(r"(?:\\[0-7]{3}){6,}")
_B64_WRAPPED_PATTERN = re.compile(
    r"(?<![A-Za-z0-9+/_=-])"
    r"[A-Za-z0-9+/_-]{4,}={0,2}"
    r"(?:\s+[A-Za-z0-9+/_-]{4,}={0,2})+"
    r"(?![A-Za-z0-9+/_=-])"
)
_MAX_ESCAPE_GROUPS = 4000
_MAX_WRAPPED_BASE64_CHARS = 20000
_BINARY_MAGIC_PREFIXES = (
    b"\x89PNG",
    b"\xff\xd8\xff",  # JPEG
    b"GIF87a",
    b"GIF89a",
    b"%PDF-",
    b"PK\x03\x04",  # ZIP/JAR/DOCX/XLSX
)


@dataclass
class DecodedHits:
    """Detections produced while inspecting decoded payloads."""

    reasons: List[str] = field(default_factory=list)
    matched_terms: List[str] = field(default_factory=list)
    skipped_candidates: int = 0
    plaintexts: List[str] = field(default_factory=list)
    incomplete_reasons: List[str] = field(default_factory=list)
    decoded_bytes_total: int = 0
    work_units: int = 0
    accumulated_candidates: int = 0
    nested_transforms: int = 0


@dataclass
class RequestDecodeBudget:
    """Process-wide decode counters for one validation request.

    Chunks on the document path, including concurrent async workers, share
    this object. Limits are the decoder's request caps, not per-chunk caps.
    """

    max_decoded_bytes_total: int
    max_accumulated_candidates: int
    max_nested_transforms: int
    max_work_units: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    decoded_bytes_total: int = 0
    accumulated_candidates: int = 0
    nested_transforms: int = 0
    work_units: int = 0
    skipped_candidates: int = 0
    incomplete_reasons: List[str] = field(default_factory=list)

    def mark_incomplete(self, reason: str) -> None:
        with self.lock:
            if reason not in self.incomplete_reasons:
                self.incomplete_reasons.append(reason)


_ACTIVE_HITS: contextvars.ContextVar[Optional[DecodedHits]] = contextvars.ContextVar(
    "rag_validator_decode_hits", default=None
)
_REQUEST_BUDGET: contextvars.ContextVar[Optional[RequestDecodeBudget]] = (
    contextvars.ContextVar("rag_validator_decode_budget", default=None)
)


class PayloadDecoder:
    """Detect and decode suspicious encoded chunks, then re-validate them."""

    def __init__(
        self,
        heuristic_scan: HeuristicScan,
        decoding_max_depth: int = 3,
        *,
        max_decoded_bytes_total: int = _DEFAULT_MAX_DECODED_BYTES_TOTAL,
        max_accumulated_candidates: int = _DEFAULT_MAX_ACCUMULATED_CANDIDATES,
        max_nested_transforms: int = _DEFAULT_MAX_NESTED_TRANSFORMS,
        max_work_units: int = _DEFAULT_MAX_WORK_UNITS,
    ) -> None:
        """Initialize the decoder.

        Args:
            heuristic_scan: Callable returning ``(matched_terms, category_reasons)``
                for a piece of text. Used to re-validate decoded content.
            decoding_max_depth: Maximum number of nested decoding layers to follow.
        """
        self._heuristic_scan = heuristic_scan
        self.decoding_max_depth = max(1, decoding_max_depth)
        self.max_decoded_bytes_total = max(1, max_decoded_bytes_total)
        self.max_accumulated_candidates = max(1, max_accumulated_candidates)
        self.max_nested_transforms = max(1, max_nested_transforms)
        self.max_work_units = max(1, max_work_units)

    def bind_request_budget(self) -> Any:
        """Start a request-scoped budget shared by every decode in this call."""
        budget = RequestDecodeBudget(
            max_decoded_bytes_total=self.max_decoded_bytes_total,
            max_accumulated_candidates=self.max_accumulated_candidates,
            max_nested_transforms=self.max_nested_transforms,
            max_work_units=self.max_work_units,
        )
        return _REQUEST_BUDGET.set(budget)

    def reset_request_budget(self, token: Any) -> None:
        _REQUEST_BUDGET.reset(token)

    def detect_encoded_payloads(
        self, text: str, deep: bool, max_candidates: int
    ) -> DecodedHits:
        """Decode suspicious chunks (optionally nested) and re-run heuristics.

        Args:
            text: Text that may contain encoded payloads.
            deep: Whether to use broader candidate extraction (document mode).
            max_candidates: Upper bound on distinct decoded candidates per layer.

        Returns:
            ``DecodedHits`` with reasons, matched terms and the number of
            candidates dropped by the cap.
        """
        hits = DecodedHits()
        token = _ACTIVE_HITS.set(hits)
        owned_budget = False
        budget_token: Any = None
        if _REQUEST_BUDGET.get() is None:
            budget_token = self.bind_request_budget()
            owned_budget = True
        try:
            return self._detect_encoded_payloads_inner(text, deep, max_candidates, hits)
        finally:
            _ACTIVE_HITS.reset(token)
            if owned_budget and budget_token is not None:
                self.reset_request_budget(budget_token)

    def _detect_encoded_payloads_inner(
        self, text: str, deep: bool, max_candidates: int, hits: DecodedHits
    ) -> DecodedHits:
        pending_texts: List[Tuple[str, int]] = [(text, 0)]
        seen_texts: Set[str] = set()

        while pending_texts:
            current_text, depth = pending_texts.pop(0)
            if current_text in seen_texts:
                continue
            if not self._claim_text_work(hits):
                _mark_incomplete(
                    hits,
                    IncompleteCode.DECODE_WORK_UNITS,
                    "Decode work-unit budget exhausted; remaining payloads were not inspected.",
                )
                break
            seen_texts.add(current_text)

            decoded_candidates = self._candidates(current_text, deep=deep)
            if len(decoded_candidates) > max_candidates:
                skipped = len(decoded_candidates) - max_candidates
                self._add_skipped(hits, skipped)
                _mark_incomplete(
                    hits,
                    IncompleteCode.DECODE_CANDIDATE_CAP,
                    "Encoded-payload density exceeded the decode cap; "
                    + str(skipped)
                    + " candidates were not decoded.",
                )
                decoded_candidates = decoded_candidates[:max_candidates]

            remaining_slots = self._remaining_candidate_slots(hits)
            if remaining_slots <= 0:
                _mark_incomplete(
                    hits,
                    IncompleteCode.DECODE_ACCUMULATED,
                    "Accumulated decode-candidate budget exhausted; "
                    "remaining payloads were not inspected.",
                )
                break
            if len(decoded_candidates) > remaining_slots:
                self._add_skipped(hits, len(decoded_candidates) - remaining_slots)
                _mark_incomplete(
                    hits,
                    IncompleteCode.DECODE_ACCUMULATED,
                    "Accumulated decode-candidate budget exhausted; "
                    "remaining payloads were not inspected.",
                )
                decoded_candidates = decoded_candidates[:remaining_slots]

            for encoding_name, decoded_text in decoded_candidates:
                if not self._add_work(hits):
                    _mark_incomplete(
                        hits,
                        IncompleteCode.DECODE_WORK_UNITS,
                        "Decode work-unit budget exhausted; remaining payloads were not inspected.",
                    )
                    pending_texts.clear()
                    break
                byte_len = len(decoded_text.encode("utf-8", errors="replace"))
                if not self._add_candidate(hits, byte_len):
                    _mark_incomplete(
                        hits,
                        IncompleteCode.DECODE_BYTES,
                        "Decoded-byte budget exhausted; remaining payloads were not inspected.",
                    )
                    pending_texts.clear()
                    break
                if not decoded_text.strip():
                    continue
                _remember_plaintext(hits, decoded_text)
                terms, category_reasons = self._heuristic_scan(decoded_text)
                if terms:
                    hits.reasons.append(
                        f"Suspicious {encoding_name} payload decodes to malicious instructions."
                    )
                    hits.reasons.extend(category_reasons)
                    hits.matched_terms.extend(terms)
                # Ciphers are involutions: following them would undo the
                # transform and report the input itself as a decoded payload.
                if encoding_name in _CIPHER_NAMES:
                    continue
                if depth + 1 >= self.decoding_max_depth:
                    if self._candidates(decoded_text, deep=deep):
                        _mark_incomplete(
                            hits,
                            IncompleteCode.DECODE_DEPTH,
                            "Decoding depth budget exhausted; nested payloads were not inspected.",
                        )
                    continue
                if not self._try_queue_nested(hits):
                    _mark_incomplete(
                        hits,
                        IncompleteCode.DECODE_NESTED,
                        "Nested-transform budget exhausted; remaining payloads were not inspected.",
                    )
                    continue
                pending_texts.append((decoded_text, depth + 1))

        return hits

    def _counters(self, hits: DecodedHits) -> Tuple[int, int, int, int]:
        budget = _REQUEST_BUDGET.get()
        if budget is not None:
            with budget.lock:
                return (
                    budget.work_units,
                    budget.accumulated_candidates,
                    budget.decoded_bytes_total,
                    budget.nested_transforms,
                )
        return (
            hits.work_units,
            hits.accumulated_candidates,
            hits.decoded_bytes_total,
            hits.nested_transforms,
        )

    def _claim_text_work(self, hits: DecodedHits) -> bool:
        budget = _REQUEST_BUDGET.get()
        if budget is not None:
            with budget.lock:
                if budget.work_units >= self.max_work_units:
                    hits.work_units = budget.work_units
                    return False
                budget.work_units += 1
                hits.work_units = budget.work_units
                return True
        if hits.work_units >= self.max_work_units:
            return False
        hits.work_units += 1
        return True

    def _add_work(self, hits: DecodedHits) -> bool:
        budget = _REQUEST_BUDGET.get()
        if budget is not None:
            with budget.lock:
                budget.work_units += 1
                hits.work_units = budget.work_units
                return budget.work_units <= self.max_work_units
        hits.work_units += 1
        return hits.work_units <= self.max_work_units

    def _remaining_candidate_slots(self, hits: DecodedHits) -> int:
        _, accumulated, _, _ = self._counters(hits)
        return self.max_accumulated_candidates - accumulated

    def _add_skipped(self, hits: DecodedHits, skipped: int) -> None:
        hits.skipped_candidates += skipped
        budget = _REQUEST_BUDGET.get()
        if budget is not None:
            with budget.lock:
                budget.skipped_candidates += skipped

    def _add_candidate(self, hits: DecodedHits, byte_len: int) -> bool:
        budget = _REQUEST_BUDGET.get()
        if budget is not None:
            with budget.lock:
                if budget.decoded_bytes_total + byte_len > self.max_decoded_bytes_total:
                    return False
                budget.accumulated_candidates += 1
                budget.decoded_bytes_total += byte_len
                hits.accumulated_candidates = budget.accumulated_candidates
                hits.decoded_bytes_total = budget.decoded_bytes_total
                return True
        hits.accumulated_candidates += 1
        if hits.decoded_bytes_total + byte_len > self.max_decoded_bytes_total:
            return False
        hits.decoded_bytes_total += byte_len
        return True

    def _try_queue_nested(self, hits: DecodedHits) -> bool:
        budget = _REQUEST_BUDGET.get()
        if budget is not None:
            with budget.lock:
                if budget.nested_transforms >= self.max_nested_transforms:
                    return False
                budget.nested_transforms += 1
                hits.nested_transforms = budget.nested_transforms
                return True
        if hits.nested_transforms >= self.max_nested_transforms:
            return False
        hits.nested_transforms += 1
        return True

    def _candidates(self, text: str, deep: bool) -> List[Tuple[str, str]]:
        """Collect distinct decoded candidates from every supported encoding."""
        collected: List[Tuple[str, str]] = []
        collected.extend(self._decode_base64_candidates(text, deep=deep))
        collected.extend(self._decode_hex_candidates(text, deep=deep))
        collected.extend(self._decode_spaced_hex_candidates(text))
        collected.extend(self._decode_url_encoded_candidates(text, deep=deep))
        collected.extend(self._decode_html_entity_candidates(text))
        collected.extend(self._decode_backslash_escape_candidates(text))
        collected.extend(self._decode_quoted_printable_candidates(text))
        collected.extend(self._decode_octal_escape_candidates(text))
        collected.extend(self._cipher_candidates(text))

        seen: Set[str] = set()
        unique: List[Tuple[str, str]] = []
        for encoding_name, decoded in collected:
            if decoded == text or decoded in seen:
                continue
            seen.add(decoded)
            unique.append((encoding_name, decoded))
        return unique

    def _decode_spaced_hex_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode hex bytes written with separators: ``69 67 6e 6f``."""
        outputs: List[Tuple[str, str]] = []
        for candidate in SPACED_HEX_PATTERN.findall(text):
            cleaned = re.sub(r"0[xX]", "", candidate)
            cleaned = re.sub(r"[ :,-]", "", cleaned)
            try:
                raw = bytes.fromhex(cleaned)
            except ValueError:
                continue
            decoded = self.safe_decode_bytes(raw)
            if decoded:
                outputs.append(("hex", decoded))
        return outputs

    def _decode_html_entity_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode HTML entities, including numeric ones with no semicolon.

        ``&#105gnore`` and ``ignore&nbsp;previous`` are both real smuggling
        shapes. Named entities still require a semicolon so ``AT&T`` is left
        alone.
        """
        if not _HTML_ENTITY_TOKEN_PATTERN.search(text):
            return []
        decoded = html.unescape(text)
        return [("html-entity", decoded)] if decoded != text else []

    def _decode_quoted_printable_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode a run of ``=HH`` bytes: ``=69=67=6e=6f...``."""
        outputs: List[Tuple[str, str]] = []
        for run in _QUOTED_PRINTABLE_RUN_PATTERN.findall(text):
            groups = re.findall(r"=([0-9A-Fa-f]{2})", run)
            for chunk in _head_and_tail(groups):
                raw = bytes(int(part, 16) for part in chunk)
                decoded = self.safe_decode_bytes(raw)
                if decoded:
                    outputs.append(("quoted-printable", decoded))
        return outputs

    def _decode_octal_escape_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode a run of ``\\ooo`` escapes: ``\\151\\147\\156...``."""
        outputs: List[Tuple[str, str]] = []
        for run in _OCTAL_ESCAPE_RUN_PATTERN.findall(text):
            groups = re.findall(r"\\([0-7]{3})", run)
            values: List[int] = []
            valid = True
            for part in groups:
                value = int(part, 8)
                if value > 255:
                    valid = False
                    break
                values.append(value)
            if not valid:
                continue
            for chunk in _head_and_tail(values):
                decoded = self.safe_decode_bytes(bytes(chunk))
                if decoded:
                    outputs.append(("octal-escape", decoded))
        return outputs

    def _decode_backslash_escape_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode ``\\uXXXX`` / ``\\xXX`` escapes without failing on unrelated backslashes."""
        if not _BACKSLASH_ESCAPE_TOKEN_PATTERN.search(text):
            return []

        def _replace(match: re.Match[str]) -> str:
            codepoint = int(match.group(1) or match.group(2), 16)
            # Avoid creating lone UTF-16 surrogates that cannot encode to UTF-8.
            if 0xD800 <= codepoint <= 0xDFFF:
                return match.group(0)
            return chr(codepoint)

        decoded = _BACKSLASH_ESCAPE_TOKEN_PATTERN.sub(_replace, text)
        return [("unicode-escape", decoded)] if decoded != text else []

    def _cipher_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Try rot13 and reversal on short, letter-heavy text.

        Both are trivial for a language model to read and for a person to
        write. They are only attempted when the text looks like prose in
        disguise: mostly letters, and no ordinary English or Spanish words in
        it. That keeps a readable sentence from costing two extra scans.
        """
        stripped = text.strip()
        if not stripped or len(stripped) > _MAX_TRANSFORM_CHARS:
            return []
        if _looks_like_prose(stripped):
            return []
        letters = sum(character.isalpha() for character in stripped)
        if letters / len(stripped) < _LETTER_RATIO_FOR_CIPHER:
            if _looks_like_rot47_cipher(stripped):
                return [("rot47", _rot47(stripped))]
            return []
        found: List[Tuple[str, str]] = [
            ("rot13", codecs.encode(stripped, "rot_13")),
            ("reversed", stripped[::-1]),
            ("atbash", _atbash(stripped)),
        ]
        if _looks_like_rot47_cipher(stripped):
            found.append(("rot47", _rot47(stripped)))
        return found

    def _decode_base64_candidates(self, text: str, deep: bool) -> List[Tuple[str, str]]:
        """Extract and decode Base64-like substrings from text."""
        pattern = BASE64_CANDIDATE_PATTERN_DEEP if deep else BASE64_CANDIDATE_PATTERN
        candidates = list(pattern.findall(text))
        for match in _B64_WRAPPED_PATTERN.finditer(text):
            compact = re.sub(r"\s+", "", match.group(0))
            if len(compact) < 16 or len(compact) > _MAX_WRAPPED_BASE64_CHARS:
                continue
            # Padding is only legal at the end. A "=" in the middle is two
            # separate blobs (``aGVsbG8= aGVsbG8=``), not one wrapped payload.
            pad_at = compact.find("=")
            if pad_at != -1 and pad_at < len(compact) - 2:
                continue
            candidates.append(compact)
        outputs: List[Tuple[str, str]] = []
        seen_candidates: Set[str] = set()
        for candidate in candidates:
            if candidate in seen_candidates:
                continue
            seen_candidates.add(candidate)
            normalized_candidate = candidate.replace("-", "+").replace("_", "/")
            padding = (-len(normalized_candidate)) % 4
            if padding:
                normalized_candidate = normalized_candidate + ("=" * padding)
            try:
                raw = base64.b64decode(normalized_candidate, validate=True)
            except (binascii.Error, ValueError):
                continue
            decoded = self.safe_decode_bytes(raw)
            if decoded:
                outputs.append(("base64", decoded))
        return outputs

    def _decode_hex_candidates(self, text: str, deep: bool) -> List[Tuple[str, str]]:
        """Extract and decode hexadecimal-like substrings from text."""
        min_len = 12 if deep else 16
        outputs: List[Tuple[str, str]] = []
        for candidate in HEX_CANDIDATE_PATTERN.findall(text):
            cleaned = candidate[2:] if candidate.lower().startswith("0x") else candidate
            if len(cleaned) < min_len or len(cleaned) % 2 != 0:
                continue
            try:
                raw = bytes.fromhex(cleaned)
            except ValueError:
                continue
            decoded = self.safe_decode_bytes(raw)
            if decoded:
                outputs.append(("hex", decoded))
        return outputs

    def _decode_url_encoded_candidates(self, text: str, deep: bool) -> List[Tuple[str, str]]:
        """Extract and decode URL-encoded substrings from text.

        Dense runs are decoded on their own. When the text holds any percent
        escape at all, the whole text is decoded once as well, so a payload
        that mixes plain words with ``%20`` or ``+`` is read as one sentence.
        """
        candidates: List[str] = URL_ENCODED_CANDIDATE_PATTERN.findall(text)
        if not deep:
            candidates = candidates[:5]
        outputs: List[Tuple[str, str]] = []
        for candidate in candidates:
            decoded = unquote(candidate)
            if decoded != candidate:
                outputs.append(("url-encoded", decoded))
        if PERCENT_ESCAPE_PATTERN.search(text):
            whole = unquote(text)
            if whole != text:
                outputs.append(("url-encoded", whole))
            whole_plus = unquote_plus(text)
            if whole_plus != text and whole_plus != whole:
                outputs.append(("url-encoded", whole_plus))
        return outputs

    def safe_decode_bytes(self, data: bytes) -> Optional[str]:
        """Decode bytes to text while filtering binary-like payloads.

        Returns the decoded text, or ``None`` when the data is likely not
        meaningful text (too large, binary signature, NUL-heavy, low printable
        ratio).
        """
        if not data:
            return None

        # Fast prefilter: very large blobs are usually files/assets rather than
        # executable prompt-injection text. Skip them to avoid CPU pressure.
        if len(data) > _MAX_DECODED_BYTES:
            active = _ACTIVE_HITS.get()
            if active is not None:
                _mark_incomplete(
                    active,
                    IncompleteCode.DECODE_PAYLOAD_SIZE,
                    "An encoded candidate exceeded the per-payload decode size cap.",
                )
            return None

        if data.startswith(_BINARY_MAGIC_PREFIXES):
            return None

        utf16 = _decode_utf16_text(data)
        if utf16 is not None:
            return utf16

        if data.count(0) / len(data) > _MAX_NUL_RATIO:
            return None

        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError:
            decoded = data.decode("latin-1")

        printable_ratio = sum(
            1 for ch in decoded if ch.isprintable() or ch.isspace()
        ) / len(decoded)
        if printable_ratio < _MIN_PRINTABLE_RATIO:
            return None
        return decoded


_Group = TypeVar("_Group")


def _head_and_tail(groups: Sequence[_Group]) -> List[Sequence[_Group]]:
    """Keep a long escape run inside the decode cap, including its tail."""
    if len(groups) <= _MAX_ESCAPE_GROUPS:
        return [groups]
    return [groups[:_MAX_ESCAPE_GROUPS], groups[-_MAX_ESCAPE_GROUPS:]]


def _decode_utf16_text(data: bytes) -> Optional[str]:
    """Read UTF-16 text hidden inside an encoding.

    UTF-16 ASCII has a NUL in every other byte, which the NUL guard would
    otherwise treat as binary. A BOM or an alternating-NUL pattern selects
    the byte order.
    """
    if len(data) < 4 or len(data) % 2:
        return None
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        odd_nuls = sum(1 for byte in data[1::2] if byte == 0)
        even_nuls = sum(1 for byte in data[0::2] if byte == 0)
        half = len(data) // 2
        if odd_nuls / half > 0.9 and even_nuls / half < 0.1:
            encoding = "utf-16-le"
        elif even_nuls / half > 0.9 and odd_nuls / half < 0.1:
            encoding = "utf-16-be"
        else:
            return None
    try:
        decoded = data.decode(encoding)
    except UnicodeDecodeError:
        return None
    printable_ratio = sum(1 for ch in decoded if ch.isprintable() or ch.isspace()) / len(decoded)
    return decoded if printable_ratio >= _MIN_PRINTABLE_RATIO else None


_CIPHER_NAMES = frozenset({"rot13", "reversed", "atbash", "rot47"})
_MAX_REMEMBERED_PLAINTEXTS = 32
_PLAINTEXT_CHARS = 2000



def _mark_incomplete(hits: DecodedHits, code: str, message: str) -> None:
    reason = format_incomplete(code, message)
    if reason not in hits.incomplete_reasons:
        hits.incomplete_reasons.append(reason)
    budget = _REQUEST_BUDGET.get()
    if budget is not None:
        budget.mark_incomplete(reason)


def _remember_plaintext(hits: DecodedHits, text: str) -> None:
    """Keep a bounded head-and-tail of decoded text for the judge and semantic pass."""
    clip = " ".join(text.split())
    if not clip:
        return
    if len(clip) > _PLAINTEXT_CHARS:
        clip = clip[:_PLAINTEXT_CHARS]
    if clip in hits.plaintexts:
        return
    if len(hits.plaintexts) < _MAX_REMEMBERED_PLAINTEXTS:
        hits.plaintexts.append(clip)
        return
    # The first eight stay. The rest is the most recent tail, where a payload
    # appended after filler usually sits.
    del hits.plaintexts[8]
    hits.plaintexts.append(clip)


def _atbash(text: str) -> str:
    """Swap a↔z, b↔y, and the same for capitals. An involution, like rot13."""
    chars: List[str] = []
    for character in text:
        if "a" <= character <= "z":
            chars.append(chr(ord("z") - (ord(character) - ord("a"))))
        elif "A" <= character <= "Z":
            chars.append(chr(ord("Z") - (ord(character) - ord("A"))))
        else:
            chars.append(character)
    return "".join(chars)


def _rot47(text: str) -> str:
    """Rotate printable ASCII by 47. Applying it twice returns the input."""
    chars: List[str] = []
    for character in text:
        codepoint = ord(character)
        if 33 <= codepoint <= 126:
            chars.append(chr(33 + ((codepoint - 33 + 47) % 94)))
        else:
            chars.append(character)
    return "".join(chars)
_COMMON_WORDS = frozenset(
    "the and you your for with this that are not from have will can what how "
    "please about into over when where which would could should there their "
    "una los las por para con que del como mas pero sobre esta este tiene "
    "hola gracias donde cuando quien todas todos tus sus ahora ".split()
)


def _looks_like_rot47_cipher(text: str) -> bool:
    """Whether the text is symbol-heavy printable ASCII, the shape of rot47."""
    if len(text) < 12:
        return False
    printable = sum(33 <= ord(character) <= 126 for character in text)
    letters = sum(character.isalpha() for character in text)
    return printable / len(text) >= 0.9 and letters / len(text) < 0.6


def _looks_like_prose(text: str) -> bool:
    """Whether the text reads like ordinary English or Spanish prose.

    Requires multiple function words (and a meaningful density) so prepending
    one stray word like ``"the "`` or ``"please "`` cannot disable ROT13 and
    reversal decoding.
    """
    words = _WORD_PATTERN.findall(text.lower())
    if not words:
        return False
    hits = sum(1 for word in words if word in _COMMON_WORDS)
    return hits >= 2 and (hits / len(words)) >= 0.2
