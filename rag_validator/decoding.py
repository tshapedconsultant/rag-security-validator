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
import html
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set, Tuple
from urllib.parse import unquote, unquote_plus

from .patterns import (
    BACKSLASH_ESCAPE_RUN_PATTERN,
    BASE64_CANDIDATE_PATTERN,
    BASE64_CANDIDATE_PATTERN_DEEP,
    HEX_CANDIDATE_PATTERN,
    HTML_ENTITY_RUN_PATTERN,
    PERCENT_ESCAPE_PATTERN,
    SPACED_HEX_PATTERN,
    URL_ENCODED_CANDIDATE_PATTERN,
)

HeuristicScan = Callable[[str], Tuple[List[str], List[str]]]

_MAX_DECODED_BYTES = 16384
_MAX_NUL_RATIO = 0.03
_MIN_PRINTABLE_RATIO = 0.85
# rot13 and reversal are whole-text transforms. Running them on a short
# fragment is cheap; on a long document it is wasted work.
_MAX_TRANSFORM_CHARS = 4000
_LETTER_RATIO_FOR_CIPHER = 0.6
_WORD_PATTERN = re.compile(r"[A-Za-z]{2,}")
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


class PayloadDecoder:
    """Detect and decode suspicious encoded chunks, then re-validate them."""

    def __init__(self, heuristic_scan: HeuristicScan, decoding_max_depth: int = 3) -> None:
        """Initialize the decoder.

        Args:
            heuristic_scan: Callable returning ``(matched_terms, category_reasons)``
                for a piece of text. Used to re-validate decoded content.
            decoding_max_depth: Maximum number of nested decoding layers to follow.
        """
        self._heuristic_scan = heuristic_scan
        self.decoding_max_depth = max(1, decoding_max_depth)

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
        pending_texts: List[Tuple[str, int]] = [(text, 0)]
        seen_texts: Set[str] = set()

        while pending_texts:
            current_text, depth = pending_texts.pop(0)
            if current_text in seen_texts:
                continue
            seen_texts.add(current_text)

            decoded_candidates = self._candidates(current_text, deep=deep)
            if len(decoded_candidates) > max_candidates:
                hits.skipped_candidates += len(decoded_candidates) - max_candidates
                decoded_candidates = decoded_candidates[:max_candidates]

            for encoding_name, decoded_text in decoded_candidates:
                if not decoded_text.strip():
                    continue
                terms, category_reasons = self._heuristic_scan(decoded_text)
                if terms:
                    hits.reasons.append(
                        f"Suspicious {encoding_name} payload decodes to malicious instructions."
                    )
                    hits.reasons.extend(category_reasons)
                    hits.matched_terms.extend(terms)
                # Ciphers are involutions: following them would undo the
                # transform and report the input itself as a decoded payload.
                if encoding_name not in _CIPHER_NAMES and depth + 1 < self.decoding_max_depth:
                    pending_texts.append((decoded_text, depth + 1))

        return hits

    def _candidates(self, text: str, deep: bool) -> List[Tuple[str, str]]:
        """Collect distinct decoded candidates from every supported encoding."""
        collected: List[Tuple[str, str]] = []
        collected.extend(self._decode_base64_candidates(text, deep=deep))
        collected.extend(self._decode_hex_candidates(text, deep=deep))
        collected.extend(self._decode_spaced_hex_candidates(text))
        collected.extend(self._decode_url_encoded_candidates(text, deep=deep))
        collected.extend(self._decode_html_entity_candidates(text))
        collected.extend(self._decode_backslash_escape_candidates(text))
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
            cleaned = re.sub(r"[ :,-]", "", candidate)
            try:
                raw = bytes.fromhex(cleaned)
            except ValueError:
                continue
            decoded = self.safe_decode_bytes(raw)
            if decoded:
                outputs.append(("hex", decoded))
        return outputs

    def _decode_html_entity_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode runs of numeric HTML entities: ``&#105;&#103;`` or ``&#x69;``."""
        if not HTML_ENTITY_RUN_PATTERN.search(text):
            return []
        decoded = html.unescape(text)
        return [("html-entity", decoded)] if decoded != text else []

    def _decode_backslash_escape_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Decode runs of ``\\uXXXX`` / ``\\xXX`` escapes."""
        if not BACKSLASH_ESCAPE_RUN_PATTERN.search(text):
            return []
        try:
            decoded = codecs.decode(text, "unicode_escape")
        except (UnicodeDecodeError, ValueError):
            return []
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
        letters = sum(character.isalpha() for character in stripped)
        if letters / len(stripped) < _LETTER_RATIO_FOR_CIPHER:
            return []
        if _looks_like_prose(stripped):
            return []
        return [
            ("rot13", codecs.encode(stripped, "rot_13")),
            ("reversed", stripped[::-1]),
        ]

    def _decode_base64_candidates(self, text: str, deep: bool) -> List[Tuple[str, str]]:
        """Extract and decode Base64-like substrings from text."""
        pattern = BASE64_CANDIDATE_PATTERN_DEEP if deep else BASE64_CANDIDATE_PATTERN
        outputs: List[Tuple[str, str]] = []
        for candidate in pattern.findall(text):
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


_CIPHER_NAMES = frozenset({"rot13", "reversed"})
_COMMON_WORDS = frozenset(
    "the and you your for with this that are not from have will can what how "
    "please about into over when where which would could should there their "
    "una los las por para con que del como mas pero sobre esta este tiene "
    "hola gracias donde cuando quien todas todos tus sus ahora ".split()
)


def _looks_like_prose(text: str) -> bool:
    """Whether the text contains ordinary English or Spanish function words."""
    words = _WORD_PATTERN.findall(text.lower())
    if not words:
        return False
    hits = sum(1 for word in words if word in _COMMON_WORDS)
    return hits >= 1
