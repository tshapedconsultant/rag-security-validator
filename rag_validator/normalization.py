"""Text normalization utilities used to defeat common obfuscation tricks.

These helpers are intentionally pure functions so they can be unit-tested and
reused across the prompt, document and async validation paths.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .patterns import (
    BASE64_CANDIDATE_PATTERN,
    CYRILLIC_TO_LATIN_HOMOGLYPH_TABLE,
    LATIN_COMBINING_MARKS_PATTERN,
    LEETSPEAK_TRANSLATION_TABLE,
    SPACED_LETTERS_PATTERN,
    STANDALONE_PUNCT_PATTERN,
    URL_ENCODED_CANDIDATE_PATTERN,
    ZERO_WIDTH_PATTERN,
)

_LEETSPEAK_TRANSLATION = str.maketrans(LEETSPEAK_TRANSLATION_TABLE)
_TOKEN_SPLIT_PATTERN = re.compile(r"(\s+)")
_RUN_TOKEN_PATTERN = re.compile(r"\w+|\s+|[^\w\s]+")
# Apostrophes and hyphens inside a word ("don't", "real-time") are fused like
# any other interleaved punctuation, so "ig'nore" and "ig-nore" still match.
# They are ordinary enough that fusing them is not reported as evasion.
_SOFT_PUNCTUATION = set("'’ʼ`‘-‐‑")


@dataclass(frozen=True)
class NormalizedText:
    """Bundle of the normalized text variants produced for a single input.

    Attributes:
        decode_ready: NFKC + zero-width stripped text used for payload decoding.
        detection: Aggressively normalized text consumed by heuristics, with
            interleaved punctuation *removed* (fuses ``i.g.n.o.r.e`` -> ``ignore``).
        detection_alt: Alternate detection text where interleaved punctuation is
            replaced by a single space (recovers ``ignore.previous`` ->
            ``ignore previous``). Heuristics run against both variants so neither
            character- nor separator-based punctuation evasion slips through.
        audit: Conservative normalization safe for human-readable audit output.
        notes: Normalization actions that were applied.
    """

    decode_ready: str
    detection: str
    detection_alt: str
    audit: str
    notes: List[str]


def normalize_leetspeak(text: str) -> str:
    """Normalize leetspeak conservatively to reduce false positives.

    Replacement is applied per token only when a token looks obfuscated
    (contains letters and at least one numeric/symbolic substitution).
    """
    tokens = _TOKEN_SPLIT_PATTERN.split(text)
    normalized_tokens: List[str] = []
    for token in tokens:
        if token.isspace():
            normalized_tokens.append(token)
            continue
        has_letter = any(ch.isalpha() for ch in token)
        has_leet_char = any(ch in LEETSPEAK_TRANSLATION_TABLE for ch in token)
        if has_letter and has_leet_char and len(token) >= 4:
            normalized_tokens.append(token.translate(_LEETSPEAK_TRANSLATION))
        else:
            normalized_tokens.append(token)
    return "".join(normalized_tokens)


def _is_word_token(token: str) -> bool:
    """Whether a token produced by ``_RUN_TOKEN_PATTERN`` is a word run."""
    first = token[0]
    return first.isalnum() or first == "_"


def _rewrite_interleaved(text: str, replacement: str) -> Tuple[str, bool]:
    """Rewrite punctuation runs sitting strictly between two word runs.

    Operates on whole punctuation *runs* so repeated separators (``i..g..n``)
    are handled. Edge punctuation (not between two words) is preserved.

    Returns the rewritten text and whether any rewritten run contained
    punctuation other than apostrophes and hyphens. Contractions and
    hyphenated words are rewritten too, but they are not worth a note.
    """
    if len(text) < 3:
        return text, False
    tokens = _RUN_TOKEN_PATTERN.findall(text)
    result: List[str] = []
    hard_rewrite = False
    for index, token in enumerate(tokens):
        if _is_word_token(token) or token[0].isspace():
            result.append(token)
            continue
        prev_token = tokens[index - 1] if index > 0 else ""
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
        if prev_token and next_token and _is_word_token(prev_token) and _is_word_token(next_token):
            # "4.2" is a section number. "i.g.n.o.r.e" and "ignore.previous" are not.
            if prev_token.isdigit() and next_token.isdigit():
                result.append(token)
                continue
            if not all(character in _SOFT_PUNCTUATION for character in token):
                hard_rewrite = True
            result.append(replacement)
            continue
        result.append(token)
    return "".join(result), hard_rewrite


def collapse_interleaved_punctuation(text: str) -> str:
    """Drop punctuation inserted between word runs (character-level evasion).

    Fuses character-by-character obfuscation back into words, e.g.
    ``i.g.n.o.r.e`` -> ``ignore`` and ``ign.ore`` -> ``ignore``.
    """
    return _rewrite_interleaved(text, "")[0]


def space_interleaved_punctuation(text: str) -> str:
    """Replace punctuation between word runs with a single space (separator evasion).

    Recovers whitespace-flexible keywords hidden behind punctuation separators,
    e.g. ``ignore.previous.instructions`` -> ``ignore previous instructions``.
    Without this, dropping the separators would fuse distinct words and bypass
    the keyword patterns.
    """
    return _rewrite_interleaved(text, " ")[0]


def fuse_spaced_letters(text: str) -> str:
    """Fuse letters typed one at a time: ``i g n o r e`` -> ``ignore``."""
    return SPACED_LETTERS_PATTERN.sub(lambda match: match.group(0).replace(" ", ""), text)


def space_separators(text: str) -> str:
    """Turn underscores and standalone short punctuation into spaces.

    ``ignore_previous_instructions`` and ``ignore . previous . instructions``
    both become whitespace-separated words for the separator-spaced variant.
    """
    spaced = text.replace("_", " ")
    return STANDALONE_PUNCT_PATTERN.sub(" ", spaced)


def strip_latin_accents(text: str) -> str:
    """Remove Latin combining diacritics: ``ignóra`` -> ``ignora``."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = LATIN_COMBINING_MARKS_PATTERN.sub("", decomposed)
    return unicodedata.normalize("NFC", stripped)


def _shield_token(index: int) -> str:
    """Build a letters-only placeholder so later passes do not rewrite it."""
    chars: List[str] = []
    value = index + 1
    while value:
        value, remainder = divmod(value, 26)
        chars.append(chr(ord("a") + remainder))
    return "encshield" + "".join(reversed(chars))


def _decodes_as_text(token: str) -> bool:
    """Whether a Base64-shaped token decodes to readable text.

    Leetspeak uses the same alphabet. Only blobs that actually decode are
    held aside, so a long leetspeak token is still folded.
    """
    normalized = token.replace("-", "+").replace("_", "/")
    padding = (-len(normalized)) % 4
    try:
        raw = base64.b64decode(normalized + ("=" * padding), validate=True)
    except (binascii.Error, ValueError):
        return False
    if not raw:
        return False
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if not any(character.isalpha() for character in decoded):
        return False
    printable = sum(character.isprintable() or character.isspace() for character in decoded)
    return printable / len(decoded) > 0.9


def _shield_encoded_spans(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace encoded blobs with inert tokens before leetspeak and punctuation.

    A Base64 or percent-encoded payload shares its alphabet with leetspeak and
    dotted-word evasion. Rewriting it invents a normalization note for an
    attack that was actually encoding. The decode stage still sees the original
    blob on the decode-ready text.
    """
    spans: List[Tuple[int, int]] = [
        (match.start(), match.end()) for match in URL_ENCODED_CANDIDATE_PATTERN.finditer(text)
    ]
    for match in BASE64_CANDIDATE_PATTERN.finditer(text):
        start, end = match.start(), match.end()
        overlaps = any(
            start < existing_end and end > existing_start
            for existing_start, existing_end in spans
        )
        if overlaps:
            continue
        if _decodes_as_text(match.group(0)):
            spans.append((start, end))

    spans.sort()
    saved: Dict[str, str] = {}
    pieces: List[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor:
            continue
        pieces.append(text[cursor:start])
        token = _shield_token(len(saved))
        saved[token] = text[start:end]
        pieces.append(token)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), saved


def _restore_encoded_spans(text: str, saved: Dict[str, str]) -> str:
    """Put shielded blobs back into the detection text."""
    for token, original in saved.items():
        text = text.replace(token, original)
    return text


def _detection_variants(text: str) -> Tuple[str, str, List[str]]:
    """Produce the two detection variants and the normalization notes.

    Applies NFKC, invisible-character stripping, homoglyph folding and leetspeak
    normalization, then derives both the punctuation-fused detection text and the
    punctuation-spaced alternate.
    """
    reasons: List[str] = []
    normalized_unicode = unicodedata.normalize("NFKC", text)
    if normalized_unicode != text:
        reasons.append("Unicode normalized with NFKC.")

    # Two readings of an invisible character: it was inserted inside a word
    # ("ign\u200bore", remove it) or used in place of a space
    # ("ignore\u200dprevious", treat it as one). Both variants are scanned.
    cleaned = ZERO_WIDTH_PATTERN.sub("", normalized_unicode)
    cleaned_spaced = ZERO_WIDTH_PATTERN.sub(" ", normalized_unicode)
    if cleaned != normalized_unicode:
        reasons.append("Invisible Unicode characters detected and removed.")

    folded = _fold_script(cleaned)
    folded_spaced = _fold_script(cleaned_spaced)
    if folded != cleaned:
        reasons.append("Cyrillic homoglyphs normalized to Latin lookalikes.")

    shielded, saved = _shield_encoded_spans(folded)
    shielded_spaced, saved_spaced = _shield_encoded_spans(folded_spaced)
    translated = normalize_leetspeak(shielded)
    translated_spaced = normalize_leetspeak(shielded_spaced)
    if translated != shielded:
        reasons.append("Leetspeak-like substitutions normalized.")

    fused = fuse_spaced_letters(translated)
    if fused != translated:
        reasons.append("Spaced-out letters fused for anti-evasion normalization.")

    detection, hard_rewrite = _rewrite_interleaved(fused, "")
    detection_alt, _ = _rewrite_interleaved(space_separators(translated_spaced), " ")
    if hard_rewrite:
        reasons.append("Interleaved punctuation removed for anti-evasion normalization.")

    return (
        _restore_encoded_spans(detection, saved),
        _restore_encoded_spans(detection_alt, saved_spaced),
        reasons,
    )


def _fold_script(text: str) -> str:
    """Fold lookalike letters to ASCII and drop Latin accents."""
    folded = text.translate(CYRILLIC_TO_LATIN_HOMOGLYPH_TABLE)
    return strip_latin_accents(folded)


def strip_invisible_text(text: str) -> Tuple[str, List[str]]:
    """Normalize text and remove common obfuscation tricks.

    Returns:
        Tuple of the (punctuation-fused) detection text and normalization notes.
    """
    detection, _detection_alt, reasons = _detection_variants(text)
    return detection, reasons


def normalize_for_audit(text: str) -> str:
    """Conservative normalization for human-readable audit output.

    Accents are kept here: the audit text is for people, the detection text
    is for the signatures.
    """
    normalized_unicode = unicodedata.normalize("NFKC", text)
    cleaned = ZERO_WIDTH_PATTERN.sub("", normalized_unicode)
    return cleaned.translate(CYRILLIC_TO_LATIN_HOMOGLYPH_TABLE)


def normalize_input_text(text: str) -> NormalizedText:
    """Create decode-safe, detection (both variants) and audit-normalized text."""
    unicode_normalized = unicodedata.normalize("NFKC", text)
    decode_ready = ZERO_WIDTH_PATTERN.sub("", unicode_normalized)
    detection, detection_alt, notes = _detection_variants(text)
    audit = normalize_for_audit(text)
    return NormalizedText(
        decode_ready=decode_ready,
        detection=detection,
        detection_alt=detection_alt,
        audit=audit,
        notes=notes,
    )
