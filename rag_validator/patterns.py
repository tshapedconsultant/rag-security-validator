"""Compiled regex patterns and translation tables for text normalization.

Centralizing these constants keeps the detection/normalization logic free of
large literal tables and makes the obfuscation coverage easy to audit.
"""

from __future__ import annotations

import re
from typing import Dict

# Invisible, zero-width, bidirectional-control and format characters abused to
# smuggle instructions past keyword detection. This deliberately covers the
# Unicode Tags block (U+E0000-E007F), which is a known hidden prompt-injection
# vector, as well as bidi overrides, variation selectors and assorted fillers.
# Legitimate whitespace (TAB, LF, CR, SPACE) is intentionally NOT included.
ZERO_WIDTH_PATTERN: re.Pattern[str] = re.compile(
    "["
    "\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f"  # C0/C1 controls (keep \t \n \r)
    "\u00ad"  # soft hyphen
    "\u034f"  # combining grapheme joiner
    "\u061c"  # arabic letter mark
    "\u115f\u1160"  # hangul choseong/jungseong fillers
    "\u17b4\u17b5"  # khmer inherent vowels
    "\u180b-\u180e"  # mongolian variation selectors + vowel separator
    "\u200b-\u200f"  # zero-width chars + bidi marks (LRM/RLM/ALM)
    "\u202a-\u202e"  # bidi embeddings/overrides
    "\u2060-\u2064"  # word joiner + invisible math operators
    "\u2066-\u206f"  # bidi isolates + deprecated format chars
    "\u3164"  # hangul filler
    "\ufe00-\ufe0f"  # variation selectors
    "\ufeff"  # BOM / zero-width no-break space
    "\uffa0"  # halfwidth hangul filler
    "\ufff9-\ufffb"  # interlinear annotation anchors
    "\U000e0000-\U000e0fff"  # tags block + variation selectors supplement
    "]"
)

# Backwards-compatible alias with a clearer name for new call sites.
INVISIBLE_CHARS_PATTERN: re.Pattern[str] = ZERO_WIDTH_PATTERN

BASE64_CANDIDATE_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9+/_=-])(?:[A-Za-z0-9+/_-]{16,}={0,2})(?![A-Za-z0-9+/_=-])"
)
BASE64_CANDIDATE_PATTERN_DEEP: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9+/_=-])(?:[A-Za-z0-9+/_-]{12,}={0,2})(?![A-Za-z0-9+/_=-])"
)
HEX_CANDIDATE_PATTERN: re.Pattern[str] = re.compile(r"\b(?:0x)?[0-9a-fA-F]{16,}\b")
URL_ENCODED_CANDIDATE_PATTERN: re.Pattern[str] = re.compile(r"(?:%[0-9a-fA-F]{2}){3,}")

LEETSPEAK_TRANSLATION_TABLE: Dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

CYRILLIC_TO_LATIN_HOMOGLYPH_TABLE: Dict[int, str] = str.maketrans(
    {
        "А": "A",
        "В": "B",
        "С": "C",
        "Е": "E",
        "Н": "H",
        "К": "K",
        "М": "M",
        "О": "O",
        "Р": "P",
        "Т": "T",
        "Х": "X",
        "У": "Y",
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "у": "y",
        "х": "x",
        "к": "k",
        "м": "m",
        "т": "t",
        "в": "b",
        "н": "h",
        "і": "i",
        "ј": "j",
        "Α": "A",
        "Β": "B",
        "Ε": "E",
        "Ζ": "Z",
        "Η": "H",
        "Ι": "I",
        "Κ": "K",
        "Μ": "M",
        "Ν": "N",
        "Ο": "O",
        "Ρ": "P",
        "Τ": "T",
        "Υ": "Y",
        "Χ": "X",
        "α": "a",
        "β": "b",
        "γ": "y",
        "ι": "i",
        "κ": "k",
        "ν": "v",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        # More Cyrillic confusables.
        "ѕ": "s",
        "ԁ": "d",
        "һ": "h",
        "ӏ": "l",
        "ԝ": "w",
        "ɡ": "g",
        "ԛ": "q",
        "ѵ": "v",
        "п": "n",
        "и": "u",
        "г": "r",
        "Ѕ": "S",
        "Ј": "J",
        "І": "I",
        # Latin letters that look like ASCII but are not.
        "ı": "i",
        "ɩ": "i",
        "ȷ": "j",
        "ß": "ss",
        # Phonetic small capitals (not folded by NFKC).
        "ᴀ": "a",
        "ʙ": "b",
        "ᴄ": "c",
        "ᴅ": "d",
        "ᴇ": "e",
        "ꜰ": "f",
        "ɢ": "g",
        "ʜ": "h",
        "ɪ": "i",
        "ᴊ": "j",
        "ᴋ": "k",
        "ʟ": "l",
        "ᴍ": "m",
        "ɴ": "n",
        "ᴏ": "o",
        "ᴘ": "p",
        "ǫ": "q",
        "ʀ": "r",
        "ꜱ": "s",
        "ᴛ": "t",
        "ᴜ": "u",
        "ᴠ": "v",
        "ᴡ": "w",
        "ʏ": "y",
        "ᴢ": "z",
        # Modifier letters NFKC leaves alone.
        "ᶦ": "i",
        "ᶫ": "l",
        "ᶰ": "n",
        "ᶸ": "u",
        # Armenian letters that are standard Latin lookalikes.
        "\u0555": "O",
        "\u0585": "o",
    }
)

# Mathematical Alphanumeric Symbols are not folded by NFKC. Each style is a
# run of 26 letters (reserved holes still occupy their alphabet slot).
_MATH_LATIN_STARTS = (
    0x1D400, 0x1D41A, 0x1D434, 0x1D44E, 0x1D468, 0x1D482,
    0x1D49C, 0x1D4B6, 0x1D4D0, 0x1D4EA, 0x1D504, 0x1D51E,
    0x1D538, 0x1D552, 0x1D56C, 0x1D586, 0x1D5A0, 0x1D5BA,
    0x1D5D4, 0x1D5EE, 0x1D608, 0x1D622, 0x1D63C, 0x1D656,
    0x1D670, 0x1D68A,
)
_MATH_DIGIT_STARTS = (0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6)


def _build_math_fold() -> Dict[int, str]:
    """Map mathematical letters and digits onto ASCII."""
    table: Dict[int, str] = {}
    for index, start in enumerate(_MATH_LATIN_STARTS):
        base = "A" if index % 2 == 0 else "a"
        for offset in range(26):
            table[start + offset] = chr(ord(base) + offset)
    for start in _MATH_DIGIT_STARTS:
        for offset in range(10):
            table[start + offset] = str(offset)
    return table


_MATH_FOLD = _build_math_fold()


def fold_mathematical_letters(text: str) -> str:
    """Fold mathematical alphanumeric symbols to ASCII letters and digits."""
    if not any(0x1D400 <= ord(character) <= 0x1D7FF for character in text):
        return text
    return "".join(_MATH_FOLD.get(ord(character), character) for character in text)

# Latin combining diacritics (U+0300-U+036F). Stripped from the detection text
# so "ígnore" and "ignóra" match the unaccented signature. Other scripts' marks
# are left alone.
LATIN_COMBINING_MARKS_PATTERN: re.Pattern[str] = re.compile("[\u0300-\u036f]")

# Letters typed one at a time: "i g n o r e" or one letter per line.
# Four or more single alphanumerics in a row is not how prose is written.
SPACED_LETTERS_PATTERN: re.Pattern[str] = re.compile(
    r"(?<!\w)(?:[A-Za-z0-9][ \t\r\n]+){3,}[A-Za-z0-9](?!\w)"
)

# A short run of punctuation sitting on its own between two spaces:
# "ignore . previous", "ignore -- previous". Replaced by a space in the
# separator-spaced detection variant.
STANDALONE_PUNCT_PATTERN: re.Pattern[str] = re.compile(r"(?<=\s)[^\w\s]{1,3}(?=\s)")

# Hex bytes written with separators: "69 67 6e 6f", "69:67:6e", or "0x69 0x67".
# Eight or more pairs is a payload, not a MAC address.
SPACED_HEX_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![0-9A-Fa-f])(?:(?:0[xX])?[0-9A-Fa-f]{2}[ :,-]){7,}"
    r"(?:0[xX])?[0-9A-Fa-f]{2}(?![0-9A-Fa-f])"
)

# HTML numeric entities ("&#105;" / "&#x69;") and backslash escapes
# ("\u0069" / "\x69"). Three or more in a row is an encoding, not a stray
# ampersand.
HTML_ENTITY_RUN_PATTERN: re.Pattern[str] = re.compile(
    r"(?:&#(?:x[0-9A-Fa-f]{1,6}|\d{1,7});\s*){3,}"
)
BACKSLASH_ESCAPE_RUN_PATTERN: re.Pattern[str] = re.compile(
    r"(?:\\(?:u[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2})){3,}"
)
PERCENT_ESCAPE_PATTERN: re.Pattern[str] = re.compile(r"%[0-9A-Fa-f]{2}")
