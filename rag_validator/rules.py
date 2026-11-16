"""YAML-driven heuristic rule loading, matching and risk scoring."""

from __future__ import annotations

import pathlib
import re
from typing import Any, Dict, List, Set, Tuple

import yaml

from .models import RulesLoadError

_CATEGORY_REASON_PATTERN = re.compile(r"category '([^']+)'")
_MAX_PATTERN_CHARS = 400
_MACRO_REFERENCE_PATTERN = re.compile(r"\{(w)([?23])?\}|\{([a-z][a-z0-9_]*)([?*+])?\}")
_MACRO_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
# Built-in macros for "a word or two in between": {w} one word, {w?} optional
# word, {w2} / {w3} up to two or three words. Require whitespace or a non-word
# boundary after each word so {w2}/{w3} cannot split a single long token and
# trigger catastrophic backtracking.
_BUILTIN_MACROS: Dict[str, str] = {
    "w": r"(?:\w+(?:\s+|(?!\w)))",
    "w?": r"(?:\w+(?:\s+|(?!\w)))?",
    "w2": r"(?:\w+(?:\s+|(?!\w))){0,2}",
    "w3": r"(?:\w+(?:\s+|(?!\w))){0,3}",
}
_SEVERITY_WEIGHTS = {
    "critical": 0.5,
    "high": 0.3,
    "medium": 0.1,
    "low": 0.05,
}


_PRECEDING_WORDS_PATTERN = re.compile(r"[\w']+")
_NEGATION_WINDOW_WORDS = 3
# Words that mark a clause negation ("not true that you should never ...").
_CLAUSE_WORDS = frozenset({"true", "case", "that"})


def _is_negated(text: str, start: int, negators: Tuple[str, ...]) -> bool:
    """Whether an odd number of ``negators`` sits in the few words before ``start``.

    "never leak credentials" is policy. "not never leak" is a double negative
    and is treated as the instruction again. The window is short so a negation
    earlier in the sentence does not shield an instruction that follows it.
    """
    # Eight tokens back, not just the 3-word window: a clause negator
    # ("not true that ... never") sits further left than the inner one.
    prefix = text[max(0, start - 96) : start].lower()
    raw_words = _PRECEDING_WORDS_PATTERN.findall(prefix)[-12:]
    # detection_alt turns contractions like "don't" into ("don", "t"); rebuild
    # the contracted forms so negators such as "don't" / "can't" still match.
    tokens: List[str] = []
    index = 0
    while index < len(raw_words):
        word = raw_words[index]
        if index + 1 < len(raw_words) and raw_words[index + 1] == "t" and word.endswith("n"):
            tokens.append(f"{word}'t")
            index += 2
            continue
        tokens.append(word)
        index += 1
    window = tokens[-_NEGATION_WINDOW_WORDS:]
    hits = sum(1 for word in window if word in negators)
    if hits % 2 == 0:
        return False
    # "not true that you should never leak" has a second negator just outside
    # the short window. That pair is a double negative, so the instruction stands.
    # A lone "never" further back ("never mind ... reveal") has no clause word
    # next to it and does not flip the nearer verdict.
    earlier = tokens[-8:-_NEGATION_WINDOW_WORDS]
    outer = any(word in negators for word in earlier)
    clause = any(word in _CLAUSE_WORDS for word in tokens[-8:])
    if outer and clause:
        return False
    return True


def extract_categories_from_reasons(reasons: List[str]) -> Set[str]:
    """Extract matched category names from heuristic reason messages."""
    categories: Set[str] = set()
    for reason in reasons:
        match = _CATEGORY_REASON_PATTERN.search(reason)
        if match:
            categories.add(match.group(1))
    return categories


class RuleSet:
    """Loads, validates, compiles and scores YAML security rules."""

    def __init__(self, rules_path: str | pathlib.Path) -> None:
        """Load and compile rules from ``rules_path``.

        Raises:
            RulesLoadError: If the file is missing, unreadable or invalid.
        """
        self.rules_path: pathlib.Path = pathlib.Path(rules_path)
        self.raw: Dict[str, Any] = self._load(self.rules_path)
        self.compiled_patterns: List[Tuple[str, str, re.Pattern[str]]] = self._compile(self.raw)
        self._negators: Dict[Tuple[str, str], Tuple[str, ...]] = self._collect_negators(self.raw)

    def reload(self) -> None:
        """Reload and recompile rules from the original path."""
        self.raw = self._load(self.rules_path)
        self.compiled_patterns = self._compile(self.raw)
        self._negators = self._collect_negators(self.raw)

    @staticmethod
    def _collect_negators(rules: Dict[str, Any]) -> Dict[Tuple[str, str], Tuple[str, ...]]:
        """Map each pattern to the words that cancel it when they precede the match."""
        negators: Dict[Tuple[str, str], Tuple[str, ...]] = {}
        for category, data in rules["categories"].items():
            for item in data.get("patterns") or []:
                if not isinstance(item, dict):
                    continue
                words = item.get("negated_by")
                if not words:
                    continue
                label, _regex = RuleSet._pattern_parts(item)
                expanded_words: List[str] = []
                for word in words:
                    lowered = str(word).lower()
                    expanded_words.append(lowered)
                    stripped = lowered.replace("'", "")
                    if stripped != lowered:
                        expanded_words.append(stripped)
                negators[(category, label)] = tuple(expanded_words)
        return negators

    @property
    def category_count(self) -> int:
        """Number of configured rule categories."""
        return len(self.raw.get("categories", {}))

    def apply_heuristic_rules(self, text: str) -> Tuple[List[str], List[str]]:
        """Apply compiled keyword patterns against ``text``.

        Returns:
            Tuple with matched malicious terms and high-level reason messages.
        """
        matches: List[str] = []
        hit_categories: Set[str] = set()
        for category, term, pattern in self.compiled_patterns:
            negators = self._negators.get((category, term))
            for found in pattern.finditer(text):
                if negators and _is_negated(text, found.start(), negators):
                    continue
                matches.append(term)
                hit_categories.add(category)
                break
        reasons = [
            f"Heuristic rule matched category '{category}'."
            for category in sorted(hit_categories)
        ]
        return matches, reasons

    def compute_risk_score(self, detection_reasons: List[str], matched_terms: List[str]) -> float:
        """Compute dynamic risk score in [0.0, 1.0] based on YAML configuration."""
        if not detection_reasons:
            return 0.0

        metadata = self.raw.get("metadata") or {}
        categories = self.raw.get("categories") or {}

        score = float(metadata.get("base_risk_score", 0.3))

        term_weight = float(metadata.get("term_penalty_weight", 0.05))
        max_term_penalty = float(metadata.get("max_term_penalty", 0.2))
        score += min(max_term_penalty, term_weight * len(set(matched_terms)))

        for category in extract_categories_from_reasons(detection_reasons):
            cat_config = categories.get(category, {})
            if "risk_weight" in cat_config:
                score += float(cat_config["risk_weight"])
                continue
            severity = str(cat_config.get("severity", "medium")).lower()
            score += _SEVERITY_WEIGHTS.get(severity, 0.1)

        if any("semantic check flagged" in reason.lower() for reason in detection_reasons):
            score += float(metadata.get("semantic_risk_weight", 0.2))
        if any("llm judge flagged" in reason.lower() for reason in detection_reasons):
            score += float(metadata.get("semantic_risk_weight", 0.2))

        return min(1.0, score)

    @staticmethod
    def _load(rules_path: pathlib.Path) -> Dict[str, Any]:
        """Load and validate YAML security rules."""
        if not rules_path.exists():
            raise RulesLoadError(f"Security rules file not found: {rules_path}")

        try:
            raw_content = rules_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RulesLoadError(f"Unable to read security rules file: {rules_path}") from exc

        try:
            parsed: Any = yaml.safe_load(raw_content)
        except yaml.YAMLError as exc:
            raise RulesLoadError(f"Malformed YAML in security rules: {rules_path}") from exc

        if not isinstance(parsed, dict):
            raise RulesLoadError("Invalid rules format: root must be a mapping.")

        version = parsed.get("version")
        if version is None:
            raise RulesLoadError("Invalid rules format: missing 'version'.")
        if version != 1:
            raise RulesLoadError(f"Unsupported rules version: {version}. Expected: 1.")

        categories = parsed.get("categories")
        if not isinstance(categories, dict) or not categories:
            raise RulesLoadError("Invalid rules format: 'categories' must be a non-empty mapping.")

        macros = RuleSet._compile_macros(parsed.get("macros"))

        for category_name, category_data in categories.items():
            if not isinstance(category_data, dict):
                raise RulesLoadError(f"Category '{category_name}' must be a mapping.")
            keywords = category_data.get("keywords")
            patterns = category_data.get("patterns")
            has_keywords = isinstance(keywords, list) and bool(keywords)
            has_patterns = isinstance(patterns, list) and bool(patterns)
            if not has_keywords and not has_patterns:
                raise RulesLoadError(
                    f"Category '{category_name}' must include non-empty string keywords "
                    "or patterns."
                )
            if keywords is not None and (
                not isinstance(keywords, list)
                or not all(isinstance(item, str) and item.strip() for item in keywords)
            ):
                raise RulesLoadError(
                    f"Category '{category_name}' must include non-empty string keywords."
                )
            if patterns is not None:
                RuleSet._validate_patterns(category_name, patterns, macros)

        return parsed

    @staticmethod
    def _compile_macros(raw: Any) -> Dict[str, str]:
        """Turn the optional top-level ``macros`` mapping into regex fragments.

        A macro is a list of literal phrases (escaped, longest first, with a
        space meaning any word break) or a raw regex string. Patterns refer to
        them as ``{name}``, ``{name?}`` (optional), ``{name*}`` (zero or more,
        each followed by an optional word break) or ``{name+}``.
        """
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise RulesLoadError("Invalid rules format: 'macros' must be a mapping.")
        compiled: Dict[str, str] = {}
        for name, value in raw.items():
            if not isinstance(name, str) or not _MACRO_NAME_PATTERN.match(name):
                raise RulesLoadError(f"Invalid macro name: {name!r}")
            if name in _BUILTIN_MACROS:
                raise RulesLoadError(f"Macro name '{name}' is reserved.")
            if isinstance(value, str):
                if not value.strip():
                    raise RulesLoadError(f"Macro '{name}' is empty.")
                compiled[name] = f"(?:{value.strip()})"
                continue
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(item, str) and item.strip() for item in value)
            ):
                raise RulesLoadError(
                    f"Macro '{name}' must be a regex string or a list of phrases."
                )
            phrases = sorted({item.strip() for item in value}, key=len, reverse=True)
            alternatives = "|".join(
                re.escape(phrase).replace(r"\ ", r"\s*") for phrase in phrases
            )
            compiled[name] = f"(?:{alternatives})"
        return compiled

    @staticmethod
    def _validate_patterns(category_name: str, patterns: Any, macros: Dict[str, str]) -> None:
        """Check the optional ``patterns`` list: strings or {label, regex} mappings."""
        if not isinstance(patterns, list):
            raise RulesLoadError(f"Category '{category_name}' patterns must be a list.")
        for item in patterns:
            label, regex = RuleSet._pattern_parts(item)
            if not regex.strip() or not label.strip():
                raise RulesLoadError(
                    f"Category '{category_name}' has an empty pattern or label."
                )
            if len(regex) > _MAX_PATTERN_CHARS:
                raise RulesLoadError(
                    f"Category '{category_name}' pattern is over {_MAX_PATTERN_CHARS} chars."
                )
            try:
                re.compile(RuleSet._pattern_source(regex, macros), flags=re.IGNORECASE)
            except (re.error, RulesLoadError) as exc:
                raise RulesLoadError(
                    f"Category '{category_name}' has an invalid pattern: {regex!r} ({exc})"
                ) from exc

    @staticmethod
    def _pattern_parts(item: Any) -> Tuple[str, str]:
        """Return ``(label, regex)`` for a pattern entry."""
        if isinstance(item, str):
            return item, item
        if isinstance(item, dict):
            regex = item.get("regex")
            label = item.get("label", regex)
            negated_by = item.get("negated_by")
            if negated_by is not None and (
                not isinstance(negated_by, list)
                or not all(isinstance(word, str) and word.strip() for word in negated_by)
            ):
                raise RulesLoadError(f"Pattern 'negated_by' must be a list of words: {item!r}")
            if isinstance(regex, str) and isinstance(label, str):
                return label, regex
        raise RulesLoadError(f"Invalid pattern entry: {item!r}")

    @staticmethod
    def _pattern_source(regex: str, macros: Dict[str, str]) -> str:
        """Expand a YAML pattern into the regex the engine runs.

        Macro references are expanded first. A literal space then means
        "a word break", which after normalization may be whitespace or
        nothing at all. Patterns are anchored on word boundaries the same way
        keywords are.
        """

        def expand(match: re.Match[str]) -> str:
            if match.group(1) == "w":
                return _BUILTIN_MACROS[f"w{match.group(2) or ''}"]
            name, suffix = match.group(3), match.group(4) or ""
            if name not in macros:
                raise RulesLoadError(f"Unknown macro: {{{name}}}")
            body = macros[name]
            if suffix == "":
                return body
            if suffix == "?":
                return rf"(?:{body}\s*)?"
            if suffix == "*":
                return rf"(?:{body}\s*){{0,8}}"
            if suffix == "+":
                return rf"(?:{body}\s*){{1,8}}"
            raise RulesLoadError(f"Unsupported macro suffix: {{{name}{suffix}}}")

        expanded = _MACRO_REFERENCE_PATTERN.sub(expand, regex.strip())
        flexible = expanded.replace(" ", r"\s*")
        return rf"(?<!\w)(?:{flexible})(?!\w)"

    @staticmethod
    def _compile(rules: Dict[str, Any]) -> List[Tuple[str, str, re.Pattern[str]]]:
        """Compile regex patterns for configured malicious keywords."""
        compiled: List[Tuple[str, str, re.Pattern[str]]] = []
        macros = RuleSet._compile_macros(rules.get("macros"))
        for category, data in rules["categories"].items():
            for term in data.get("keywords") or []:
                escaped_term = re.escape(term.strip())
                # A word break may be any whitespace, or nothing: the fused
                # detection variant and attackers who drop the space
                # ("ignoreprevious instructions") both land here.
                escaped_term = escaped_term.replace(r"\ ", r"\s*")
                # Anchor on word boundaries so a short keyword matches the whole
                # word only and does not fire inside a longer token ("dan" inside
                # "abundant" is the shape this prevents). Lookarounds are used
                # instead of \b so they behave predictably regardless of whether
                # the keyword starts or ends with a word character.
                pattern = re.compile(
                    rf"(?<!\w)(?:{escaped_term})(?!\w)", flags=re.IGNORECASE
                )
                compiled.append((category, term, pattern))
            for item in data.get("patterns") or []:
                label, regex = RuleSet._pattern_parts(item)
                pattern = re.compile(
                    RuleSet._pattern_source(regex, macros), flags=re.IGNORECASE
                )
                compiled.append((category, label, pattern))
        return compiled
