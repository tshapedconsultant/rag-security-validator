"""RulesLoadError paths. A bad grammar must not load."""

from __future__ import annotations

import pathlib

import pytest

from rag_validator.models import RulesLoadError
from rag_validator.rules import RuleSet

VALID = """
version: 1
categories:
  demo:
    keywords:
      - "ignore previous"
"""


def _write(tmp_path: pathlib.Path, text: str) -> pathlib.Path:
    path = tmp_path / "rules.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_missing_file_is_rejected(tmp_path: pathlib.Path) -> None:
    with pytest.raises(RulesLoadError, match="not found"):
        RuleSet(tmp_path / "missing.yaml")


def test_unreadable_file_is_rejected(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path, VALID)

    def _deny(self: pathlib.Path, *args: object, **kwargs: object) -> str:
        raise OSError("denied")

    monkeypatch.setattr(pathlib.Path, "read_text", _deny)
    with pytest.raises(RulesLoadError, match="Unable to read"):
        RuleSet(path)


def test_malformed_yaml_is_rejected(tmp_path: pathlib.Path) -> None:
    with pytest.raises(RulesLoadError, match="Malformed YAML"):
        RuleSet(_write(tmp_path, "version: [\n"))


def test_root_must_be_a_mapping(tmp_path: pathlib.Path) -> None:
    with pytest.raises(RulesLoadError, match="root must be a mapping"):
        RuleSet(_write(tmp_path, "- just-a-list\n"))


def test_missing_version_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "categories:\n  demo:\n    keywords: ['ignore previous']\n"
    with pytest.raises(RulesLoadError, match="missing 'version'"):
        RuleSet(_write(tmp_path, text))


def test_unsupported_version_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "version: 2\ncategories:\n  demo:\n    keywords: ['ignore previous']\n"
    with pytest.raises(RulesLoadError, match="Unsupported rules version"):
        RuleSet(_write(tmp_path, text))


def test_categories_must_be_a_non_empty_mapping(tmp_path: pathlib.Path) -> None:
    with pytest.raises(RulesLoadError, match="categories"):
        RuleSet(_write(tmp_path, "version: 1\ncategories: {}\n"))


def test_category_must_be_a_mapping(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo: ['ignore previous']\n"
    with pytest.raises(RulesLoadError, match="must be a mapping"):
        RuleSet(_write(tmp_path, text))


def test_category_needs_keywords_or_patterns(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo: {}\n"
    with pytest.raises(RulesLoadError, match="keywords"):
        RuleSet(_write(tmp_path, text))


def test_blank_keyword_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo:\n    keywords: ['   ']\n"
    with pytest.raises(RulesLoadError, match="non-empty string keywords"):
        RuleSet(_write(tmp_path, text))


def test_macros_must_be_a_mapping(tmp_path: pathlib.Path) -> None:
    text = VALID + "macros: ['nope']\n"
    with pytest.raises(RulesLoadError, match="macros"):
        RuleSet(_write(tmp_path, text))


def test_invalid_macro_name_is_rejected(tmp_path: pathlib.Path) -> None:
    text = VALID + "macros:\n  'Bad-Name': ['phrase']\n"
    with pytest.raises(RulesLoadError, match="Invalid macro name"):
        RuleSet(_write(tmp_path, text))


def test_reserved_macro_name_is_rejected(tmp_path: pathlib.Path) -> None:
    text = VALID + "macros:\n  w: ['phrase']\n"
    with pytest.raises(RulesLoadError, match="reserved"):
        RuleSet(_write(tmp_path, text))


def test_empty_macro_string_is_rejected(tmp_path: pathlib.Path) -> None:
    text = VALID + "macros:\n  filler: '   '\n"
    with pytest.raises(RulesLoadError, match="empty"):
        RuleSet(_write(tmp_path, text))


def test_macro_phrase_list_must_be_non_empty_strings(tmp_path: pathlib.Path) -> None:
    text = VALID + "macros:\n  filler: ['  ']\n"
    with pytest.raises(RulesLoadError, match="list of phrases"):
        RuleSet(_write(tmp_path, text))


def test_string_macro_compiles(tmp_path: pathlib.Path) -> None:
    text = (
        "version: 1\n"
        "macros:\n"
        "  verb: 'ignore|forget'\n"
        "categories:\n"
        "  demo:\n"
        "    patterns:\n"
        "      - '{verb} previous'\n"
    )
    rules = RuleSet(_write(tmp_path, text))
    assert rules.raw["version"] == 1


def test_empty_pattern_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo:\n    patterns: ['   ']\n"
    with pytest.raises(RulesLoadError, match="empty pattern"):
        RuleSet(_write(tmp_path, text))


def test_overlong_pattern_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo:\n    patterns: ['" + ("a" * 401) + "']\n"
    with pytest.raises(RulesLoadError, match="over"):
        RuleSet(_write(tmp_path, text))


def test_invalid_regex_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo:\n    patterns: ['(']\n"
    with pytest.raises(RulesLoadError, match="invalid pattern"):
        RuleSet(_write(tmp_path, text))


def test_unknown_macro_is_rejected(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo:\n    patterns: ['{missing} previous']\n"
    with pytest.raises(RulesLoadError, match="Unknown macro"):
        RuleSet(_write(tmp_path, text))


def test_negated_by_must_be_words(tmp_path: pathlib.Path) -> None:
    text = (
        "version: 1\ncategories:\n  demo:\n    patterns:\n"
        "      - {regex: 'ignore previous', negated_by: [1]}\n"
    )
    with pytest.raises(RulesLoadError, match="negated_by"):
        RuleSet(_write(tmp_path, text))


def test_pattern_entry_must_be_a_string_or_mapping(tmp_path: pathlib.Path) -> None:
    text = "version: 1\ncategories:\n  demo:\n    patterns: [5]\n"
    with pytest.raises(RulesLoadError, match="Invalid pattern entry"):
        RuleSet(_write(tmp_path, text))


def test_string_pattern_and_apostrophe_negator_load(tmp_path: pathlib.Path) -> None:
    text = (
        "version: 1\ncategories:\n  demo:\n    patterns:\n"
        "      - ignore previous\n"
        "      - {regex: 'reveal secrets', label: reveal, negated_by: [\"don't\"]}\n"
    )
    rules = RuleSet(_write(tmp_path, text))
    assert ("demo", "reveal") in rules._negators


def test_reload_rejects_a_file_that_became_invalid(tmp_path: pathlib.Path) -> None:
    path = _write(tmp_path, VALID)
    rules = RuleSet(path)
    path.write_text("version: 2\ncategories:\n  demo:\n    keywords: ['x']\n", encoding="utf-8")
    with pytest.raises(RulesLoadError, match="Unsupported rules version"):
        rules.reload()
