"""Locate packaged default configuration (YAML rules and signatures).

When installed from a wheel, the YAML files are bundled inside the package under
``rag_validator/data/``. When running from a source checkout they live at the
repository root. These helpers resolve whichever copy is available so the CLI,
the API service and library users get sensible defaults out of the box.
"""

from __future__ import annotations

import pathlib
from importlib import resources

_PACKAGE = "rag_validator"
_RULES_FILENAME = "security_rules.yaml"
_SIGNATURES_FILENAME = "semantic_signatures.yaml"


def _bundled(name: str) -> pathlib.Path | None:
    """Return the path of a YAML file bundled inside the installed package."""
    try:
        candidate = resources.files(_PACKAGE).joinpath("data").joinpath(name)
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        return None
    try:
        if candidate.is_file():
            return pathlib.Path(str(candidate))
    except (FileNotFoundError, OSError):
        return None
    return None


def _repo_root(name: str) -> pathlib.Path | None:
    """Return the path of a YAML file sitting next to the package directory."""
    candidate = pathlib.Path(__file__).resolve().parent.parent / name
    return candidate if candidate.is_file() else None


def _resolve(name: str) -> pathlib.Path:
    for getter in (_bundled, _repo_root):
        found = getter(name)
        if found is not None:
            return found
    # Last resort: preserve the original cwd-relative behavior.
    return pathlib.Path(name)


def default_rules_path() -> pathlib.Path:
    """Return the best available path to ``security_rules.yaml``."""
    return _resolve(_RULES_FILENAME)


def default_signatures_path() -> pathlib.Path:
    """Return the best available path to ``semantic_signatures.yaml``."""
    return _resolve(_SIGNATURES_FILENAME)
