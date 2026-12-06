"""Fail when a critical module drops under 90% branch coverage.

The package gate (85%) is ``fail_under`` in pyproject.toml. ``cli.py`` and
``__main__.py`` are omitted there: pytest does not import them, and the wheel
job checks the CLI process.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CRITICAL = {
    "rag_validator/normalization.py": 90.0,
    "rag_validator/rules.py": 90.0,
    "rag_validator/decoding.py": 90.0,
    "rag_validator/core.py": 90.0,
}


def main() -> int:
    report = json.loads(Path("coverage.json").read_text(encoding="utf-8"))
    files = {name.replace("\\", "/"): info for name, info in report["files"].items()}
    failed = False
    for suffix, minimum in CRITICAL.items():
        matches = [info for name, info in files.items() if name.endswith(suffix)]
        if len(matches) != 1:
            print(f"missing coverage entry for {suffix}")
            failed = True
            continue
        percent = float(matches[0]["summary"]["percent_covered"])
        status = "ok" if percent + 1e-9 >= minimum else "below minimum"
        print(f"{suffix}: {percent:.2f}% (minimum {minimum:.0f}%) {status}")
        if status != "ok":
            failed = True
    total = float(report["totals"]["percent_covered"])
    print(f"library branch coverage, CLI omitted: {total:.2f}%")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
