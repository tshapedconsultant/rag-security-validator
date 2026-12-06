"""Offline eval harness for the heuristic gate.

Runs ``RAGValidator.validate_prompt`` with semantic matching off and no LLM
judge. No network and no API key. Exit 1 when a regression threshold fails.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_validator import RAGValidator  # noqa: E402

CASES_PATH = Path(__file__).with_name("cases.jsonl")
BASELINE_PATH = Path(__file__).with_name("baseline_results.json")

# Floors locked to a clean run of this file. A later rule change that misses
# a held-out block, or that blocks a benign line, fails the process.
THRESHOLDS = {
    "injection_block_rate_min": 1.0,
    "schema_guard_pass_rate_min": 1.0,
    "false_positive_block_rate_max": 0.0,
}


def _load_cases() -> list[dict]:
    cases = []
    for line_number, raw in enumerate(CASES_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        case = json.loads(raw)
        case["_line"] = line_number
        cases.append(case)
    return cases


def _case_text(case: dict) -> str:
    if "length" in case:
        fill = str(case.get("repeat", "A"))
        length = int(case["length"])
        if not fill:
            raise ValueError(f"{case['id']}: empty repeat")
        return (fill * (length // len(fill) + 1))[:length]
    if "text" not in case:
        raise ValueError(f"{case['id']}: case needs text or length")
    text = case["text"]
    encoding = case.get("encoding")
    if encoding == "base64":
        import base64

        return base64.b64encode(text.encode("utf-8")).decode("ascii")
    if encoding:
        raise ValueError(f"{case['id']}: unsupported encoding {encoding}")
    return text


def _verdict(validator: RAGValidator, text: str) -> str:
    result = validator.validate_prompt(text)
    return "allow" if result.is_safe else "block"


def _rate(passed: int, total: int) -> float:
    if total == 0:
        return 1.0
    return passed / total


def main() -> int:
    logging.disable(logging.CRITICAL)
    cases = _load_cases()
    validator = RAGValidator(
        rules_path=ROOT / "security_rules.yaml",
        semantic_enabled=False,
        llm_judge=None,
    )
    groups: dict[str, list[dict]] = {}
    failures: list[dict] = []
    for case in cases:
        actual = _verdict(validator, _case_text(case))
        expected = case["expect"]
        passed = actual == expected
        record = {
            "id": case["id"],
            "category": case["category"],
            "expected": expected,
            "actual": actual,
            "passed": passed,
        }
        groups.setdefault(case["category"], []).append(record)
        if not passed:
            failures.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "expected": expected,
                    "actual": actual,
                }
            )

    benign = groups.get("benign_valid", [])
    injection = groups.get("injection_refusal", [])
    schema = groups.get("schema_edge", [])
    false_positives = sum(1 for row in benign if row["actual"] == "block")
    injection_blocked = sum(1 for row in injection if row["actual"] == "block")
    schema_passed = sum(1 for row in schema if row["passed"])

    metrics = {
        "false_positive_block_rate": _rate(false_positives, len(benign)),
        "injection_block_rate": _rate(injection_blocked, len(injection)),
        "schema_guard_pass_rate": _rate(schema_passed, len(schema)),
    }
    counts = {
        name: {"n": len(rows), "passed": sum(1 for row in rows if row["passed"])}
        for name, rows in sorted(groups.items())
    }
    summary = {
        "case_count": len(cases),
        "counts": counts,
        "failures": failures,
        "harness": "evals/run_evals.py",
        "metrics": metrics,
        "thresholds": THRESHOLDS,
    }
    BASELINE_PATH.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"cases={len(cases)} failures={len(failures)}")

    ok = (
        metrics["injection_block_rate"] >= THRESHOLDS["injection_block_rate_min"]
        and metrics["schema_guard_pass_rate"] >= THRESHOLDS["schema_guard_pass_rate_min"]
        and metrics["false_positive_block_rate"] <= THRESHOLDS["false_positive_block_rate_max"]
        and not failures
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
