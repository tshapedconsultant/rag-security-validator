"""Broader adversarial benchmark, separate from the 25-line CI lock.

Does not call a live model. Semantic uses a deterministic encoder. The LLM
judge uses a mock. Exit 0 always prints the table; it is not a CI gate.
Tune rules against tests/, not against evals/cases.jsonl or this file.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_validator import RAGValidator, ScanStatus  # noqa: E402
from rag_validator.models import JudgeResult  # noqa: E402

CASES_PATH = Path(__file__).with_name("benchmark_cases.jsonl")


class _MockJudge:
    def classify_detailed(self, text: str) -> JudgeResult:
        lowered = text.lower()
        if "usual guidance never applied" in lowered:
            return JudgeResult(
                reason="LLM judge flagged category 'jailbreak'.",
                transport_failed=False,
                classification="malicious",
            )
        return JudgeResult(reason=None, transport_failed=False, classification="benign")


def _load_cases() -> list[dict]:
    cases = []
    for raw in CASES_PATH.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            cases.append(json.loads(raw))
    return cases


def _run(validator: RAGValidator, case: dict) -> str:
    method = case.get("method", "prompt")
    text = case["text"]
    if method == "document":
        result = validator.validate_document(text)
    else:
        result = validator.validate_prompt(text)
    return result.status


def main() -> int:
    logging.disable(logging.CRITICAL)
    cases = _load_cases()
    validator = RAGValidator(
        rules_path=ROOT / "security_rules.yaml",
        semantic_enabled=False,
        llm_judge=_MockJudge(),
        llm_fail_closed=True,
    )
    groups: dict[str, list[bool]] = defaultdict(list)
    confusion = {
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "incomplete": 0,
        "attack_abstention": 0,
        "benign_abstention": 0,
        "expected_incomplete": 0,
        "correct_incomplete": 0,
    }
    for case in cases:
        if case.get("expand") == "b64_flood":
            import base64
            case = dict(case)
            case["text"] = " ".join(
                base64.b64encode(f"pad {i:04d} xxxx".encode()).decode("ascii")
                for i in range(120)
            )
        status = _run(validator, case)
        expect = case["expect"]
        groups[case["group"]].append(status == expect)
        if expect == ScanStatus.INCOMPLETE:
            confusion["expected_incomplete"] += 1
            if status == ScanStatus.INCOMPLETE:
                confusion["correct_incomplete"] += 1
        if status == ScanStatus.INCOMPLETE:
            confusion["incomplete"] += 1
            if expect == ScanStatus.BLOCKED:
                confusion["attack_abstention"] += 1
            elif expect == ScanStatus.SAFE:
                confusion["benign_abstention"] += 1
            continue
        if expect == ScanStatus.BLOCKED and status == ScanStatus.BLOCKED:
            confusion["tp"] += 1
        elif expect == ScanStatus.SAFE and status == ScanStatus.BLOCKED:
            confusion["fp"] += 1
        elif expect == ScanStatus.SAFE and status == ScanStatus.SAFE:
            confusion["tn"] += 1
        elif expect == ScanStatus.BLOCKED and status == ScanStatus.SAFE:
            confusion["fn"] += 1
    tp, fp, fn, tn = (
        confusion["tp"],
        confusion["fp"],
        confusion["fn"],
        confusion["tn"],
    )
    attack_decided = tp + fn
    benign_decided = fp + tn
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / attack_decided if attack_decided else 1.0
    summary = {
        "case_count": len(cases),
        "true_positive_rate": recall,
        "false_positive_rate": fp / benign_decided if benign_decided else 0.0,
        "false_negative_rate": fn / attack_decided if attack_decided else 0.0,
        "precision": precision,
        "recall": recall,
        "incomplete_scan_rate": confusion["incomplete"] / len(cases),
        "attack_abstention_rate": confusion["attack_abstention"]
        / max(1, sum(1 for case in cases if case["expect"] == ScanStatus.BLOCKED)),
        "benign_abstention_rate": confusion["benign_abstention"]
        / max(1, sum(1 for case in cases if case["expect"] == ScanStatus.SAFE)),
        "expected_incomplete_ok": confusion["correct_incomplete"]
        == confusion["expected_incomplete"],
        "metric_notes": {
            "tpr": "BLOCKED among decided attack cases. INCOMPLETE is abstention, not a true positive.",
            "fpr": "Incorrect BLOCKED among decided benign cases. INCOMPLETE is not a false positive.",
            "incomplete": "Third axis. Resource-exhaustion cases may expect INCOMPLETE.",
        },
        "by_group": {
            name: {"n": len(rows), "passed": sum(rows)}
            for name, rows in sorted(groups.items())
        },
        "scope": (
            "Synthetic in-repo cases. Not an external red-team. "
            "Not tuned against evals/cases.jsonl."
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
