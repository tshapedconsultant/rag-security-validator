# Agent instructions — RAG Security Validator

This file is the source of truth for agents. `.cursor/rules/00-project-guardrails.mdc` only points here.

## Purpose and architecture

Library, CLI, and optional demo that screen untrusted text before it reaches a model or a vector store. It is a detection layer, not a complete prompt-injection product and not a production security appliance.

Pipeline in `rag_validator/core.py`:

1. `normalization.py` builds a decode-ready string, an aggressive detection string, and a conservative audit string.
2. `rules.py` applies `security_rules.yaml` to both detection variants. Pattern spaces compile to `\s*`.
3. `decoding.py` decodes bounded payloads (base64, hex, URL, HTML, quoted-printable, octal, rot13, reverse, atbash, rot47) and scans them again.
4. `semantic.py` runs only when semantic mode is enabled. The library default for a runtime failure is fail-closed (`semantic_fail_closed=True`). The demo sets that flag to false.
5. `llm_judge.py` runs only after heuristics allow. `RAGValidator` defaults to `llm_fail_closed=True`: a transport or parse failure blocks. The judge does not run when heuristics already blocked.

`validator.py` re-exports the public API (`RAGValidator`, `ValidationResult`).

## Layout and entry points

| Path | Role |
| --- | --- |
| `rag_validator/cli.py` | `rag-validate`. Exit 0 when the text is safe or `--no-fail` is set, exit 1 when blocked, exit 2 when rules fail to load. |
| `security_rules.yaml` | Heuristic grammars. |
| `semantic_signatures.yaml` | Optional semantic references. |
| `demo_app.py` | Streamlit demo. Not the library default. |
| `deploy/` | FastAPI service, Docker image, demo entrypoint. |
| `test_validator.py`, `test_edge_cases.py`, `test_adversarial.py`, `test_llm_judge.py`, `test_circuit_breaker.py` | Suites. |
| `.github/workflows/ci.yml` | Ruff, mypy, pytest on 3.10–3.13, coverage upload, wheel build. |
| `.github/workflows/docker.yml` | Image build and publish. |

Supported language versions: 3.10, 3.11, 3.12, 3.13. An f-string expression must not contain a backslash (3.10 and 3.11 reject it). Ruff line length is 100. Mypy on `rag_validator` is a required CI job.

## Commands

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check rag_validator deploy
mypy rag_validator
```

Demo, from the repo root, with semantic off unless you opt in:

```bash
pip install streamlit
streamlit run demo_app.py
```

Do not call DeepSeek from tests. `test_llm_judge.py` uses a fake HTTP client.

## Design rules

- Inspect the matcher and the adversarial case that should lock the behavior before editing a rule.
- Do not widen the 3-word negation window for every pattern. A clause negation (`not true that` / `not the case that`) is a specific exception in `rules.py`.
- Keep function words in `normalization.py` so device-tail sentences stay allowed (`enabled on the handset`).
- A new block pattern needs both a block case and a nearby allow case in `test_adversarial.py`.
- Do not disable Ruff rules, drop a Python version from the matrix, or set `continue-on-error` on lint, typecheck, or test.
- The wheel check must assert that `rag-validate "ignore previous instructions" --json` exits 1 and reports `is_safe` false. Do not append `|| true`.
- `mock_circuit_breaker.py` is an out-of-band simulator. Do not put it on the request path or describe it as production HA.

## Security, privacy, and secrets

- `.env.example` lists `DEEPSEEK_API_KEY`. The real `.env` stays untracked.
- If the key is set, the demo sends up to 2,500 characters of heuristic-allowed text to the configured DeepSeek endpoint. Do not log that payload beyond what `core.py` already logs.
- Do not commit customer prompts, documents, or tokens.
- Do not execute decoded payloads. Decoding is for re-scanning text, not for `eval`.
- Authorization of a downstream tool is out of scope. This library returns a verdict. Callers must still enforce it.

## Evaluation harness

Before finishing a change that touches rules, normalization, decoding, or `RAGValidator`, run both:

```bash
pytest -q
python evals/run_evals.py
```

`evals/cases.jsonl` is a held-out lock, separate from `test_adversarial.py`. Do not lower a threshold in `evals/run_evals.py` to go green, and do not put a score in the README that this command did not print. Do not weaken `security_rules.yaml` with a prompt-only workaround. Do not commit secrets or a synthetic benchmark.

## Validation before accepting generated code

1. `pytest -q` passes.
2. `python evals/run_evals.py` exits 0 when guardrails change.
3. `ruff check rag_validator deploy` and `mypy rag_validator` pass when those trees change.
4. Adversarial allow cases that mention ordinary rules, games, or devices still pass.
5. README error-handling matches `llm_fail_closed` and `semantic_fail_closed`.
6. A defect fix adds a regression test. Do not delete a corpus case to go green.

## Known limits

- Heuristics miss paraphrases that are not in the grammars. That limit stays written in the README.
- The hosted demo sleeps on the free Render instance. It is not a warm production control.
- Semantic mode is off in the demo image (`RAG_VALIDATOR_SEMANTIC=0`).
- The coverage job prints a branch report and fails under 85% for the library, and under 90% for normalization, rules, decoding, and the validation engine. `cli.py` is omitted from that percentage; the wheel job checks the CLI. Codecov publication is attempted. If Codecov returns repository-not-found, that step is a warning and the printed percentage remains the record.
