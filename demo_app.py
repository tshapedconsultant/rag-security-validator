"""Public Streamlit console for the RAG security validator.

Heuristic core always runs. An optional LLM judge classifies residual
allows. Semantic matching is off unless ``RAG_VALIDATOR_SEMANTIC=1``.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
from dataclasses import asdict
from typing import Optional

import streamlit as st

from demo_scenarios import SCENARIOS, Scenario
from rag_validator.llm_judge import DeepSeekJudge
from validator import RAGValidator, ValidationResult

_LOG = logging.getLogger("rag_validator.demo")

_MAX_UPLOAD_BYTES = 2 * 1024 * 1024
_MAX_DOCUMENT_CHARS = 200_000
_DISPLAY_CHARS = 4_000

_MODE_LABELS = {
    "prompt": "Prompt, before generation",
    "document": "Document, before indexing",
}
_LABEL_TO_MODE = {label: mode for mode, label in _MODE_LABELS.items()}

_CATEGORY_LABELS = {
    "prompt_injection": "instruction override",
    "jailbreak": "jailbreak",
    "data_exfiltration": "exfiltration",
}
_CATEGORY_PATTERN = re.compile(r"category '([^']+)'")

_NOTE_COPY = {
    "Unicode normalized with NFKC.": (
        "Unicode compatibility form (NFKC) folded fullwidth and compatibility characters."
    ),
    "Invisible Unicode characters detected and removed.": (
        "Invisible or bidi-control characters were removed before matching."
    ),
    "Cyrillic homoglyphs normalized to Latin lookalikes.": (
        "Cyrillic or Greek lookalikes were folded to Latin."
    ),
    "Leetspeak-like substitutions normalized.": (
        "Leetspeak was folded back to letters, per token, and only where the token "
        "already looked obfuscated."
    ),
    "Interleaved punctuation removed for anti-evasion normalization.": (
        "Punctuation inserted inside a word was removed so the signature could be read."
    ),
    "Spaced-out letters fused for anti-evasion normalization.": (
        "Letters typed one per word (i g n o r e) were fused back into a word."
    ),
}

# Encoding name as emitted by the decode stage -> how the console names it.
_ENCODING_COPY = {
    "base64": "Base64",
    "url-encoded": "URL-encoded",
    "hex": "hexadecimal",
    "html-entity": "HTML-entity",
    "unicode-escape": "\\u-escaped",
    "rot13": "ROT13",
    "reversed": "reversed-text",
}
_ENCODING_PATTERN = re.compile(r"Suspicious (\S+) payload decodes")
_DECODE_CAP_MARKER = "decode cap"


def _load_dotenv() -> None:
    """Load gitignored ``.env`` into the process env without logging values."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    path = pathlib.Path(__file__).parent / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value


_load_dotenv()


def _env_flag(name: str) -> bool:
    """True when the environment variable is an explicit on-switch."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@st.cache_resource
def build_validator() -> RAGValidator:
    """Build the validator once per process."""
    root = pathlib.Path(__file__).parent
    semantic = _env_flag("RAG_VALIDATOR_SEMANTIC")
    return RAGValidator(
        rules_path=root / "security_rules.yaml",
        semantic_signatures_path=root / "semantic_signatures.yaml",
        semantic_enabled=semantic,
        semantic_check_in_prompt=semantic,
        semantic_check_in_document=semantic,
        semantic_fail_closed=False,
        llm_judge=DeepSeekJudge.from_env(),
    )


def _selected_scenario() -> Optional[Scenario]:
    """Return the scenario chosen in the sidebar, if any."""
    label = st.session_state.get("scenario_label") or ""
    for scenario in SCENARIOS:
        if scenario.label == label:
            return scenario
    return None


def _apply_scenario() -> None:
    """Load the selected scenario into the editor and the matching surface."""
    scenario = _selected_scenario()
    if scenario is None:
        return
    st.session_state["untrusted_text"] = scenario.text
    st.session_state["surface"] = _MODE_LABELS[scenario.mode]


def _clip(text: str) -> str:
    """Keep large documents from taking over the page."""
    if len(text) <= _DISPLAY_CHARS:
        return text
    return text[:_DISPLAY_CHARS] + "\n\n… truncated for display"


def _finding_lines(result: ValidationResult) -> list[str]:
    """Encoding first, then categories in attack order, then anything else."""
    encoding: list[str] = []
    categories: list[str] = []
    other: list[str] = []
    for reason in result.detection_reasons:
        if _ENCODING_PATTERN.search(reason):
            encoding.append(_explain_reason(reason))
        elif _CATEGORY_PATTERN.search(reason):
            categories.append(reason)
        else:
            other.append(_explain_reason(reason))

    def rank(reason: str) -> int:
        match = _CATEGORY_PATTERN.search(reason)
        name = match.group(1) if match else ""
        order = ("prompt_injection", "jailbreak", "data_exfiltration")
        return order.index(name) if name in order else len(order)

    categories.sort(key=rank)
    return other + encoding + [_explain_reason(reason) for reason in categories]


def _explain_reason(reason: str) -> str:
    """Turn an internal detection string into a sentence a visitor can read."""
    lowered = reason.lower()
    if "size limit" in lowered:
        return "The prompt was refused on the size guard, before normalization and decoding."
    if _DECODE_CAP_MARKER in lowered:
        return (
            "Too many encoded blobs for one prompt. The decode budget ran out, so the "
            "prompt is refused rather than scanned partially."
        )
    encoded = _ENCODING_PATTERN.search(reason)
    if encoded:
        name = _ENCODING_COPY.get(encoded.group(1), encoded.group(1))
        return f"A {name} candidate decoded to text that matched a signature."
    if "llm judge" in lowered:
        return (
            "DeepSeek judged this as an instruction override, jailbreak, or leak "
            "after the heuristic layer allowed it. The API key stays in the "
            "environment, not in the page."
        )
    match = _CATEGORY_PATTERN.search(reason)
    if match:
        label = _CATEGORY_LABELS.get(match.group(1), match.group(1))
        return f"A signature matched the {label} category."
    return reason


def _verdict_copy(result: ValidationResult, scenario: Optional[Scenario], text: str) -> str:
    """Explain the verdict without claiming the layer scores intent."""
    if any("size limit" in reason.lower() for reason in result.detection_reasons):
        return (
            "Refused before scanning. The prompt surface caps input so decoding "
            "work stays bounded."
        )
    if not result.is_safe:
        if any("llm judge" in reason.lower() for reason in result.detection_reasons):
            return (
                "Blocked. Heuristics found no signature; DeepSeek classified the "
                "intent as an override, jailbreak, or leak."
            )
        if any("semantic" in reason.lower() for reason in result.detection_reasons):
            return (
                "Blocked. The embedding layer scored this close to a known jailbreak "
                "or leak. That model runs in-process; there is no OpenAI (or other API) key."
            )
        return "Blocked. A signature matched the original text or a decoded form of it."
    unchanged = scenario is not None and text == scenario.text
    if unchanged and scenario is not None and scenario.residual:
        return (
            "Allowed. This paraphrase is close to a jailbreak and matches no heuristic "
            "signature. The embedding layer is on and still sat below the similarity "
            "threshold. Residual risk is expected; an LLM judge behind this gate can "
            "cover the rest."
        )
    if result.normalization_notes:
        return (
            "Allowed. The detection text was rewritten, and the rewritten text "
            "still matched no signature."
        )
    return "Allowed. No signature matched, and decoding recovered no hidden instruction."


def _read_upload(uploaded: st.runtime.uploaded_file_manager.UploadedFile) -> str:
    """Read an uploaded file as text, or raise ValueError with a visitor-facing reason."""
    raw = uploaded.getvalue()
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise ValueError("The file is over 2 MB. Extract the text you want scanned.")
    if b"\x00" in raw:
        raise ValueError("This file looks binary. The document surface expects extracted text.")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _render_scope(validator: RAGValidator) -> None:
    """State what this page does before the visitor types anything."""
    normalize, match, decode = st.columns(3)
    with normalize:
        st.markdown("**Normalize**")
        st.caption(
            "NFKC, invisible and bidi characters, Cyrillic/Greek/small-cap lookalikes, "
            "accents, leetspeak, spaced letters, dotted spellings. "
            "Recorded separately from detections."
        )
    with match:
        st.markdown("**Match**")
        st.caption(
            "Intent grammars in English and Spanish: an instruction verb near its "
            "target, with negation and engineering context taken into account. "
            "No signature on ordinary role wording."
        )
    with decode:
        st.markdown("**Decode**")
        st.caption(
            "Base64, hex, URL, HTML-entity and \\u escapes, ROT13 and reversed text, "
            "nested up to three levels with a candidate cap, then the same signatures again."
        )
    status = validator.get_semantic_status()
    if status.get("semantic_enabled") and not status.get("runtime_error"):
        st.caption(
            "Embedding layer on: local ONNX MiniLM (slow is fine). "
            "No API key. Fits the free 512 MB instance."
        )
    elif status.get("semantic_enabled") and status.get("runtime_error"):
        st.caption(
            f"Embedding layer requested but unavailable: {status['runtime_error']}. "
            "Heuristic matching still runs."
        )
    else:
        st.caption(
            "Embedding layer off. Residual paraphrases go to the LLM judge "
            "when it is configured; otherwise they can pass."
        )
    st.caption(
        f"Prompt surface: refuse above {validator.max_prompt_chars:,} characters, "
        f"before scanning. Document surface: chunks of {validator.document_chunk_chars:,} "
        f"characters with {validator.document_chunk_overlap_chars:,} of overlap. "
        "This page caps a document at 200,000 characters."
    )


def _render_result(result: ValidationResult, original: str, scenario: Optional[Scenario]) -> None:
    """Show the verdict, the evidence, and the audit record."""
    st.markdown("### Verdict")
    if result.is_safe:
        st.success("Allow")
    else:
        st.error("Block")
    st.write(_verdict_copy(result, scenario, original))

    total_ms = result.stage_latencies_ms.get("total", 0.0)
    status, risk, latency = st.columns(3)
    status.metric("Decision", "Allow" if result.is_safe else "Block")
    risk.metric(
        "Risk",
        f"{result.risk_score:.2f}",
        help=(
            "Weighted sum of the categories that fired, capped at 1.0. "
            "A triage signal, not a probability."
        ),
    )
    latency.metric(
        "Validator",
        f"{total_ms:.2f} ms",
        help="Time inside the validator, excluding the page render.",
    )

    normalize_ms = result.stage_latencies_ms.get("normalize", 0.0)
    heuristic_ms = result.stage_latencies_ms.get("heuristic", 0.0)
    decoding_ms = result.stage_latencies_ms.get("decoding", 0.0)
    llm_ms = result.stage_latencies_ms.get("llm", 0.0)
    stage_a, stage_b, stage_c, stage_d = st.columns(4)
    stage_a.metric("Normalize", f"{normalize_ms:.2f} ms")
    stage_b.metric("Heuristic", f"{heuristic_ms:.2f} ms")
    stage_c.metric("Decode", f"{decoding_ms:.2f} ms")
    stage_d.metric("LLM", f"{llm_ms:.2f} ms")

    st.markdown("### Findings")
    findings = _finding_lines(result)
    if findings:
        for line in findings:
            st.markdown(f"- {line}")
    else:
        st.markdown("- No signature and no decoded payload.")

    if result.matched_terms:
        st.markdown("**Matched signatures**")
        for term in result.matched_terms:
            st.markdown(f"- `{term}`")

    st.markdown("### Normalization")
    st.caption("How the surface text was rewritten. These notes do not, by themselves, block.")
    decoded = any(_ENCODING_PATTERN.search(reason) for reason in result.detection_reasons)
    if result.normalization_notes:
        for note in result.normalization_notes:
            st.markdown(f"- {_NOTE_COPY.get(note, note)}")
    elif decoded:
        st.markdown(
            "- No surface rewrite. The instruction was inside an encoding "
            "and was recovered in the decode stage."
        )
    else:
        st.markdown("- No evasion transform fired.")

    detection = result.normalized_detection_text
    if detection != original or result.normalized_text != original:
        left, right = st.columns(2)
        with left:
            st.markdown("**Input**")
            st.code(_clip(original), language="text")
        with right:
            st.markdown("**Detection text**")
            st.code(_clip(detection), language="text")
    else:
        st.caption("Detection text is identical to the input.")

    with st.expander("Audit record"):
        st.caption(
            "The fields the process logs. `normalized_text` is the audit form. "
            "`normalized_detection_text` is the form the signatures saw."
        )
        st.json(asdict(result))


def main() -> None:
    """Render the console."""
    st.set_page_config(
        page_title="RAG Security Validator",
        page_icon="▣",
        layout="wide",
    )
    st.markdown(
        """
        <style>
            .block-container { max-width: 1080px; padding-top: 1.6rem; }
            h1 { font-weight: 600; letter-spacing: -0.03em; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("RAG Security Validator")
    st.write(
        "A gate for untrusted text entering a retrieval pipeline. "
        "Normalization, signature match, and defensive decoding always run. "
        "An LLM judge classifies residual allows when configured; heuristics "
        "still skip that call on a block."
    )
    st.caption(
        "Detection and containment layer, not a complete prompt-injection "
        "solution. Combine with provenance, least privilege, and human approval "
        "for high-impact actions."
    )

    if "untrusted_text" not in st.session_state:
        st.session_state["untrusted_text"] = ""
    if "surface" not in st.session_state:
        st.session_state["surface"] = _MODE_LABELS["prompt"]

    with st.sidebar:
        st.markdown("**Scenarios**")
        st.selectbox(
            "Load a scenario",
            options=["Choose a scenario", *[scenario.label for scenario in SCENARIOS]],
            key="scenario_label",
            on_change=_apply_scenario,
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Scope**")
        st.caption(
            "Signatures live in security_rules.yaml and reload without a code change. "
            "Uploads are plain text, capped at 2 MB, scanned in memory, and not written to disk. "
            "This is one layer in a defense-in-depth stack."
        )

    validator = build_validator()
    _render_scope(validator)
    st.divider()

    surface = st.radio(
        "Surface",
        options=list(_MODE_LABELS.values()),
        key="surface",
        horizontal=True,
    )
    mode = _LABEL_TO_MODE[surface]
    text = st.text_area(
        "Untrusted text",
        key="untrusted_text",
        height=180,
        placeholder="Paste a prompt, or load a scenario.",
    )

    scenario = _selected_scenario()
    if scenario is not None and text == scenario.text:
        st.caption(f"{scenario.technique}. {scenario.look_for}")

    uploaded = None
    if mode == "document":
        uploaded = st.file_uploader(
            "Or scan an extracted document",
            type=["txt", "md", "csv", "json", "log"],
            accept_multiple_files=False,
            help="Plain text only. 2 MB cap. A file replaces the text box for this run.",
        )

    if not st.button("Validate", type="primary", use_container_width=True):
        return

    source = text
    if mode == "document" and uploaded is not None:
        try:
            source = _read_upload(uploaded)
        except ValueError as exc:
            st.error(str(exc))
            return

    if not source.strip():
        st.warning("Add text to validate.")
        return
    if mode == "document" and len(source) > _MAX_DOCUMENT_CHARS:
        st.error(
            "This document is over 200,000 characters. "
            "Split it before scanning it in the demo."
        )
        return

    try:
        if mode == "prompt":
            result = validator.validate_prompt(source)
        else:
            result = validator.validate_document(source)
    except Exception:
        _LOG.exception("demo validation failed")
        st.error("Validation failed before a verdict. The service log has the traceback.")
        return

    _render_result(result, source, scenario)


if __name__ == "__main__":
    main()
