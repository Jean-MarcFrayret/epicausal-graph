"""
Extraction module: three focused LLM passes per chunk.

Each pass sends a structured prompt to qwen3:14b via Ollama and
parses the response into Knowledge Unit instances.

Parsing is strict: if a required field cannot be parsed, the unit
is marked FLAGGED so the validator can route it to human review.
"""

import re
from typing import Optional

import ollama

from .chunker import Chunk
from .models import OKU, CKU, PKU, ValidationStatus
from .storage import next_id

EXTRACTION_MODEL = "qwen3:14b"

# Sentinel returned by the LLM when a chunk yields no units of that type
_NO_UNIT_SENTINELS = {"NO_OKU", "NO_CKU", "NO_PKU"}


# ── Prompt templates ───────────────────────────────────────────────────────

def _oku_prompt(chunk: Chunk) -> str:
    return f"""You are extracting structural knowledge from a scientific paper about AI agents.

Read the following text chunk:
---
{chunk.text}
---
Source: {chunk.source_string}

Your task: identify any CONCEPT that is DEFINED, CLASSIFIED, or DESCRIBED in this chunk.
For each concept found, fill in the fields below.
If a field cannot be filled from this chunk alone, write NULL.
Do not invent or infer beyond what the text states.
Do not add any explanation outside the field blocks.

For each concept, output exactly this format:

LABEL: <canonical name>
ALIASES: <comma-separated other names, or NULL>
DEFINITION: <1-3 plain sentences, or NULL>
PARENT_CONCEPT: <broader category named in this chunk, or NULL>
CHILD_CONCEPTS: <comma-separated narrower sub-types, or NULL>
PARTS: <comma-separated components that make up this concept, or NULL>
PROPERTIES: <semicolon-separated name:value pairs, or NULL>
SOURCE: {chunk.source_string}
---END---

If no concept is defined in this chunk, output only: NO_OKU"""


def _cku_prompt(chunk: Chunk) -> str:
    return f"""You are extracting causal knowledge from a scientific paper about AI agents.

Read the following text chunk:
---
{chunk.text}
---
Source: {chunk.source_string}

Your task: identify any CAUSAL RELATIONSHIP described in this chunk — any place where
one thing causes, enables, prevents, degrades, requires, or amplifies another thing.

For each relationship found, output exactly this format.
If a field cannot be filled, write NULL.
Do not invent or infer beyond what the text states.

CAUSE: <SHORT NOUN PHRASE (2-6 words) naming the concept, condition, or event that produces the effect — NOT a full sentence>
RELATION_TYPE: <exactly one of: causes / enables / prevents / degrades / requires / amplifies>
EFFECT: <SHORT NOUN PHRASE (2-6 words) naming the concept, condition, or event that results — NOT a full sentence>
CONDITIONS: <circumstances under which this link holds, or NULL>
DIRECTION_CONFIDENCE: <exactly one of: established / proposed / speculative>
MECHANISM: <how the cause produces the effect, 1-3 sentences, or NULL>
SOURCES: {chunk.source_string}
---END---

If no causal relationship is described in this chunk, output only: NO_CKU"""


def _pku_prompt(chunk: Chunk) -> str:
    return f"""You are extracting empirical claims from a scientific paper about AI agents.

Read the following text chunk:
---
{chunk.text}
---
Source: {chunk.source_string}

Your task: identify any CLAIM the authors make about what is true — especially claims
involving measurements, comparisons, contradictions, correlations, or assertions
about what exists or is possible.

For each claim found, output exactly this format.
If a field cannot be filled, write NULL.
Do not invent or infer beyond what the text states.

CLAIM: <the proposition in one plain sentence, no hedging language>
SUBJECT: <the concept the claim is about>
CLAIM_TYPE: <exactly one of: quantitative / comparative / existence / contradiction / correlation>
MAGNITUDE_OR_COMPARISON: <measured value or compared elements, or NULL>
CONDITIONS: <comma-separated scope or boundary conditions, or NULL>
CONFIDENCE_LEVEL: <exactly one of: strong / moderate / weak>
CONFIDENCE_BASIS: <why you assigned this level, 1-2 sentences>
LINKED_CLAIM: <for contradiction/correlation only: describe the other claim, or NULL>
SOURCES: {chunk.source_string}
---END---

If no empirical claim is made in this chunk, output only: NO_PKU"""


# ── LLM call ──────────────────────────────────────────────────────────────

def _call_llm(prompt: str) -> str:
    response = ollama.chat(
        model=EXTRACTION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    return response["message"]["content"].strip()


# ── Response parsers ───────────────────────────────────────────────────────

def _field(block: str, key: str) -> Optional[str]:
    """Extract a single field value from a response block."""
    pattern = re.compile(rf"^{key}:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
    m = pattern.search(block)
    if not m:
        return None
    val = m.group(1).strip()
    return None if val.upper() == "NULL" else val


def _list_field(block: str, key: str) -> list:
    raw = _field(block, key)
    if not raw:
        return []
    # Accept both comma and semicolon as list separators
    sep = ";" if ";" in raw and "," not in raw else ","
    return [item.strip() for item in raw.split(sep) if item.strip()]


def _pairs_field(block: str, key: str) -> dict:
    raw = _field(block, key)
    if not raw:
        return {}
    result = {}
    for pair in raw.split(";"):
        if ":" in pair:
            k, _, v = pair.partition(":")
            result[k.strip()] = v.strip()
    return result


def _split_blocks(response: str) -> list[str]:
    return [b.strip() for b in response.split("---END---") if b.strip()]


# ── Per-pass parsers ───────────────────────────────────────────────────────

def _parse_oku_block(block: str) -> OKU:
    flags = []
    label      = _field(block, "LABEL")
    definition = _field(block, "DEFINITION")
    source     = _field(block, "SOURCE")

    if not label:
        flags.append("missing required field: LABEL")
    if not definition:
        flags.append("missing required field: DEFINITION")
    if not source:
        flags.append("missing required field: SOURCE")

    return OKU(
        id=next_id("OKU"),
        label=label or "UNKNOWN",
        definition=definition or "NULL",
        source=source or "UNKNOWN",
        aliases=_list_field(block, "ALIASES"),
        parent_concept=_field(block, "PARENT_CONCEPT"),
        child_concepts=_list_field(block, "CHILD_CONCEPTS"),
        parts=_list_field(block, "PARTS"),
        properties=_pairs_field(block, "PROPERTIES"),
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


def _parse_cku_block(block: str) -> CKU:
    from .models import RELATION_TYPES, CONFIDENCE_LEVELS
    flags = []
    cause      = _field(block, "CAUSE")
    rel        = _field(block, "RELATION_TYPE")
    effect     = _field(block, "EFFECT")
    confidence = _field(block, "DIRECTION_CONFIDENCE")
    sources_raw = _field(block, "SOURCES")

    if not cause:
        flags.append("missing required field: CAUSE")
    if not rel:
        flags.append("missing required field: RELATION_TYPE")
    elif rel.lower() not in RELATION_TYPES:
        flags.append(f"invalid RELATION_TYPE: {rel}")
    if not effect:
        flags.append("missing required field: EFFECT")
    if not confidence:
        flags.append("missing required field: DIRECTION_CONFIDENCE")
    elif confidence.lower() not in CONFIDENCE_LEVELS:
        flags.append(f"invalid DIRECTION_CONFIDENCE: {confidence}")

    return CKU(
        id=next_id("CKU"),
        cause=cause or "UNKNOWN",
        relation_type=(rel or "causes").lower(),
        effect=effect or "UNKNOWN",
        direction_confidence=(confidence or "speculative").lower(),
        sources=[sources_raw] if sources_raw else [],
        conditions=_field(block, "CONDITIONS"),
        mechanism=_field(block, "MECHANISM"),
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


def _parse_pku_block(block: str) -> PKU:
    from .models import CLAIM_TYPES, CONF_LEVELS
    flags = []
    claim      = _field(block, "CLAIM")
    subject    = _field(block, "SUBJECT")
    claim_type = _field(block, "CLAIM_TYPE")
    conf       = _field(block, "CONFIDENCE_LEVEL")
    basis      = _field(block, "CONFIDENCE_BASIS")
    sources_raw = _field(block, "SOURCES")

    if not claim:
        flags.append("missing required field: CLAIM")
    if not subject:
        flags.append("missing required field: SUBJECT")
    if not claim_type:
        flags.append("missing required field: CLAIM_TYPE")
    elif claim_type.lower() not in CLAIM_TYPES:
        flags.append(f"invalid CLAIM_TYPE: {claim_type}")
    if not conf:
        flags.append("missing required field: CONFIDENCE_LEVEL")
    elif conf.lower() not in CONF_LEVELS:
        flags.append(f"invalid CONFIDENCE_LEVEL: {conf}")
    if not basis:
        flags.append("missing required field: CONFIDENCE_BASIS")

    return PKU(
        id=next_id("PKU"),
        claim=claim or "UNKNOWN",
        subject=subject or "UNKNOWN",
        claim_type=(claim_type or "existence").lower(),
        confidence_level=(conf or "weak").lower(),
        confidence_basis=basis or "NULL",
        sources=[sources_raw] if sources_raw else [],
        magnitude_or_comparison=_field(block, "MAGNITUDE_OR_COMPARISON"),
        conditions=_list_field(block, "CONDITIONS"),
        linked_claim_note=_field(block, "LINKED_CLAIM"),
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


# ── Public API ─────────────────────────────────────────────────────────────

def extract_okus(chunk: Chunk) -> list[OKU]:
    response = _call_llm(_oku_prompt(chunk))
    if response.strip().upper() in _NO_UNIT_SENTINELS:
        return []
    return [_parse_oku_block(b) for b in _split_blocks(response)]


def extract_ckus(chunk: Chunk) -> list[CKU]:
    response = _call_llm(_cku_prompt(chunk))
    if response.strip().upper() in _NO_UNIT_SENTINELS:
        return []
    return [_parse_cku_block(b) for b in _split_blocks(response)]


def extract_pkus(chunk: Chunk) -> list[PKU]:
    response = _call_llm(_pku_prompt(chunk))
    if response.strip().upper() in _NO_UNIT_SENTINELS:
        return []
    return [_parse_pku_block(b) for b in _split_blocks(response)]
