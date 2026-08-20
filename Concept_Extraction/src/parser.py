"""
Parse P#1 and P#3 LLM outputs into structured objects.
Robust to comma/semicolon mixing and minor formatting variations.
"""
from __future__ import annotations
import re
import yaml

from src.models import (
    KUCandidate, KUType, OKU, CKU, PKU, ECKU,
    KUSource, RelationType, DirectionConfidence, EpistemicRelation,
    ClaimType, ConfidenceLevel, ValidationStatus,
)


# ── P#1 parser ────────────────────────────────────────────────────────────────

def _parse_causal_line(line: str) -> tuple[str | None, str | None, str | None]:
    """Extract cause, effect, relation from a P#1b candidate line. Shared by CKU and ECKU."""
    cause_m = re.search(r"cause:\s*(.+?)(?:\s*\||\s*$)", line)
    effect_m = re.search(r"effect:\s*(.+?)(?:\s*\||\s*$)", line)
    rel_m = re.search(r"relation:\s*(\w+)", line)
    cause = cause_m.group(1).strip() if cause_m else None
    effect = effect_m.group(1).strip() if effect_m else None
    relation = rel_m.group(1).strip() if rel_m else None
    return cause, effect, relation


def parse_p1(raw: str, paper_filename: str) -> list[KUCandidate]:
    candidates: list[KUCandidate] = []

    all_blocks = r"OKU_CANDIDATES:|CKU_CANDIDATES:|PKU_CANDIDATES:|ECKU_CANDIDATES:"
    oku_block  = re.search(r"OKU_CANDIDATES:(.*?)(?=" + all_blocks + r"|$)", raw, re.DOTALL)
    cku_block  = re.search(r"CKU_CANDIDATES:(.*?)(?=" + all_blocks + r"|$)", raw, re.DOTALL)
    ecku_block = re.search(r"ECKU_CANDIDATES:(.*?)(?=" + all_blocks + r"|$)", raw, re.DOTALL)
    pku_block  = re.search(r"PKU_CANDIDATES:(.*?)(?=" + all_blocks + r"|$)", raw, re.DOTALL)

    if oku_block:
        for line in oku_block.group(1).strip().splitlines():
            label = line.strip().lstrip("-").strip().strip("`").strip()
            # Drop junk lines (e.g. stray markdown ``` fences) with no
            # alphanumeric content — they pollute the KB and waste P#2/P#3.
            if label and re.search(r"[A-Za-z0-9]", label):
                candidates.append(KUCandidate(ku_type=KUType.OKU, label=label))

    if cku_block:
        for line in cku_block.group(1).strip().splitlines():
            line = line.strip().lstrip("-").strip()
            if not line:
                continue
            cause, effect, relation = _parse_causal_line(line)
            if cause and effect:
                candidates.append(KUCandidate(
                    ku_type=KUType.CKU,
                    label=f"{cause} → {effect}",
                    cause_hint=cause,
                    effect_hint=effect,
                    relation_hint=relation,
                ))

    if ecku_block:
        for line in ecku_block.group(1).strip().splitlines():
            line = line.strip().lstrip("-").strip()
            if not line:
                continue
            cause, effect, relation = _parse_causal_line(line)
            epistemic_m = re.search(r"epistemic:\s*(\w+)", line)
            epistemic = epistemic_m.group(1).strip() if epistemic_m else None
            if cause and effect:
                candidates.append(KUCandidate(
                    ku_type=KUType.ECKU,
                    label=f"{cause} → {effect}",
                    cause_hint=cause,
                    effect_hint=effect,
                    relation_hint=relation,
                    epistemic_hint=epistemic,
                ))

    # Legacy PKU block — kept for backward compat with old P1b_cku_pku.md output
    if pku_block:
        for line in pku_block.group(1).strip().splitlines():
            label = line.strip().lstrip("-").strip()
            if label:
                candidates.append(KUCandidate(ku_type=KUType.PKU, label=label))

    return candidates


# ── P#3 parser ────────────────────────────────────────────────────────────────

def _safe_yaml(raw: str) -> dict:
    # Extract yaml block if wrapped in ```yaml ... ```
    match = re.search(r"```yaml\s*(.*?)```", raw, re.DOTALL)
    if match:
        raw = match.group(1)
    # Quote unquoted `paper:` values that contain colons (paper titles break YAML)
    raw = re.sub(
        r'^(\s*paper:\s*)(["\']?.+?["\']?\s*)$',
        lambda m: m.group(1) + '"' + m.group(2).strip().strip('"\'') + '"',
        raw,
        flags=re.MULTILINE,
    )
    try:
        return yaml.safe_load(raw) or {}
    except yaml.YAMLError:
        return {}


def _split_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if v]
    # Handle semicolon or comma-separated strings
    text = str(value)
    parts = re.split(r"[;,]", text)
    return [p.strip() for p in parts if p.strip()]


def _source(data: dict, paper_filename: str) -> KUSource:
    src = data.get("source", {})
    if isinstance(src, dict):
        return KUSource(
            paper=paper_filename or src.get("paper", ""),
            sections=_split_list(src.get("sections", [])),
        )
    return KUSource(paper=paper_filename, sections=[])


def parse_p3_oku(raw: str, paper_filename: str) -> OKU | None:
    data = _safe_yaml(raw)
    if not data or not data.get("label") or not data.get("definition"):
        return None

    flags = []
    if not data.get("definition"):
        flags.append("missing_definition")

    return OKU(
        label=str(data["label"]),
        definition=str(data["definition"]),
        source=_source(data, paper_filename),
        parent_concept=data.get("parent_concept") if data.get("parent_concept") not in (None, "NULL") else None,
        child_concepts=_split_list(data.get("child_concepts")),
        parts=_split_list(data.get("parts")),
        properties={k: str(v) for k, v in (data.get("properties") or {}).items()},
        aliases=_split_list(data.get("aliases")),
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


def parse_p3_cku(raw: str, paper_filename: str) -> CKU | None:
    data = _safe_yaml(raw)
    if not data or not data.get("cause") or not data.get("effect"):
        return None

    flags = []
    cause = str(data.get("cause", ""))
    effect = str(data.get("effect", ""))

    # Enforce noun phrase: flag if cause or effect look like full sentences
    if len(cause.split()) > 8 or cause.endswith("."):
        flags.append("cause_too_long")
    if len(effect.split()) > 8 or effect.endswith("."):
        flags.append("effect_too_long")

    rel_raw = str(data.get("relation_type", "")).lower()
    try:
        relation_type = RelationType(rel_raw)
    except ValueError:
        flags.append(f"invalid_relation_type:{rel_raw}")
        relation_type = RelationType.CAUSES

    conf_raw = str(data.get("direction_confidence", "")).lower()
    try:
        direction_confidence = DirectionConfidence(conf_raw)
    except ValueError:
        flags.append(f"invalid_direction_confidence:{conf_raw}")
        direction_confidence = DirectionConfidence.PROPOSED

    return CKU(
        cause=cause,
        relation_type=relation_type,
        effect=effect,
        direction_confidence=direction_confidence,
        source=_source(data, paper_filename),
        conditions=data.get("conditions") if data.get("conditions") not in (None, "NULL") else None,
        mechanism=data.get("mechanism") if data.get("mechanism") not in (None, "NULL") else None,
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


def parse_p3_ecku(raw: str, paper_filename: str) -> ECKU | None:
    data = _safe_yaml(raw)
    if not data or not data.get("cause") or not data.get("effect"):
        return None

    flags = []
    cause = str(data.get("cause", ""))
    effect = str(data.get("effect", ""))

    if len(cause.split()) > 8 or cause.endswith("."):
        flags.append("cause_too_long")
    if len(effect.split()) > 8 or effect.endswith("."):
        flags.append("effect_too_long")

    rel_raw = str(data.get("relation_type", "")).lower()
    try:
        relation_type = RelationType(rel_raw)
    except ValueError:
        flags.append(f"invalid_relation_type:{rel_raw}")
        relation_type = RelationType.CAUSES

    ep_raw = str(data.get("epistemic_relation", "")).lower()
    try:
        epistemic_relation = EpistemicRelation(ep_raw)
    except ValueError:
        flags.append(f"invalid_epistemic_relation:{ep_raw}")
        epistemic_relation = EpistemicRelation.SUGGESTS

    mechanism = data.get("mechanism")
    if mechanism in (None, "NULL", "null", ""):
        mechanism = None
    if mechanism is None and epistemic_relation in (EpistemicRelation.ESTABLISHES, EpistemicRelation.SUPPORTS):
        flags.append("missing_mechanism")

    return ECKU(
        cause=cause,
        relation_type=relation_type,
        effect=effect,
        epistemic_relation=epistemic_relation,
        source=_source(data, paper_filename),
        conditions=data.get("conditions") if data.get("conditions") not in (None, "NULL") else None,
        mechanism=mechanism,
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


def parse_p3_pku(raw: str, paper_filename: str) -> PKU | None:
    data = _safe_yaml(raw)
    if not data or not data.get("claim") or not data.get("confidence_basis"):
        return None

    flags = []

    claim_type_raw = str(data.get("claim_type", "")).lower()
    try:
        claim_type = ClaimType(claim_type_raw)
    except ValueError:
        flags.append(f"invalid_claim_type:{claim_type_raw}")
        claim_type = ClaimType.EXISTENCE

    conf_raw = str(data.get("confidence_level", "")).lower()
    try:
        confidence_level = ConfidenceLevel(conf_raw)
    except ValueError:
        flags.append(f"invalid_confidence_level:{conf_raw}")
        confidence_level = ConfidenceLevel.MODERATE

    return PKU(
        claim=str(data["claim"]),
        subject=str(data.get("subject", "")),
        claim_type=claim_type,
        confidence_level=confidence_level,
        confidence_basis=str(data.get("confidence_basis", "")),
        source=_source(data, paper_filename),
        magnitude_or_comparison=data.get("magnitude_or_comparison") if data.get("magnitude_or_comparison") not in (None, "NULL") else None,
        conditions=_split_list(data.get("conditions")),
        validation_status=ValidationStatus.FLAGGED if flags else ValidationStatus.ACCEPTED,
        validation_flags=flags,
    )


def parse_p3(raw: str, ku_type: KUType, paper_filename: str) -> OKU | CKU | ECKU | PKU | None:
    if ku_type == KUType.OKU:
        return parse_p3_oku(raw, paper_filename)
    elif ku_type == KUType.CKU:
        return parse_p3_cku(raw, paper_filename)
    elif ku_type == KUType.ECKU:
        return parse_p3_ecku(raw, paper_filename)
    elif ku_type == KUType.PKU:
        return parse_p3_pku(raw, paper_filename)
    return None


# ── P#3-Enrich parser ─────────────────────────────────────────────────────────

def parse_p3_enrich(raw: str, paper_filename: str) -> dict | None:
    """
    Parse the output of P3_enrich_oku.md into a version delta dict.
    Returns None if the output is unparseable or the delta is entirely empty.
    """
    data = _safe_yaml(raw)
    if not data:
        return None

    updated_def = data.get("updated_definition")
    if updated_def in (None, "NULL", "null", ""):
        updated_def = None

    added_child   = _split_list(data.get("added_child_concepts"))
    added_parts   = _split_list(data.get("added_parts"))
    added_props   = {k: str(v) for k, v in (data.get("added_properties") or {}).items()}
    added_aliases = _split_list(data.get("added_aliases"))

    src = data.get("source", {})
    sections = _split_list(src.get("sections", [])) if isinstance(src, dict) else []

    flags = _split_list(data.get("validation_flags"))

    # A delta with nothing added is valid (the paper confirms the concept, adds nothing new)
    return {
        "updated_definition": updated_def,
        "added_child_concepts": added_child,
        "added_parts": added_parts,
        "added_properties": added_props,
        "added_aliases": added_aliases,
        "source": {"paper": paper_filename, "sections": sections},
        "validation_status": data.get("validation_status", "ACCEPTED"),
        "validation_flags": flags,
    }
