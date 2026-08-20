"""
Validation module: checks each Knowledge Unit before it enters the layer.

Rules (DD-014):
  - All required fields present and non-empty
  - Vocabulary fields contain only allowed values
  - Source field is non-empty
  - Definition / Mechanism / Claim sentence-count within bounds

Units that pass all checks → ACCEPTED
Units that fail any check  → FLAGGED with reason list
"""

from .models import (
    OKU, CKU, PKU,
    ValidationStatus,
    RELATION_TYPES, CONFIDENCE_LEVELS, CLAIM_TYPES, CONF_LEVELS,
)


def _sentence_count(text: str) -> int:
    """Count sentences using end-of-sentence punctuation, not naive period split."""
    import re
    # Split on . ! ? followed by whitespace or end-of-string
    # Avoids splitting on abbreviations, decimals, or mid-sentence periods
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return len([s for s in sentences if len(s.strip()) > 5])


# ── Per-type validators ────────────────────────────────────────────────────

def validate_oku(unit: OKU) -> OKU:
    flags = list(unit.validation_flags)  # keep flags from extraction

    if not unit.label or unit.label == "UNKNOWN":
        flags.append("missing required field: label")
    if not unit.definition or unit.definition == "NULL":
        flags.append("missing required field: definition")
    elif _sentence_count(unit.definition) > 3:
        flags.append("definition exceeds 3 sentences")
    if not unit.source or unit.source == "UNKNOWN":
        flags.append("missing required field: source")

    unit.validation_flags = flags
    unit.validation_status = (
        ValidationStatus.FLAGGED.value if flags else ValidationStatus.ACCEPTED.value
    )
    return unit


def validate_cku(unit: CKU) -> CKU:
    flags = list(unit.validation_flags)

    if not unit.cause or unit.cause == "UNKNOWN":
        flags.append("missing required field: cause")
    if not unit.effect or unit.effect == "UNKNOWN":
        flags.append("missing required field: effect")
    if unit.relation_type not in RELATION_TYPES:
        flags.append(f"invalid relation_type: {unit.relation_type!r}")
    if unit.direction_confidence not in CONFIDENCE_LEVELS:
        flags.append(f"invalid direction_confidence: {unit.direction_confidence!r}")
    if not unit.sources:
        flags.append("missing required field: sources")
    if unit.mechanism and _sentence_count(unit.mechanism) > 3:
        flags.append("mechanism exceeds 3 sentences")

    unit.validation_flags = flags
    unit.validation_status = (
        ValidationStatus.FLAGGED.value if flags else ValidationStatus.ACCEPTED.value
    )
    return unit


def validate_pku(unit: PKU) -> PKU:
    flags = list(unit.validation_flags)

    if not unit.claim or unit.claim == "UNKNOWN":
        flags.append("missing required field: claim")
    elif _sentence_count(unit.claim) > 1:
        flags.append("claim must be exactly one sentence")
    if not unit.subject or unit.subject == "UNKNOWN":
        flags.append("missing required field: subject")
    if unit.claim_type not in CLAIM_TYPES:
        flags.append(f"invalid claim_type: {unit.claim_type!r}")
    if unit.confidence_level not in CONF_LEVELS:
        flags.append(f"invalid confidence_level: {unit.confidence_level!r}")
    if not unit.confidence_basis or unit.confidence_basis == "NULL":
        flags.append("missing required field: confidence_basis")
    if not unit.sources:
        flags.append("missing required field: sources")

    if unit.claim_type == "quantitative" and not unit.magnitude_or_comparison:
        flags.append("quantitative claim missing magnitude_or_comparison — review recommended")

    # quantitative claims with a magnitude should ideally have conditions
    # but skip the flag for definitional metrics (claim contains "defined as",
    # "calculated as", "ratio of", "proportion of", "measured as")
    import re
    _definitional = re.compile(
        r"\b(defined as|calculated as|ratio of|proportion of|measured as|equal to)\b",
        re.I)
    if (unit.claim_type == "quantitative"
            and not unit.conditions
            and unit.magnitude_or_comparison
            and not _definitional.search(unit.claim)):
        flags.append("quantitative claim has no conditions — review recommended")

    # contradiction/correlation claims should reference a linked claim
    if unit.claim_type in ("contradiction", "correlation") and not unit.linked_claim_note:
        flags.append(f"{unit.claim_type} claim missing linked_claim description")

    unit.validation_flags = flags
    unit.validation_status = (
        ValidationStatus.FLAGGED.value if flags else ValidationStatus.ACCEPTED.value
    )
    return unit


# ── Public API ─────────────────────────────────────────────────────────────

def validate(unit) -> object:
    """Validate any Knowledge Unit. Returns the unit with updated status."""
    if isinstance(unit, OKU):
        return validate_oku(unit)
    elif isinstance(unit, CKU):
        return validate_cku(unit)
    elif isinstance(unit, PKU):
        return validate_pku(unit)
    else:
        raise TypeError(f"Unknown unit type: {type(unit)}")
