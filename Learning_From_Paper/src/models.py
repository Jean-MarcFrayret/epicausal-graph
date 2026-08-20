"""
Data models for the three Knowledge Unit types and Anchor Nodes.
Each model serializes to/from a plain dict for YAML storage.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ── Controlled vocabularies ────────────────────────────────────────────────

class RelationType(str, Enum):
    CAUSES    = "causes"
    ENABLES   = "enables"
    PREVENTS  = "prevents"
    DEGRADES  = "degrades"
    REQUIRES  = "requires"
    AMPLIFIES = "amplifies"

class DirectionConfidence(str, Enum):
    ESTABLISHED = "established"
    PROPOSED    = "proposed"
    SPECULATIVE = "speculative"

class ClaimType(str, Enum):
    QUANTITATIVE  = "quantitative"
    COMPARATIVE   = "comparative"
    EXISTENCE     = "existence"
    CONTRADICTION = "contradiction"
    CORRELATION   = "correlation"

class ConfidenceLevel(str, Enum):
    STRONG   = "strong"
    MODERATE = "moderate"
    WEAK     = "weak"

class ValidationStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    FLAGGED  = "FLAGGED"

class AnchorRole(str, Enum):
    CONCEPT = "CONCEPT"   # from OKU
    CAUSE   = "CAUSE"     # from CKU cause field
    EFFECT  = "EFFECT"    # from CKU effect field
    SUBJECT = "SUBJECT"   # from PKU subject field

RELATION_TYPES     = {e.value for e in RelationType}
CONFIDENCE_LEVELS  = {e.value for e in DirectionConfidence}
CLAIM_TYPES        = {e.value for e in ClaimType}
CONF_LEVELS        = {e.value for e in ConfidenceLevel}


# ── Ontology Knowledge Unit ────────────────────────────────────────────────

@dataclass
class OKU:
    id: str
    label: str
    definition: str
    source: str
    aliases: list                    = field(default_factory=list)
    parent_concept: Optional[str]    = None
    child_concepts: list             = field(default_factory=list)
    parts: list                      = field(default_factory=list)
    properties: dict                 = field(default_factory=dict)
    anchor_id: Optional[str]         = None
    # Resolved OKU ID links (populated by the linking pass, Stage 5)
    parent_oku_id: Optional[str]     = None
    child_oku_ids: list              = field(default_factory=list)
    part_oku_ids: list               = field(default_factory=list)
    validation_status: str           = ValidationStatus.ACCEPTED.value
    validation_flags: list           = field(default_factory=list)
    # Alternate definitions absorbed from duplicate losers during reconciliation.
    # Each entry: {source_oku_id, label, definition, source}
    # At retrieval time all definitions + sources are injected into the context window.
    alt_definitions: list            = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "aliases": self.aliases,
            "definition": self.definition,
            "alt_definitions": self.alt_definitions,
            "parent_concept": self.parent_concept,
            "child_concepts": self.child_concepts,
            "parts": self.parts,
            "properties": self.properties,
            "source": self.source,
            "anchor_id": self.anchor_id,
            "parent_oku_id": self.parent_oku_id,
            "child_oku_ids": self.child_oku_ids,
            "part_oku_ids": self.part_oku_ids,
            "validation_status": str(self.validation_status),
            "validation_flags": self.validation_flags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OKU":
        return cls(
            id=d["id"],
            label=d["label"],
            definition=d["definition"],
            source=d["source"],
            aliases=d.get("aliases", []),
            parent_concept=d.get("parent_concept"),
            child_concepts=d.get("child_concepts", []),
            parts=d.get("parts", []),
            properties=d.get("properties", {}),
            anchor_id=d.get("anchor_id"),
            parent_oku_id=d.get("parent_oku_id"),
            child_oku_ids=d.get("child_oku_ids", []),
            part_oku_ids=d.get("part_oku_ids", []),
            validation_status=d.get("validation_status", ValidationStatus.ACCEPTED.value),
            validation_flags=d.get("validation_flags", []),
            alt_definitions=d.get("alt_definitions", []),
        )


# ── Causal Knowledge Unit ──────────────────────────────────────────────────

@dataclass
class CKU:
    id: str
    cause: str
    relation_type: str
    effect: str
    direction_confidence: str
    sources: list
    conditions: Optional[str]        = None
    mechanism: Optional[str]         = None
    cause_oku_id: Optional[str]      = None
    effect_oku_id: Optional[str]     = None
    cause_anchor_id: Optional[str]   = None
    effect_anchor_id: Optional[str]  = None
    validation_status: str           = ValidationStatus.ACCEPTED.value
    validation_flags: list           = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "cause": self.cause,
            "relation_type": self.relation_type,
            "effect": self.effect,
            "conditions": self.conditions,
            "direction_confidence": self.direction_confidence,
            "mechanism": self.mechanism,
            "sources": self.sources,
            "cause_oku_id": self.cause_oku_id,
            "effect_oku_id": self.effect_oku_id,
            "cause_anchor_id": self.cause_anchor_id,
            "effect_anchor_id": self.effect_anchor_id,
            "validation_status": str(self.validation_status),
            "validation_flags": self.validation_flags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CKU":
        return cls(
            id=d["id"],
            cause=d["cause"],
            relation_type=d["relation_type"],
            effect=d["effect"],
            direction_confidence=d["direction_confidence"],
            sources=d.get("sources", []),
            conditions=d.get("conditions"),
            mechanism=d.get("mechanism"),
            cause_oku_id=d.get("cause_oku_id"),
            effect_oku_id=d.get("effect_oku_id"),
            cause_anchor_id=d.get("cause_anchor_id"),
            effect_anchor_id=d.get("effect_anchor_id"),
            validation_status=d.get("validation_status", ValidationStatus.ACCEPTED.value),
            validation_flags=d.get("validation_flags", []),
        )


# ── Proposition Knowledge Unit ─────────────────────────────────────────────

@dataclass
class PKU:
    id: str
    claim: str
    subject: str
    claim_type: str
    confidence_level: str
    confidence_basis: str
    sources: list
    magnitude_or_comparison: Optional[str] = None
    conditions: list                        = field(default_factory=list)
    linked_claim_id: Optional[str]          = None
    linked_claim_note: Optional[str]        = None
    subject_oku_id: Optional[str]           = None
    anchor_id: Optional[str]                = None
    validation_status: str                  = ValidationStatus.ACCEPTED.value
    validation_flags: list                  = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "claim": self.claim,
            "subject": self.subject,
            "claim_type": self.claim_type,
            "magnitude_or_comparison": self.magnitude_or_comparison,
            "conditions": self.conditions,
            "confidence_level": self.confidence_level,
            "confidence_basis": self.confidence_basis,
            "linked_claim_id": self.linked_claim_id,
            "linked_claim_note": self.linked_claim_note,
            "sources": self.sources,
            "subject_oku_id": self.subject_oku_id,
            "anchor_id": self.anchor_id,
            "validation_status": str(self.validation_status),
            "validation_flags": self.validation_flags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PKU":
        return cls(
            id=d["id"],
            claim=d["claim"],
            subject=d["subject"],
            claim_type=d["claim_type"],
            confidence_level=d["confidence_level"],
            confidence_basis=d["confidence_basis"],
            sources=d.get("sources", []),
            magnitude_or_comparison=d.get("magnitude_or_comparison"),
            conditions=d.get("conditions", []),
            linked_claim_id=d.get("linked_claim_id"),
            linked_claim_note=d.get("linked_claim_note"),
            subject_oku_id=d.get("subject_oku_id"),
            anchor_id=d.get("anchor_id"),
            validation_status=d.get("validation_status", ValidationStatus.ACCEPTED.value),
            validation_flags=d.get("validation_flags", []),
        )


# ── Anchor Node ────────────────────────────────────────────────────────────

@dataclass
class CausalPointer:
    cku_id: str
    role: str   # AnchorRole: CAUSE or EFFECT

    def to_dict(self) -> dict:
        return {"cku_id": self.cku_id, "role": self.role}

    @classmethod
    def from_dict(cls, d: dict) -> "CausalPointer":
        return cls(cku_id=d["cku_id"], role=d["role"])


@dataclass
class ANC:
    id: str
    canonical_label: str
    ontology_pointer: Optional[str]      = None
    causal_pointers: list                = field(default_factory=list)   # list of CausalPointer
    proposition_pointers: list           = field(default_factory=list)   # PKU ids

    @property
    def layer_coverage(self) -> dict:
        return {
            "ontology":     self.ontology_pointer is not None,
            "causal":       len(self.causal_pointers) > 0,
            "propositions": len(self.proposition_pointers) > 0,
        }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "canonical_label": self.canonical_label,
            "ontology_pointer": self.ontology_pointer,
            "causal_pointers": [p.to_dict() if isinstance(p, CausalPointer)
                                 else p for p in self.causal_pointers],
            "proposition_pointers": self.proposition_pointers,
            "layer_coverage": self.layer_coverage,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ANC":
        return cls(
            id=d["id"],
            canonical_label=d["canonical_label"],
            ontology_pointer=d.get("ontology_pointer"),
            causal_pointers=[CausalPointer.from_dict(p)
                             for p in d.get("causal_pointers", [])],
            proposition_pointers=d.get("proposition_pointers", []),
        )
