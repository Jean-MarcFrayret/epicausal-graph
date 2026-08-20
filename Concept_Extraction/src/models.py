from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class KUType(str, Enum):
    OKU = "OKU"
    CKU = "CKU"
    PKU = "PKU"   # deprecated — superseded by ECKU
    ECKU = "ECKU"


class RelationType(str, Enum):
    CAUSES = "causes"
    ENABLES = "enables"
    PREVENTS = "prevents"
    DEGRADES = "degrades"
    REQUIRES = "requires"
    AMPLIFIES = "amplifies"


class DirectionConfidence(str, Enum):
    ESTABLISHED = "established"
    PROPOSED = "proposed"
    SPECULATIVE = "speculative"


class EpistemicRelation(str, Enum):
    ESTABLISHES = "establishes"
    SUPPORTS = "supports"
    SUGGESTS = "suggests"
    SPECULATES = "speculates"
    CONTESTS = "contests"
    REFUTES = "refutes"


class ClaimType(str, Enum):
    QUANTITATIVE = "quantitative"
    COMPARATIVE = "comparative"
    EXISTENCE = "existence"
    CONTRADICTION = "contradiction"
    CORRELATION = "correlation"


class ConfidenceLevel(str, Enum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"


class ValidationStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    FLAGGED = "FLAGGED"


class ConfidenceFlag(str, Enum):
    VALIDATED = "validated"
    TENTATIVE = "tentative"
    SUSPICIOUS = "suspicious"
    FIELD_CONFLICT = "field_conflict"


@dataclass
class KUSource:
    paper: str
    sections: list[str] = field(default_factory=list)
    page_start: Optional[int] = None   # PDF page range of the source section
    page_end: Optional[int] = None


@dataclass
class OKU:
    label: str
    definition: str
    source: KUSource
    parent_concept: Optional[str] = None
    child_concepts: list[str] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    properties: dict[str, str] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)
    validation_status: ValidationStatus = ValidationStatus.ACCEPTED
    validation_flags: list[str] = field(default_factory=list)
    confidence_flag: ConfidenceFlag = ConfidenceFlag.TENTATIVE
    ku_id: Optional[str] = None

    @property
    def ku_type(self) -> KUType:
        return KUType.OKU


@dataclass
class CKU:
    cause: str
    relation_type: RelationType
    effect: str
    direction_confidence: DirectionConfidence
    source: KUSource
    conditions: Optional[str] = None
    mechanism: Optional[str] = None
    validation_status: ValidationStatus = ValidationStatus.ACCEPTED
    validation_flags: list[str] = field(default_factory=list)
    confidence_flag: ConfidenceFlag = ConfidenceFlag.TENTATIVE
    ku_id: Optional[str] = None

    @property
    def ku_type(self) -> KUType:
        return KUType.CKU


@dataclass
class ECKU:
    cause: str
    relation_type: RelationType
    effect: str
    epistemic_relation: EpistemicRelation
    source: KUSource
    conditions: Optional[str] = None
    mechanism: Optional[str] = None
    cause_oku_id: Optional[str] = None   # populated during anchor pass
    effect_oku_id: Optional[str] = None  # populated during anchor pass
    validation_status: ValidationStatus = ValidationStatus.ACCEPTED
    validation_flags: list[str] = field(default_factory=list)
    confidence_flag: ConfidenceFlag = ConfidenceFlag.TENTATIVE
    ku_id: Optional[str] = None

    @property
    def ku_type(self) -> KUType:
        return KUType.ECKU


@dataclass
class PKU:
    claim: str
    subject: str
    claim_type: ClaimType
    confidence_level: ConfidenceLevel
    confidence_basis: str
    source: KUSource
    magnitude_or_comparison: Optional[str] = None
    conditions: list[str] = field(default_factory=list)
    linked_claim_id: Optional[str] = None
    validation_status: ValidationStatus = ValidationStatus.ACCEPTED
    validation_flags: list[str] = field(default_factory=list)
    confidence_flag: ConfidenceFlag = ConfidenceFlag.TENTATIVE
    ku_id: Optional[str] = None

    @property
    def ku_type(self) -> KUType:
        return KUType.PKU


@dataclass
class EvidencePassage:
    location: str
    text: str


@dataclass
class KUCandidate:
    """Raw output from P#1 — label only, no definition yet."""
    ku_type: KUType
    label: str
    # For CKU and ECKU candidates
    cause_hint: Optional[str] = None
    effect_hint: Optional[str] = None
    relation_hint: Optional[str] = None
    epistemic_hint: Optional[str] = None  # ECKU only — epistemic_relation from P#1b
    # Authoritative source page range, injected by P#1 from the Section being
    # processed (not from the LLM echo) so provenance is reliable.
    section_page_start: Optional[int] = None
    section_page_end: Optional[int] = None
