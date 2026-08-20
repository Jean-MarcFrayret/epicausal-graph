"""
Recognition pass for incremental KB construction.

When processing paper N>1, we first assess how much of the paper's content
is already covered by the existing KB. Sections with high KB similarity are
"known" — we skip P#1 there. Sections with low similarity are "novel" — we
run the full 2-pass P#1 on those. Sections in between ("mixed") run P#1 with
a suppression list of already-known concept labels.

OKU candidates produced by P#1 are then matched against the existing KB:
- Strong match (>0.82): enrichment candidate → P#3-enrich updates existing OKU
- Uncertain (0.65–0.82): new KU with possible_duplicate_of flag
- No match (<0.65): genuinely new concept → normal P#2 + P#3
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
import yaml

from src.chunker import Paper, Section

EMBED_MODEL = "nomic-embed-text"

# Section classification thresholds
SECTION_NOVEL_THRESHOLD  = 0.45   # below → full P#1, no suppression
SECTION_COVERED_THRESHOLD = 0.75  # above → attribution only, skip P#1
# Between the two → P#1 with suppression list ("mixed" zone)

# OKU candidate matching thresholds
OKU_ENRICH_THRESHOLD = 0.82   # above → enrichment candidate
OKU_SUSPECT_THRESHOLD = 0.65  # above → new KU but flag as possible duplicate


# ── Embedding helpers ─────────────────────────────────────────────────────────

def _embed(text: str) -> list[float]:
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


# ── KB loading ────────────────────────────────────────────────────────────────

@dataclass
class KBEntry:
    ku_id: str
    ku_type: str          # "OKU" | "CKU" | "PKU"
    label: str            # text used for embedding
    embedding: list[float]
    source_file: Path


def _ku_label(d: dict, ku_type: str) -> str:
    """Extract the canonical label text for a given KU type."""
    if ku_type == "OKU":
        return d.get("label", "")
    if ku_type == "CKU":
        cause = d.get("cause", "")
        effect = d.get("effect", "")
        return f"{cause} → {effect}" if cause and effect else d.get("label", "")
    if ku_type == "PKU":
        return d.get("claim", d.get("label", ""))
    return ""


def _read_ku_label(d: dict, ku_type: str) -> str:
    """Handle both flat format (legacy) and versioned format."""
    # Versioned format: label is at top level
    if "versions" in d:
        return d.get("label", "")
    # Flat format (legacy, before migration)
    return _ku_label(d, ku_type)


def load_kb_entries(kb_run_dir: Path) -> list[KBEntry]:
    """
    Load all KU YAML files from one or more KB run directories and embed labels.
    kb_run_dir may be a single path or a list of paths.
    """
    if isinstance(kb_run_dir, (str, Path)):
        dirs = [Path(kb_run_dir)]
    else:
        dirs = [Path(d) for d in kb_run_dir]

    entries: list[KBEntry] = []
    seen_paths: set[str] = set()  # dedup by file path, not by id (ids repeat across dirs)

    for run_dir in dirs:
        for ku_type in ("OKU", "CKU", "PKU"):
            type_dir = run_dir / ku_type
            if not type_dir.exists():
                continue
            for f in sorted(type_dir.glob("*.yaml")):
                file_key = str(f.resolve())
                if file_key in seen_paths:
                    continue
                seen_paths.add(file_key)
                d = yaml.safe_load(f.read_text()) or {}
                label = _read_ku_label(d, ku_type)
                if not label:
                    continue
                # Use dir-qualified id to keep entries unique across dirs
                ku_id = f"{run_dir.name}/{d.get('ku_id') or d.get('id') or f.stem}"
                vec = _embed(label)
                entries.append(KBEntry(ku_id=ku_id, ku_type=ku_type, label=label,
                                       embedding=vec, source_file=f))
    return entries


# ── Section maturity assessment ───────────────────────────────────────────────

@dataclass
class SectionAssessment:
    section_title: str
    best_match_score: float
    best_match_id: str
    zone: str          # "novel" | "mixed" | "covered"
    known_labels: list[str]  # labels of KB entries above SECTION_NOVEL_THRESHOLD


@dataclass
class MaturityReport:
    total_sections: int
    novel_sections: int
    mixed_sections: int
    covered_sections: int
    coverage_ratio: float   # (mixed + covered) / total; >0.7 → mature KB
    section_assessments: list[SectionAssessment]


def assess_kb_maturity(
    paper: Paper,
    kb_entries: list[KBEntry],
    novel_threshold: float = SECTION_NOVEL_THRESHOLD,
    covered_threshold: float = SECTION_COVERED_THRESHOLD,
) -> MaturityReport:
    """
    Classify each section as novel / mixed / covered against the existing KB.

    - novel   (best < novel_threshold):    full 2-pass P#1, no suppression
    - mixed   (novel ≤ best < covered):    P#1 with suppression list of known labels
    - covered (best ≥ covered_threshold):  attribution only, skip P#1
    """
    valid_sections = [s for s in paper.sections if len(s.text.strip()) >= 100]

    if not kb_entries:
        assessments = [
            SectionAssessment(s.title, 0.0, "", "novel", []) for s in valid_sections
        ]
        return MaturityReport(
            total_sections=len(valid_sections),
            novel_sections=len(valid_sections),
            mixed_sections=0, covered_sections=0,
            coverage_ratio=0.0,
            section_assessments=assessments,
        )

    assessments: list[SectionAssessment] = []

    for section in valid_sections:
        snippet = section.text[:512].strip()
        sec_vec = _embed(snippet)

        # Score all KB entries, collect those above novel_threshold
        scored = []
        for entry in kb_entries:
            score = _cosine(sec_vec, entry.embedding)
            scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)

        best_score = scored[0][0] if scored else 0.0
        best_id = scored[0][1].ku_id if scored else ""

        # Labels of entries above novel_threshold (used as suppression list in mixed zone)
        known_labels = [e.label for s, e in scored if s >= novel_threshold]

        if best_score < novel_threshold:
            zone = "novel"
        elif best_score >= covered_threshold:
            zone = "covered"
        else:
            zone = "mixed"

        assessments.append(SectionAssessment(
            section_title=section.title,
            best_match_score=best_score,
            best_match_id=best_id,
            zone=zone,
            known_labels=known_labels,
        ))

    novel   = sum(1 for a in assessments if a.zone == "novel")
    mixed   = sum(1 for a in assessments if a.zone == "mixed")
    covered = sum(1 for a in assessments if a.zone == "covered")
    ratio   = (mixed + covered) / len(assessments) if assessments else 0.0

    return MaturityReport(
        total_sections=len(valid_sections),
        novel_sections=novel,
        mixed_sections=mixed,
        covered_sections=covered,
        coverage_ratio=ratio,
        section_assessments=assessments,
    )


# ── OKU candidate matching ────────────────────────────────────────────────────

@dataclass
class OKUMatch:
    kb_entry: KBEntry
    score: float
    match_type: str   # "exact" | "strong" | "suspect"


def find_oku_match(
    candidate_label: str,
    kb_entries: list[KBEntry],
    enrich_threshold: float = OKU_ENRICH_THRESHOLD,
    suspect_threshold: float = OKU_SUSPECT_THRESHOLD,
) -> Optional[OKUMatch]:
    """
    Given a P#1 OKU candidate label, find the best matching existing OKU.

    Returns:
      OKUMatch with match_type "exact"   → use enrichment flow
      OKUMatch with match_type "strong"  → use enrichment flow
      OKUMatch with match_type "suspect" → create new KU, flag as possible duplicate
      None                               → genuinely new concept
    """
    oku_entries = [e for e in kb_entries if e.ku_type == "OKU"]
    if not oku_entries:
        return None

    # Exact label match (case-insensitive) — always enrichment
    for entry in oku_entries:
        if entry.label.lower() == candidate_label.lower():
            return OKUMatch(kb_entry=entry, score=1.0, match_type="exact")

    # Embedding similarity
    cand_vec = _embed(candidate_label)
    best_score = 0.0
    best_entry = None
    for entry in oku_entries:
        score = _cosine(cand_vec, entry.embedding)
        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is None or best_score < suspect_threshold:
        return None
    if best_score >= enrich_threshold:
        return OKUMatch(kb_entry=best_entry, score=best_score, match_type="strong")
    return OKUMatch(kb_entry=best_entry, score=best_score, match_type="suspect")


# ── Source attribution (covered sections) ─────────────────────────────────────

def recognize_and_attribute(
    section: Section,
    kb_entries: list[KBEntry],
    paper_filename: str,
    threshold: float = SECTION_COVERED_THRESHOLD,
) -> list[str]:
    """
    For a covered section, record that this paper+section mentions the matched KUs.
    Updates attribution in the KB entry file's source field.
    Returns list of recognized KU IDs.
    """
    snippet = section.text[:512].strip()
    sec_vec = _embed(snippet)
    recognized = []

    for entry in kb_entries:
        score = _cosine(sec_vec, entry.embedding)
        if score >= threshold:
            _add_source_attribution(entry.source_file, paper_filename, section.title)
            recognized.append(entry.ku_id)

    return recognized


def _add_source_attribution(ku_file: Path, paper_filename: str, section_title: str) -> None:
    """
    Append paper+section attribution to an existing KU file.
    Works with both versioned (versions list) and flat (legacy) formats.
    For versioned files, attribution goes into the latest version's source.
    """
    d = yaml.safe_load(ku_file.read_text()) or {}

    if "versions" in d:
        # Versioned format: add attribution entry at top level
        attributions = d.get("attributions", [])
        for a in attributions:
            if a.get("paper") == paper_filename:
                secs = set(a.get("sections", []))
                secs.add(section_title)
                a["sections"] = sorted(secs)
                break
        else:
            attributions.append({"paper": paper_filename, "sections": [section_title]})
        d["attributions"] = attributions
    else:
        # Flat format: update source
        source = d.get("source", {})
        if isinstance(source, dict) and source.get("paper") == paper_filename:
            secs = set(source.get("sections", []))
            secs.add(section_title)
            source["sections"] = sorted(secs)
        elif isinstance(source, dict):
            sources = d.get("sources", [source])
            for s in sources:
                if isinstance(s, dict) and s.get("paper") == paper_filename:
                    secs = set(s.get("sections", []))
                    secs.add(section_title)
                    s["sections"] = sorted(secs)
                    break
            else:
                sources.append({"paper": paper_filename, "sections": [section_title]})
            d["sources"] = sources
            d.pop("source", None)

    ku_file.write_text(yaml.dump(d, allow_unicode=True, sort_keys=False))
