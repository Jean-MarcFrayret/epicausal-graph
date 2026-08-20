"""
Reconciliation module (Stage 4 — DD-015, DD-016, DD-017, DD-019).

Two distinct passes:

  PASS 1 — Deduplication (within-layer)
    Finds concepts in the same layer that are semantically equivalent.
    These are extraction artifacts (same concept extracted twice from
    different chunks), not legitimate anchor candidates.
    Flagged for human review: keep one, discard the other.

  PASS 2 — Anchoring (cross-layer)
    Finds concepts that appear in more than one layer — legitimate
    anchor node candidates. Creates ANC entries after human review.

Within each pass, same-paper and cross-paper comparisons are both
performed but labelled separately so the reviewer knows the context.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import ollama
import yaml

from .models import ANC, CausalPointer, AnchorRole
from .storage import list_layer, next_id, save, register_concept, BASE

EMBED_MODEL = "nomic-embed-text"

# Similarity thresholds (to be calibrated — DD-016)
HIGH_THRESHOLD = 0.92   # raised: very confident same concept
MID_THRESHOLD  = 0.85   # raised: was 0.75, too many false positives at lower values

DEDUP_QUEUE_PATH   = BASE / "dedup_review_queue.yaml"
ANCHOR_QUEUE_PATH  = BASE / "anchor_review_queue.yaml"


# ── Concept inventory ──────────────────────────────────────────────────────

@dataclass
class ConceptEntry:
    label: str
    role: str        # AnchorRole value
    layer: str       # OKU | CKU | PKU
    unit_id: str
    paper: str       # filename — extracted from the source field
    source_sentence: str

    @property
    def embedding_input(self) -> str:
        return f"[{self.role}] {self.source_sentence}"


def _paper_from_source(source: str) -> str:
    """Extract just the filename from a source string like 'paper.pdf, Section, page 3'."""
    return source.split(",")[0].strip() if source else "unknown"


def _collect_concepts() -> list[ConceptEntry]:
    entries = []

    for oku in list_layer("OKU"):
        if oku.validation_status == "ACCEPTED":
            entries.append(ConceptEntry(
                label=oku.label,
                role=AnchorRole.CONCEPT.value,
                layer="OKU",
                unit_id=oku.id,
                paper=_paper_from_source(oku.source),
                source_sentence=oku.definition or oku.label,
            ))

    for cku in list_layer("CKU"):
        if cku.validation_status == "ACCEPTED":
            src = cku.sources[0] if cku.sources else ""
            # Use mechanism for richer context; fall back to cause/effect label
            cause_sentence = (f"{cku.cause}: {cku.mechanism}"
                              if cku.mechanism else cku.cause)
            effect_sentence = (f"{cku.effect}: {cku.mechanism}"
                               if cku.mechanism else cku.effect)
            entries.append(ConceptEntry(
                label=cku.cause,
                role=AnchorRole.CAUSE.value,
                layer="CKU",
                unit_id=cku.id,
                paper=_paper_from_source(src),
                source_sentence=cause_sentence,
            ))
            entries.append(ConceptEntry(
                label=cku.effect,
                role=AnchorRole.EFFECT.value,
                layer="CKU",
                unit_id=cku.id,
                paper=_paper_from_source(src),
                source_sentence=effect_sentence,
            ))

    for pku in list_layer("PKU"):
        if pku.validation_status == "ACCEPTED":
            src = pku.sources[0] if pku.sources else ""
            entries.append(ConceptEntry(
                label=pku.subject,
                role=AnchorRole.SUBJECT.value,
                layer="PKU",
                unit_id=pku.id,
                paper=_paper_from_source(src),
                source_sentence=pku.claim,
            ))

    return entries


# ── Embedding ──────────────────────────────────────────────────────────────

def _embed(text: str) -> np.ndarray:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(response["embedding"], dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _embed_all(entries: list[ConceptEntry]) -> list[np.ndarray]:
    print(f"  Embedding {len(entries)} concepts with {EMBED_MODEL}...")
    vectors = []
    for i, entry in enumerate(entries):
        print(f"    [{i+1}/{len(entries)}] [{entry.layer}] {entry.label[:50]}")
        vectors.append(_embed(entry.embedding_input))
    return vectors


# ── Pair detection ─────────────────────────────────────────────────────────

@dataclass
class SimilarPair:
    entry_a: ConceptEntry
    entry_b: ConceptEntry
    similarity: float
    flag: str        # "probable_same" | "possible_related"
    scope: str       # "same_paper" | "cross_paper"
    pass_type: str   # "dedup" | "anchor"


def _exact_label_dedup(entries: list[ConceptEntry],
                        vectors: list[np.ndarray]) -> tuple[list[SimilarPair],
                                                             set[tuple]]:
    """
    Pass 0 — exact label match within the same layer.

    If two OKU/CKU/PKU entries share the same normalised label they are
    almost certainly extraction duplicates (same concept mentioned in
    multiple chunks). This catches duplicates whose context-dependent
    definitions landed below the embedding similarity threshold.

    Returns (exact_pairs, seen_pairs) where seen_pairs is a set of
    (i, j) index pairs already added, so the embedding pass can skip them.
    """
    from collections import defaultdict
    exact_pairs: list[SimilarPair] = []
    seen: set[tuple] = set()

    # Group indices by (layer, normalised_label)
    # Only OKU entries are standalone concepts — CKU/PKU entries are
    # roles (cause, effect, subject) in relationships. Two CKUs with the
    # same effect label are NOT duplicates; they are different causal links.
    groups: dict[tuple, list[int]] = defaultdict(list)
    for idx, e in enumerate(entries):
        if e.layer != "OKU":
            continue  # exact-label dedup applies to OKU only
        key = (e.layer, e.label.strip().lower())
        groups[key].append(idx)

    for (layer, _), idxs in groups.items():
        if len(idxs) < 2:
            continue
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                i, j = idxs[ii], idxs[jj]
                a, b = entries[i], entries[j]
                # Skip cause vs effect from the SAME CKU unit
                if a.unit_id == b.unit_id:
                    continue
                sim = _cosine(vectors[i], vectors[j])
                scope = "same_paper" if a.paper == b.paper else "cross_paper"
                exact_pairs.append(SimilarPair(
                    a, b, sim, "probable_same", scope, "dedup"))
                seen.add((i, j))

    exact_pairs.sort(key=lambda p: p.similarity, reverse=True)
    return exact_pairs, seen


def _classify_pairs(entries: list[ConceptEntry],
                    vectors: list[np.ndarray],
                    skip_pairs: set[tuple] | None = None) -> tuple[list[SimilarPair],
                                                                    list[SimilarPair]]:
    """
    Returns (dedup_pairs, anchor_pairs).
    dedup  = same layer, high similarity  → probable extraction duplicate
    anchor = different layer, above threshold → legitimate anchor candidate

    skip_pairs: (i,j) index pairs already handled by exact-label pass.
    """
    skip_pairs = skip_pairs or set()
    dedup_pairs  = []
    anchor_pairs = []
    n = len(entries)

    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in skip_pairs:
                continue
            a, b = entries[i], entries[j]
            sim = _cosine(vectors[i], vectors[j])
            scope = "same_paper" if a.paper == b.paper else "cross_paper"

            if a.layer == b.layer:
                # Skip cause vs effect from the SAME CKU unit
                if a.unit_id == b.unit_id:
                    continue
                # Same layer, different units → deduplication candidate
                if sim >= HIGH_THRESHOLD:
                    dedup_pairs.append(SimilarPair(
                        a, b, sim, "probable_same", scope, "dedup"))
            else:
                # Different layers → anchor candidate
                if sim >= HIGH_THRESHOLD:
                    anchor_pairs.append(SimilarPair(
                        a, b, sim, "probable_same", scope, "anchor"))
                elif sim >= MID_THRESHOLD:
                    anchor_pairs.append(SimilarPair(
                        a, b, sim, "possible_related", scope, "anchor"))

    dedup_pairs.sort(key=lambda p: p.similarity, reverse=True)
    anchor_pairs.sort(key=lambda p: p.similarity, reverse=True)
    return dedup_pairs, anchor_pairs


# ── Review queue helpers ───────────────────────────────────────────────────

def _pair_to_dict(p: SimilarPair) -> dict:
    return {
        "pass_type":  p.pass_type,
        "flag":       p.flag,
        "scope":      p.scope,
        "similarity": round(p.similarity, 4),
        "concept_a": {
            "label":   p.entry_a.label,
            "role":    p.entry_a.role,
            "layer":   p.entry_a.layer,
            "unit_id": p.entry_a.unit_id,
            "paper":   p.entry_a.paper,
            "sentence": p.entry_a.source_sentence,
        },
        "concept_b": {
            "label":   p.entry_b.label,
            "role":    p.entry_b.role,
            "layer":   p.entry_b.layer,
            "unit_id": p.entry_b.unit_id,
            "paper":   p.entry_b.paper,
            "sentence": p.entry_b.source_sentence,
        },
        # Human fills these in:
        "decision":        None,   # dedup: "keep_a"|"keep_b"|"keep_both"
                                   # anchor: "merge"|"link"|"separate"
        "canonical_label": None,   # anchor merge only: label to keep
        "processed":       False,
    }


def _write_queue(pairs: list[SimilarPair], path: Path,
                 instructions: str) -> None:
    items = [_pair_to_dict(p) for p in pairs]
    with open(path, "w") as f:
        yaml.dump({"instructions": instructions, "pairs": items},
                  f, allow_unicode=True, sort_keys=False,
                  default_flow_style=False)
    print(f"  → {path.name}  ({len(items)} pair(s))")


def _load_queue(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get("pairs", [])


def _save_queue(pairs: list[dict], path: Path) -> None:
    existing = {}
    if path.exists():
        with open(path) as f:
            existing = yaml.safe_load(f) or {}
    existing["pairs"] = pairs
    with open(path, "w") as f:
        yaml.dump(existing, f, allow_unicode=True,
                  sort_keys=False, default_flow_style=False)


# ── Apply decisions ────────────────────────────────────────────────────────

def _apply_dedup(pairs: list[dict]) -> None:
    """
    Dedup decisions: keep_a, keep_b, keep_both.
    keep_a / keep_b → mark the discarded unit as FLAGGED with reason 'duplicate'
                      AND absorb its definition+source into the winner's alt_definitions
    keep_both       → no action (reviewer confirmed they are distinct)
    """
    from .storage import load_oku, load_cku, load_pku

    loaders = {"OKU": load_oku, "CKU": load_cku, "PKU": load_pku}

    for item in pairs:
        if item.get("applied") or item.get("decision") is None:
            continue
        decision = item["decision"]
        if decision == "keep_both":
            item["applied"] = True
            continue

        keep_side    = item["concept_a"] if decision == "keep_a" else item["concept_b"]
        discard_side = item["concept_b"] if decision == "keep_a" else item["concept_a"]
        layer        = discard_side["layer"]
        loser_id     = discard_side["unit_id"]
        winner_id    = keep_side["unit_id"]

        loser  = loaders[layer](loser_id)
        loser.validation_status = "FLAGGED"
        loser.validation_flags.append("duplicate — discarded during dedup review")
        save(loser)
        print(f"    Marked {loser_id} as duplicate (discarded)")

        # For OKU: absorb the loser's definition and source into the winner
        # so that all textual angles are available at retrieval time.
        if layer == "OKU":
            winner = loaders["OKU"](winner_id)
            alt = {
                "source_oku_id": loser_id,
                "label":         loser.label,
                "definition":    loser.definition,
                "source":        loser.source,
            }
            # Avoid duplicates if applied more than once
            existing_ids = {a.get("source_oku_id") for a in winner.alt_definitions}
            if loser_id not in existing_ids:
                winner.alt_definitions.append(alt)
                save(winner)
                print(f"    Absorbed {loser_id} definition → {winner_id}.alt_definitions")

        item["applied"] = True


def _apply_anchors(pairs: list[dict]) -> None:
    """
    Anchor decisions: merge, link, separate.
    merge / link → create ANC entry
    separate     → no action
    """
    for item in pairs:
        if item.get("applied") or item.get("decision") not in ("merge", "link"):
            continue

        a = item["concept_a"]
        b = item["concept_b"]
        canonical = item.get("canonical_label") or a["label"]

        anc_id = next_id("ANC")
        anc = ANC(id=anc_id, canonical_label=canonical)

        for side in (a, b):
            role = side["role"]
            uid  = side["unit_id"]
            if role == AnchorRole.CONCEPT.value:
                anc.ontology_pointer = uid
            elif role in (AnchorRole.CAUSE.value, AnchorRole.EFFECT.value):
                anc.causal_pointers.append(CausalPointer(cku_id=uid, role=role))
            elif role == AnchorRole.SUBJECT.value:
                anc.proposition_pointers.append(uid)

        save(anc)
        register_concept(canonical, "ANC", anc_id)
        print(f"    Created {anc_id}: '{canonical}' ({item['decision']})")
        item["applied"] = True


# ── Public API ─────────────────────────────────────────────────────────────

def run_reconciliation() -> None:
    """
    Stage 4: collect → embed → classify into dedup + anchor queues.
    Writes two review queue files for human inspection.
    """
    print("\n── Reconciliation pass ──────────────────────────────")
    entries = _collect_concepts()
    print(f"  Collected {len(entries)} concept entries across all layers.")

    if not entries:
        print("  No accepted units found — nothing to reconcile.")
        return

    vectors = _embed_all(entries)

    # Pass 0 — exact label match (catches same-concept re-extractions across chunks)
    exact_pairs, seen = _exact_label_dedup(entries, vectors)
    # Pass 1 — embedding similarity (catches near-synonyms, below-threshold dups)
    dedup_pairs, anchor_pairs = _classify_pairs(entries, vectors, skip_pairs=seen)
    # Merge exact + embedding dedup queues (exact first — highest priority)
    all_dedup = exact_pairs + dedup_pairs

    print(f"\n  Pass 0 (exact label):   {len(exact_pairs)} exact-label duplicate(s)")
    print(f"  Pass 1 (deduplication): {len(dedup_pairs)} similarity duplicate candidate(s)")
    print(f"  Pass 2 (anchoring):     {len(anchor_pairs)} cross-layer anchor candidate(s)")

    if all_dedup:
        _write_queue(
            all_dedup, DEDUP_QUEUE_PATH,
            "Deduplication review. For each pair set decision to: "
            "keep_a / keep_b (discard the other) / keep_both (they are distinct)."
        )

    if anchor_pairs:
        _write_queue(
            anchor_pairs, ANCHOR_QUEUE_PATH,
            "Anchor node review. For each pair set decision to: "
            "merge (same concept, pick canonical_label) / "
            "link (related but distinct) / separate (false positive)."
        )

    if not all_dedup and not anchor_pairs:
        print("  No similar pairs found above thresholds.")
        return

    print("\n  Edit the queue file(s), then run: python run.py --reconcile-apply")


def apply_reconciliation() -> None:
    """Stage 4d–e: read human decisions, apply dedup + create ANC entries."""
    print("\n── Applying reconciliation decisions ────────────────")

    dedup_pairs = _load_queue(DEDUP_QUEUE_PATH)
    if dedup_pairs:
        pending = sum(1 for p in dedup_pairs if not p.get("applied")
                      and p.get("decision") is not None)
        print(f"  Dedup: {pending} decision(s) to apply")
        _apply_dedup(dedup_pairs)
        _save_queue(dedup_pairs, DEDUP_QUEUE_PATH)

    anchor_pairs = _load_queue(ANCHOR_QUEUE_PATH)
    if anchor_pairs:
        pending = sum(1 for p in anchor_pairs if not p.get("applied")
                      and p.get("decision") is not None)
        print(f"  Anchoring: {pending} decision(s) to apply")
        _apply_anchors(anchor_pairs)
        _save_queue(anchor_pairs, ANCHOR_QUEUE_PATH)
