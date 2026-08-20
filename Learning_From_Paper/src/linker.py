"""
OKU Linking Pass (Stage 5).

After extraction and reconciliation, OKU structural fields
(parent_concept, child_concepts, parts) contain plain text labels —
not OKU IDs. This pass resolves those labels to actual OKU IDs,
populating parent_oku_id, child_oku_ids, and part_oku_ids.

Resolution strategy (in priority order):
  1. Exact match on label or alias in the index
  2. Semantic similarity match using nomic-embed-text (threshold: 0.90)
  3. Unresolved — label kept as text, ID left null

This enables the inspector to draw edges in the ontology graph.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ollama

from .storage import list_layer, save, ACTIVE
from .models import OKU

LINK_THRESHOLD = 0.90   # minimum similarity to accept a label→OKU match
EMBED_MODEL    = "nomic-embed-text"

LINK_REPORT_PATH = ACTIVE / "link_report.yaml"


# ── Embedding helpers ──────────────────────────────────────────────────────

def _embed(text: str) -> np.ndarray:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(response["embedding"], dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


# ── Label resolution ───────────────────────────────────────────────────────

@dataclass
class ResolvedLabel:
    original: str
    oku_id: str
    method: str    # "exact" | "alias" | "semantic"
    similarity: float


def _build_index(okus: list) -> tuple:
    """
    Returns:
      label_to_id: dict of canonical label → OKU ID (exact matches)
      alias_to_id: dict of alias → OKU ID
      id_to_vec:   dict of OKU ID → embedding vector (for semantic matching)
      id_to_oku:   dict of OKU ID → OKU object
    """
    label_to_id = {}
    alias_to_id = {}
    id_to_oku   = {}

    for oku in okus:
        label_to_id[oku.label.lower()] = oku.id
        for alias in (oku.aliases or []):
            alias_to_id[alias.lower()] = oku.id
        id_to_oku[oku.id] = oku

    return label_to_id, alias_to_id, id_to_oku


def _embed_all_okus(okus: list, id_to_oku: dict) -> dict:
    """Embed every OKU label+definition for semantic matching."""
    print(f"  Embedding {len(okus)} OKU labels for linking...")
    id_to_vec = {}
    for i, oku in enumerate(okus):
        text = f"{oku.label}: {oku.definition}" if oku.definition else oku.label
        id_to_vec[oku.id] = _embed(text)
        if (i + 1) % 10 == 0:
            print(f"    [{i+1}/{len(okus)}]")
    return id_to_vec


def _resolve_label(label: str,
                   label_to_id: dict,
                   alias_to_id: dict,
                   id_to_vec: dict,
                   id_to_oku: dict,
                   query_vec: np.ndarray) -> ResolvedLabel | None:
    """
    Try to resolve a text label to an OKU ID.
    Returns None if no confident match found.
    """
    low = label.strip().lower()

    # 1. Exact label match
    if low in label_to_id:
        return ResolvedLabel(label, label_to_id[low], "exact", 1.0)

    # 2. Alias match
    if low in alias_to_id:
        return ResolvedLabel(label, alias_to_id[low], "alias", 1.0)

    # 3. Semantic similarity
    best_id, best_sim = None, 0.0
    for oku_id, vec in id_to_vec.items():
        sim = _cosine(query_vec, vec)
        if sim > best_sim:
            best_sim = sim
            best_id = oku_id

    if best_sim >= LINK_THRESHOLD and best_id:
        return ResolvedLabel(label, best_id, "semantic", best_sim)

    return None


# ── Main linking pass ──────────────────────────────────────────────────────

def run_linking() -> None:
    """
    Stage 5: resolve OKU text labels to OKU IDs.
    Updates parent_oku_id, child_oku_ids, part_oku_ids on each OKU.
    Writes a link_report.yaml summarising what was resolved and what wasn't.
    """
    import yaml

    print("\n── OKU Linking pass ─────────────────────────────────")
    okus = [u for u in list_layer("OKU")]

    if not okus:
        print("  No OKUs found — nothing to link.")
        return

    label_to_id, alias_to_id, id_to_oku = _build_index(okus)
    id_to_vec = _embed_all_okus(okus, id_to_oku)

    resolved_total   = 0
    unresolved_total = 0
    report_entries   = []

    for oku in okus:
        changed = False
        entry   = {"id": oku.id, "label": oku.label,
                   "resolved": [], "unresolved": []}

        # Embed this OKU's label for use as query
        oku_vec = id_to_vec[oku.id]

        # ── parent_concept ────────────────────────────────────────────────
        if oku.parent_concept and not oku.parent_oku_id:
            q_vec = _embed(oku.parent_concept)
            res = _resolve_label(oku.parent_concept, label_to_id,
                                 alias_to_id, id_to_vec, id_to_oku, q_vec)
            if res and res.oku_id != oku.id:   # no self-links
                oku.parent_oku_id = res.oku_id
                changed = True
                resolved_total += 1
                entry["resolved"].append(
                    f"parent '{oku.parent_concept}' → {res.oku_id} ({res.method})")
            else:
                unresolved_total += 1
                entry["unresolved"].append(f"parent '{oku.parent_concept}'")

        # ── child_concepts ────────────────────────────────────────────────
        new_child_ids = list(oku.child_oku_ids)
        for child_label in (oku.child_concepts or []):
            if not child_label.strip():
                continue
            q_vec = _embed(child_label)
            res = _resolve_label(child_label, label_to_id,
                                 alias_to_id, id_to_vec, id_to_oku, q_vec)
            if res and res.oku_id != oku.id and res.oku_id not in new_child_ids:
                new_child_ids.append(res.oku_id)
                changed = True
                resolved_total += 1
                entry["resolved"].append(
                    f"child '{child_label}' → {res.oku_id} ({res.method})")
            else:
                unresolved_total += 1
                entry["unresolved"].append(f"child '{child_label}'")
        oku.child_oku_ids = new_child_ids

        # ── parts ─────────────────────────────────────────────────────────
        new_part_ids = list(oku.part_oku_ids)
        for part_label in (oku.parts or []):
            if not part_label.strip():
                continue
            q_vec = _embed(part_label)
            res = _resolve_label(part_label, label_to_id,
                                 alias_to_id, id_to_vec, id_to_oku, q_vec)
            if res and res.oku_id != oku.id and res.oku_id not in new_part_ids:
                new_part_ids.append(res.oku_id)
                changed = True
                resolved_total += 1
                entry["resolved"].append(
                    f"part '{part_label}' → {res.oku_id} ({res.method})")
            else:
                unresolved_total += 1
                entry["unresolved"].append(f"part '{part_label}'")
        oku.part_oku_ids = new_part_ids

        if changed:
            save(oku)

        if entry["resolved"] or entry["unresolved"]:
            report_entries.append(entry)

    # Write report
    report = {
        "summary": {
            "total_okus":      len(okus),
            "resolved_links":  resolved_total,
            "unresolved_links": unresolved_total,
            "resolution_rate": round(resolved_total /
                               max(1, resolved_total + unresolved_total), 3),
        },
        "details": report_entries,
    }
    with open(LINK_REPORT_PATH, "w") as f:
        yaml.dump(report, f, allow_unicode=True,
                  sort_keys=False, default_flow_style=False)

    print(f"\n  Resolved:   {resolved_total} label→ID links")
    print(f"  Unresolved: {unresolved_total} labels (kept as text)")
    print(f"  Resolution rate: {report['summary']['resolution_rate']*100:.1f}%")
    print(f"  Report → {LINK_REPORT_PATH.name}")
    print(f"\n  OKU graph edges now available for the inspector.")
