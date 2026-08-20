"""
Anchor pass ("dreaming") — links the CKU/ECKU layer to the OKU layer.

Conceptually a post-extraction consolidation step, separate from extraction.
Scans every CKU/ECKU cause and effect, matches it against the OKU ontology layer
by embedding similarity, and writes anchor pointers back into the KU files.

3-zone matching (per DESIGN.md):
  strong    (cosine >= 0.80): write {cause,effect}_oku_id        — definite link
  candidate (0.60-0.80):      write possible_{cause,effect}_oku_id — flagged for review
  no match  (< 0.60):         leave null

Idempotent: re-running recomputes and overwrites the anchor fields. Safe to run
again as the KB grows.

Usage:
  python run_anchor_pass.py --kb <dir> [<dir> ...]
  python run_anchor_pass.py --kb-c8        # shorthand for the 7 C8 run dirs
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.recognition import _embed, _cosine

# Anchor threshold is env-settable for the A4 sensitivity sweep (default = the
# reviewed 0.80). CANDIDATE stays fixed.
STRONG_THRESHOLD    = float(os.environ.get("ANCHOR_STRONG", "0.80"))
CANDIDATE_THRESHOLD = 0.60

KB_ROOT = Path("KnowledgeBase") / "Papers"

# The 7 C8 run dirs, in extraction order.
C8_KB_DIRS = [
    KB_ROOT / "2602.05665v1"          / "sections_c8b_embedding",
    KB_ROOT / "Survey_of_Memory_SSRN" / "incremental_c8b_embedding",
    KB_ROOT / "2505.00675v3"          / "incremental_c8b_embedding",
    KB_ROOT / "2512.13564v2"          / "incremental_c8b_embedding",
    KB_ROOT / "2602.19320v2"          / "incremental_c8b_embedding",
    KB_ROOT / "2603.07670v1"          / "incremental_c8b_embedding",
    KB_ROOT / "AI_Memory"             / "incremental_c8b_embedding",
]


@dataclass
class OKURef:
    oku_id: str            # globally unique: "<paper_id>/<ku_id>"
    text: str              # label or alias used for this embedding
    embedding: list[float]


def _paper_id(run_dir: Path) -> str:
    # run_dir = KnowledgeBase/Papers/<paper_id>/<run_label>
    return run_dir.parent.name


def _oku_texts(d: dict) -> tuple[str, list[str]]:
    """Return (label, aliases) from a versioned or flat OKU dict."""
    label = d.get("label", "")
    aliases: list[str] = []
    if "versions" in d:
        for v in d.get("versions", []) or []:
            aliases += v.get("aliases", []) or []
            aliases += v.get("added_aliases", []) or []
    else:
        aliases += d.get("aliases", []) or []
    return label, [a for a in aliases if a]


def build_oku_index(kb_dirs: list[Path]) -> list[OKURef]:
    """Embed every OKU label + alias across all KB dirs."""
    refs: list[OKURef] = []
    seen: set[str] = set()
    for run_dir in kb_dirs:
        oku_dir = run_dir / "OKU"
        if not oku_dir.exists():
            continue
        pid = _paper_id(run_dir)
        for f in sorted(oku_dir.glob("*.yaml")):
            key = str(f.resolve())
            if key in seen:
                continue
            seen.add(key)
            d = yaml.safe_load(f.read_text()) or {}
            ku_id = d.get("ku_id") or d.get("id") or f.stem
            oku_id = f"{pid}/{ku_id}"
            label, aliases = _oku_texts(d)
            for text in [label, *aliases]:
                if text:
                    refs.append(OKURef(oku_id=oku_id, text=text, embedding=_embed(text)))
    return refs


def best_oku(phrase: str, index: list[OKURef]) -> tuple[str | None, float]:
    """Return (oku_id, score) for the best-matching OKU, or (None, score)."""
    if not phrase:
        return None, 0.0
    vec = _embed(phrase)
    best_id, best_score = None, 0.0
    for ref in index:
        s = _cosine(vec, ref.embedding)
        if s > best_score:
            best_id, best_score = ref.oku_id, s
    return best_id, best_score


def _anchor_fields(phrase: str, index: list[OKURef], role: str) -> dict:
    """Compute anchor fields for one cause/effect phrase. role = 'cause' | 'effect'."""
    oku_id, score = best_oku(phrase, index)
    out: dict = {f"{role}_oku_id": None, f"possible_{role}_oku_id": None}
    if oku_id is None:
        return out, "none"
    if score >= STRONG_THRESHOLD:
        out[f"{role}_oku_id"] = oku_id
        return out, "strong"
    if score >= CANDIDATE_THRESHOLD:
        out[f"possible_{role}_oku_id"] = oku_id
        return out, "candidate"
    return out, "none"


def run(kb_dirs: list[Path]) -> None:
    print(f"Anchor pass over {len(kb_dirs)} KB dir(s)")
    print("Building OKU index (embedding labels + aliases) ...")
    index = build_oku_index(kb_dirs)
    print(f"  {len(index)} OKU label/alias embeddings indexed\n")

    stats = {"cause": {"strong": 0, "candidate": 0, "none": 0},
             "effect": {"strong": 0, "candidate": 0, "none": 0}}
    n_files = 0

    for run_dir in kb_dirs:
        for ku_type in ("CKU", "ECKU"):
            type_dir = run_dir / ku_type
            if not type_dir.exists():
                continue
            for f in sorted(type_dir.glob("*.yaml")):
                d = yaml.safe_load(f.read_text()) or {}
                cause_fields, cz = _anchor_fields(d.get("cause", ""), index, "cause")
                effect_fields, ez = _anchor_fields(d.get("effect", ""), index, "effect")
                d.update(cause_fields)
                d.update(effect_fields)
                f.write_text(yaml.dump(d, allow_unicode=True, sort_keys=False))
                stats["cause"][cz] += 1
                stats["effect"][ez] += 1
                n_files += 1

    print(f"Anchored {n_files} CKU/ECKU files.\n")
    for role in ("cause", "effect"):
        s = stats[role]
        tot = sum(s.values()) or 1
        print(f"  {role:6s}: strong {s['strong']:4d} ({s['strong']/tot:.0%})  "
              f"candidate {s['candidate']:4d} ({s['candidate']/tot:.0%})  "
              f"none {s['none']:4d} ({s['none']/tot:.0%})")


C8_MERGED_DIR = Path("KnowledgeBase") / "C8_merged"


def build_oku_index_from_dir(oku_dir: Path) -> list[OKURef]:
    """Build OKU index from a flat merged OKU directory (run_cross_reconcile output)."""
    refs: list[OKURef] = []
    if not oku_dir.exists():
        return refs
    for f in sorted(oku_dir.glob("*.yaml")):
        d = yaml.safe_load(f.read_text()) or {}
        # After reconciliation ku_id is the winner's global id e.g. "2602.05665v1/OKU-0014"
        ku_id = d.get("ku_id") or d.get("id") or f.stem
        label = (d.get("label") or "").strip()
        aliases = [a for a in (d.get("aliases") or []) if a]
        # Also embed alt_definitions labels as aliases
        for alt in (d.get("alt_definitions") or []):
            alt_label = (alt.get("label") or "").strip()
            if alt_label and alt_label not in aliases and alt_label != label:
                aliases.append(alt_label)
        for text in [label, *aliases]:
            if text:
                refs.append(OKURef(oku_id=ku_id, text=text, embedding=_embed(text)))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", nargs="+", default=None, help="KB run dirs to anchor")
    ap.add_argument("--kb-c8", action="store_true", help="Use the 7 C8 run dirs")
    ap.add_argument("--kb-c8-merged", action="store_true",
                    help="Anchor the merged C8 KB (KnowledgeBase/C8_merged)")
    ap.add_argument("--merged-dir", default=None,
                    help="Anchor an arbitrary reconciled KB dir, e.g. KnowledgeBase/drone_merged")
    args = ap.parse_args()

    if args.kb_c8_merged or args.merged_dir:
        # Use the reconciled OKU index (richer, deduped) and write anchors back
        # into that merged KB's own CKU/ECKU files (the single source of truth).
        merged_dir = Path(args.merged_dir) if args.merged_dir else C8_MERGED_DIR
        merged_oku_dir = merged_dir / "OKU"
        if not merged_oku_dir.exists():
            print(f"ERROR: {merged_oku_dir} not found — run run_cross_reconcile.py first")
            sys.exit(1)
        print(f"Anchor pass — merged OKU index from {merged_oku_dir}")
        print("Building OKU index (embedding merged labels + aliases) ...")
        index = build_oku_index_from_dir(merged_oku_dir)
        print(f"  {len(index)} OKU label/alias embeddings indexed\n")

        # Write anchor fields back into original per-paper files
        stats = {"cause": {"strong": 0, "candidate": 0, "none": 0},
                 "effect": {"strong": 0, "candidate": 0, "none": 0}}
        # Anchor the deduped edges in the single source of truth (C8_merged),
        # not the per-paper dirs. Reconcile already wrote deduped CKU/ECKU there.
        n_files = 0
        for ku_type in ("CKU", "ECKU"):
            type_dir = merged_dir / ku_type
            if not type_dir.exists():
                continue
            for f in sorted(type_dir.glob("*.yaml")):
                d = yaml.safe_load(f.read_text()) or {}
                cause_fields, cz = _anchor_fields(d.get("cause", ""), index, "cause")
                effect_fields, ez = _anchor_fields(d.get("effect", ""), index, "effect")
                d.update(cause_fields)
                d.update(effect_fields)
                f.write_text(yaml.dump(d, allow_unicode=True, sort_keys=False))
                stats["cause"][cz] += 1
                stats["effect"][ez] += 1
                n_files += 1

        print(f"Anchored {n_files} CKU/ECKU files in {merged_dir} (single source).\n")
        for role in ("cause", "effect"):
            s = stats[role]
            tot = sum(s.values()) or 1
            print(f"  {role:6s}: strong {s['strong']:4d} ({s['strong']/tot:.0%})  "
                  f"candidate {s['candidate']:4d} ({s['candidate']/tot:.0%})  "
                  f"none {s['none']:4d} ({s['none']/tot:.0%})")
        return

    if args.kb_c8:
        kb_dirs = C8_KB_DIRS
    elif args.kb:
        kb_dirs = [Path(p) for p in args.kb]
    else:
        ap.print_help()
        sys.exit(1)

    missing = [d for d in kb_dirs if not d.exists()]
    if missing:
        print("ERROR: missing KB dirs:")
        for d in missing:
            print(f"  {d}")
        sys.exit(1)

    run(kb_dirs)


if __name__ == "__main__":
    main()
