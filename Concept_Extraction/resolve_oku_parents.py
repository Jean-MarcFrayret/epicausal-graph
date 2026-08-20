"""
Resolve parent_concept / child_concepts / parts labels to OKU IDs in the
merged KB (KnowledgeBase/C8_merged/OKU/).

Uses embedding similarity against the merged OKU index to find the best
matching OKU for each string label, then writes:
  parent_oku_id          (cosine >= STRONG_THRESHOLD)
  possible_parent_oku_id (cosine >= CANDIDATE_THRESHOLD)

Idempotent — safe to re-run.

Usage:
  python resolve_oku_parents.py
  python resolve_oku_parents.py --threshold-strong 0.82
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.recognition import _embed, _cosine

STRONG_THRESHOLD    = 0.80
CANDIDATE_THRESHOLD = 0.60
MERGED_OKU_DIR = Path("KnowledgeBase") / "C8_merged" / "OKU"


def build_label_index(oku_dir: Path) -> dict[str, tuple[str, np.ndarray]]:
    """Return {oku_file_stem: (ku_id, embedding_of_label)} for every merged OKU."""
    index: dict[str, tuple[str, np.ndarray]] = {}
    files = sorted(oku_dir.glob("*.yaml"))
    print(f"Embedding {len(files)} merged OKU labels …")
    for i, f in enumerate(files):
        d = yaml.safe_load(f.read_text()) or {}
        label = (d.get("label") or "").strip()
        ku_id = d.get("ku_id") or f.stem
        if not label:
            continue
        emb = np.array(_embed(label), dtype=np.float32)
        index[f.stem] = (ku_id, label, emb)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)}")
    print(f"  {len(files)}/{len(files)} — done\n")
    return index


def _best_match(
    phrase: str,
    index: dict,
    exclude_stem: str,
    strong_threshold: float,
    candidate_threshold: float,
) -> tuple[str | None, str | None]:
    """
    Return (strong_ku_id, candidate_ku_id) for the best-matching OKU label.
    exclude_stem: skip self (the OKU being resolved).
    """
    if not phrase or phrase.strip().upper() in ("NULL", ""):
        return None, None
    vec = np.array(_embed(phrase), dtype=np.float32)
    best_score, best_id = 0.0, None
    for stem, (ku_id, _label, emb) in index.items():
        if stem == exclude_stem:
            continue
        s = _cosine(vec, emb)
        if s > best_score:
            best_score, best_id = s, ku_id
    if best_id and best_score >= strong_threshold:
        return best_id, None
    if best_id and best_score >= candidate_threshold:
        return None, best_id
    return None, None


def run(strong_threshold: float = STRONG_THRESHOLD,
        candidate_threshold: float = CANDIDATE_THRESHOLD,
        merged_oku_dir: Path = MERGED_OKU_DIR) -> None:
    if not merged_oku_dir.exists():
        print(f"ERROR: {merged_oku_dir} not found — run run_cross_reconcile.py first")
        return

    index = build_label_index(merged_oku_dir)

    stats = {"parent_strong": 0, "parent_candidate": 0, "parent_none": 0}
    n = 0

    for f in sorted(merged_oku_dir.glob("*.yaml")):
        d = yaml.safe_load(f.read_text()) or {}
        changed = False

        # ── parent_concept ────────────────────────────────────────────────
        parent_label = (d.get("parent_concept") or "").strip()
        if parent_label and parent_label.upper() != "NULL":
            strong_id, cand_id = _best_match(
                parent_label, index, f.stem, strong_threshold, candidate_threshold
            )
            if strong_id:
                d["parent_oku_id"] = strong_id
                stats["parent_strong"] += 1
                changed = True
            elif cand_id:
                d["possible_parent_oku_id"] = cand_id
                stats["parent_candidate"] += 1
                changed = True
            else:
                stats["parent_none"] += 1
        else:
            stats["parent_none"] += 1

        if changed:
            f.write_text(yaml.dump(d, allow_unicode=True, sort_keys=False))
        n += 1

    print(f"Resolved parent_concept for {n} merged OKUs:")
    tot = sum(stats.values()) or 1
    print(f"  Strong  (≥{strong_threshold}):    {stats['parent_strong']:4d}  "
          f"({stats['parent_strong']/tot:.0%})")
    print(f"  Candidate (≥{candidate_threshold}): {stats['parent_candidate']:4d}  "
          f"({stats['parent_candidate']/tot:.0%})")
    print(f"  No match:             {stats['parent_none']:4d}  "
          f"({stats['parent_none']/tot:.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold-strong",    type=float, default=STRONG_THRESHOLD)
    ap.add_argument("--threshold-candidate", type=float, default=CANDIDATE_THRESHOLD)
    ap.add_argument("--merged-dir", default=None,
                    help="Merged KB root whose OKU/ subdir to resolve (default "
                         "KnowledgeBase/C8_merged). E.g. KnowledgeBase/scm_merged "
                         "to resolve another corpus without touching Study-1 data.")
    args = ap.parse_args()
    oku_dir = (Path(args.merged_dir) / "OKU") if args.merged_dir else MERGED_OKU_DIR
    run(strong_threshold=args.threshold_strong,
        candidate_threshold=args.threshold_candidate,
        merged_oku_dir=oku_dir)


if __name__ == "__main__":
    main()
