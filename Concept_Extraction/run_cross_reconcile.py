"""
Cross-paper OKU reconciliation for the C8 knowledge base.

Algorithm:
  1. Load all OKUs from the 7 *c8b_embedding paper dirs.
  2. Embed each (label + definition) with nomic-embed-text.
  3. Build a cross-paper similarity graph (pairs >= threshold, default 0.85).
  4. Find connected components — each component becomes one merged OKU.
  5. Within each component, elect the richest OKU as the winner.
     All other definitions are kept in alt_definitions (Inspector renders these).
     Aliases, properties, child_concepts, and parts are unioned.
  6. Write merged OKUs to KnowledgeBase/C8_merged/OKU/
  7. Copy CKU and ECKU files unchanged to C8_merged/CKU/ and C8_merged/ECKU/
     (anchor IDs will be stale — run run_anchor_pass.py --kb-c8-merged afterwards).

Usage:
  python run_cross_reconcile.py              # use default threshold 0.85
  python run_cross_reconcile.py --threshold 0.88
  python run_cross_reconcile.py --dry-run    # report stats without writing
"""
from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.recognition import _embed, _cosine

# ── Config ─────────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.85
KB_ROOT   = Path("KnowledgeBase") / "Papers"
OUT_ROOT  = Path("KnowledgeBase") / "C8_merged"

C8_KB_DIRS = [
    KB_ROOT / "2602.05665v1"          / "sections_c8b_embedding",
    KB_ROOT / "Survey_of_Memory_SSRN" / "incremental_c8b_embedding",
    KB_ROOT / "2505.00675v3"          / "incremental_c8b_embedding",
    KB_ROOT / "2512.13564v2"          / "incremental_c8b_embedding",
    KB_ROOT / "2602.19320v2"          / "incremental_c8b_embedding",
    KB_ROOT / "2603.07670v1"          / "incremental_c8b_embedding",
    KB_ROOT / "AI_Memory"             / "incremental_c8b_embedding",
]


# ── Helpers ────────────────────────────────────────────────────────────────

def _paper_id(run_dir: Path) -> str:
    return run_dir.parent.name


def _global_id(run_dir: Path, ku_id: str) -> str:
    return f"{_paper_id(run_dir)}/{ku_id}"


def _richness(u: dict) -> int:
    """Score used to elect the winner within a merge group (higher = better)."""
    score = len(u.get("definition") or "")
    score += 20 * len(u.get("aliases") or [])
    score += 15 * len(u.get("properties") or {})
    score += 10 * len(u.get("child_concepts") or [])
    score += 10 * len(u.get("parts") or [])
    return score


def _flatten_versioned(raw: dict) -> dict:
    """
    Flatten a versioned OKU (versions list) into a simple dict.
    Unions fields across all versions so the full accumulated knowledge
    is available for comparison and merging.
    """
    if "definition" in raw and raw["definition"]:
        return raw   # already flat (e.g. from Inspector export)

    versions = raw.get("versions") or []
    if not versions:
        return raw

    v0 = versions[0]
    label          = raw.get("label", "")
    definition     = v0.get("definition", "")
    parent_concept = v0.get("parent_concept")
    child_concepts = list(v0.get("child_concepts") or [])
    parts          = list(v0.get("parts") or [])
    properties     = dict(v0.get("properties") or {})
    aliases        = list(v0.get("aliases") or [])
    source         = v0.get("source")

    # Union contributions from later versions
    for v in versions[1:]:
        updated_def = v.get("updated_definition")
        if updated_def and updated_def.strip().upper() not in ("NULL", ""):
            definition = updated_def   # later version overrides
        for c in (v.get("added_child_concepts") or []):
            if c and c not in child_concepts:
                child_concepts.append(c)
        for p in (v.get("added_parts") or []):
            if p and p not in parts:
                parts.append(p)
        for k, val in (v.get("added_properties") or {}).items():
            if k not in properties:
                properties[k] = val
        for a in (v.get("added_aliases") or []):
            if a and a not in aliases:
                aliases.append(a)

    return {
        "ku_id":         raw.get("ku_id") or raw.get("id", ""),
        "label":         label,
        "definition":    definition,
        "parent_concept": parent_concept,
        "child_concepts": child_concepts,
        "parts":          parts,
        "properties":     properties,
        "aliases":        aliases,
        "source":         source,
        "validation_status": v0.get("validation_status", "ACCEPTED"),
        "validation_flags":  v0.get("validation_flags") or [],
        "attributions":  raw.get("attributions"),
    }


def _load_all_okus(kb_dirs: list[Path]) -> list[dict]:
    """Load every OKU from all C8 dirs, flatten versioned format, inject metadata."""
    all_okus = []
    for run_dir in kb_dirs:
        oku_dir = run_dir / "OKU"
        if not oku_dir.exists():
            continue
        pid = _paper_id(run_dir)
        for f in sorted(oku_dir.glob("*.yaml")):
            raw = yaml.safe_load(f.read_text()) or {}
            if not raw:
                continue
            d = _flatten_versioned(raw)
            ku_id = d.get("ku_id") or f.stem
            d["_global_id"] = f"{pid}/{ku_id}"
            d["_run_dir"]   = str(run_dir)
            d["_file"]      = str(f)
            all_okus.append(d)
    return all_okus


# ── Union-Find for connected components ───────────────────────────────────

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


# ── Merge logic ────────────────────────────────────────────────────────────

def _merge_group(units: list[dict]) -> dict:
    """
    Merge a connected component into one OKU.
    Winner = richest unit. All non-winner definitions become alt_definitions.
    Aliases, properties, child_concepts, parts are unioned.
    """
    winner = max(units, key=_richness)

    alt_definitions = []
    merged_aliases     : list[str] = list(winner.get("aliases") or [])
    merged_properties  : dict      = dict(winner.get("properties") or {})
    merged_children    : list[str] = list(winner.get("child_concepts") or [])
    merged_parts       : list[str] = list(winner.get("parts") or [])

    winner_label = (winner.get("label") or "").strip().lower()

    for u in units:
        if u["_global_id"] == winner["_global_id"]:
            continue

        # Absorb alt definition
        defn = (u.get("definition") or "").strip()
        if defn and defn.upper() != "NULL":
            alt_definitions.append({
                "label":        u.get("label", ""),
                "definition":   defn,
                "source":       u.get("source", ""),
                "source_oku_id": u["_global_id"],
            })

        # Union aliases (deduplicated, exclude winner's own label)
        for alias in (u.get("aliases") or []):
            alias_clean = alias.strip()
            if alias_clean and alias_clean.lower() != winner_label \
                    and alias_clean not in merged_aliases:
                merged_aliases.append(alias_clean)

        # Add non-winner label as alias if distinct
        u_label = (u.get("label") or "").strip()
        if u_label and u_label.lower() != winner_label and u_label not in merged_aliases:
            merged_aliases.append(u_label)

        # Union properties (winner's values take priority)
        for k, v in (u.get("properties") or {}).items():
            if k not in merged_properties:
                merged_properties[k] = v

        # Union child_concepts and parts
        for c in (u.get("child_concepts") or []):
            if c not in merged_children:
                merged_children.append(c)
        for p in (u.get("parts") or []):
            if p not in merged_parts:
                merged_parts.append(p)

    merged = dict(winner)
    # Strip private fields
    for key in ("_global_id", "_run_dir", "_file"):
        merged.pop(key, None)

    merged["aliases"]        = merged_aliases or []
    merged["properties"]     = merged_properties or {}
    merged["child_concepts"] = merged_children or []
    merged["parts"]          = merged_parts or []
    merged["alt_definitions"] = alt_definitions

    # Tag winner's global ID for anchor pass
    merged["ku_id"] = winner["_global_id"]

    return merged, winner["_global_id"]


# ── Main ───────────────────────────────────────────────────────────────────

def _dedup_and_write_edges(ku_type, kb_dirs, out_root, threshold, with_epistemic, intra_paper):
    """Load all CKU (or ECKU) from kb_dirs, dedup near-duplicates (intra+cross
    if intra_paper else cross-only), keep the richest survivor, and write the
    deduped set to out_root/<ku_type> with global ku_ids. Single source of
    truth for the edge layers, symmetric with the OKU merge."""
    edges = []
    for run_dir in kb_dirs:
        src_dir = run_dir / ku_type
        if not src_dir.exists():
            continue
        pid = _paper_id(run_dir)
        for f in sorted(src_dir.glob("*.yaml")):
            d = yaml.safe_load(f.read_text()) or {}
            if not d:
                continue
            d["_global_id"] = f"{pid}/{d.get('ku_id') or f.stem}"
            d["_run_dir"] = str(run_dir)
            edges.append(d)

    out_dir = out_root / ku_type
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(edges)
    if n == 0:
        print(f"  {ku_type}: 0 edges"); return

    def _txt(d):
        t = f"{d.get('cause','')} -> {d.get('relation_type','')} -> {d.get('effect','')}"
        if with_epistemic:
            t += f". confidence: {d.get('epistemic_relation','')}"
        if d.get("mechanism"):
            t += f". {d['mechanism']}"
        return t.strip()

    E = np.array([_embed(_txt(d)) for d in edges], dtype=np.float32)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    S = E @ E.T
    paper_of = [d["_run_dir"] for d in edges]
    uf = UnionFind(n)
    total_m = intra_m = 0
    for i, j in np.argwhere(np.triu(S, 1) >= threshold):
        i, j = int(i), int(j)
        same = paper_of[i] == paper_of[j]
        if same and not intra_paper:
            continue
        uf.union(i, j); total_m += 1
        if same:
            intra_m += 1

    comp = defaultdict(list)
    for i in range(n):
        comp[uf.find(i)].append(i)

    written = 0
    for idxs in comp.values():
        w = max(idxs, key=lambda i: len(edges[i].get("mechanism") or ""))
        winner = {k: v for k, v in edges[w].items() if k not in ("_global_id", "_run_dir")}
        winner["ku_id"] = edges[w]["_global_id"]
        fname = edges[w]["_global_id"].replace("/", "__") + ".yaml"
        (out_dir / fname).write_text(yaml.dump(winner, allow_unicode=True, sort_keys=False))
        written += 1
    print(f"  {ku_type}: {n} -> {written}  (merged pairs {total_m}, intra {intra_m})")


def run(threshold: float = DEFAULT_THRESHOLD, dry_run: bool = False,
        kb_dirs: list[Path] | None = None, out_root: Path | None = None,
        intra_paper: bool = False) -> None:
    kb_dirs  = kb_dirs  if kb_dirs  is not None else C8_KB_DIRS
    out_root = out_root if out_root is not None else OUT_ROOT
    scope = "intra+cross-paper" if intra_paper else "cross-paper only"
    print(f"OKU reconciliation ({scope}, threshold={threshold})")
    print(f"  out_root: {out_root}\n")

    # ── Load ──────────────────────────────────────────────────────────────
    all_okus = _load_all_okus(kb_dirs)
    print(f"Loaded {len(all_okus)} OKUs from {len(kb_dirs)} papers")

    # Skip NULL/empty definitions (produce degenerate embeddings)
    valid = [u for u in all_okus
             if (u.get("definition") or "").strip().upper() not in ("NULL", "")]
    skipped = len(all_okus) - len(valid)
    if skipped:
        print(f"  Skipped {skipped} OKUs with NULL/empty definition")
    all_okus = valid
    n = len(all_okus)

    # ── Embed ──────────────────────────────────────────────────────────────
    print(f"\nEmbedding {n} OKUs …")
    embeddings: list[np.ndarray] = []
    for i, u in enumerate(all_okus):
        text = f"{u.get('label', '')}. {u.get('definition', '')}".strip()
        embeddings.append(np.array(_embed(text), dtype=np.float32))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n}")
    print(f"  {n}/{n} — done\n")

    # ── Build similarity graph ─────────────────────────────────────────────
    print(f"Computing similarities ({n*(n-1)//2} pairs, {scope}) …")
    paper_of = [u["_run_dir"] for u in all_okus]
    uf = UnionFind(n)
    pair_count = 0
    merge_count = 0
    intra_merges = 0

    for i in range(n):
        for j in range(i + 1, n):
            same_paper = paper_of[i] == paper_of[j]
            if same_paper and not intra_paper:
                continue   # same paper — skip (cross-paper-only mode)
            pair_count += 1
            sim = _cosine(embeddings[i], embeddings[j])
            if sim >= threshold:
                uf.union(i, j)
                merge_count += 1
                if same_paper:
                    intra_merges += 1

    print(f"  Pairs evaluated:        {pair_count}")
    print(f"  Pairs above threshold:  {merge_count}  (intra-paper: {intra_merges})")

    # ── Connected components ───────────────────────────────────────────────
    components: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        components[uf.find(i)].append(i)

    singletons = sum(1 for idxs in components.values() if len(idxs) == 1)
    merged_groups = {k: v for k, v in components.items() if len(v) > 1}
    print(f"\n  Singleton OKUs (no merge):  {singletons}")
    print(f"  Merge groups:               {len(merged_groups)}")
    total_absorbed = sum(len(v) - 1 for v in merged_groups.values())
    print(f"  OKUs absorbed by merger:    {total_absorbed}")
    print(f"  Final OKU count:            {singletons + len(merged_groups)}")

    if dry_run:
        print("\n[dry-run] No files written.")
        # Show top 10 merge groups
        sorted_groups = sorted(merged_groups.values(), key=len, reverse=True)[:10]
        print("\nTop merge groups:")
        for grp in sorted_groups:
            labels = [all_okus[i].get("label", "?") for i in grp]
            print(f"  ({len(grp)}) {' | '.join(labels)}")
        return

    # ── Write output ───────────────────────────────────────────────────────
    # Clear stale files first: OKUs are written with sequential names
    # (OKU-0001..N), so a smaller run would otherwise leave orphans from a
    # previous larger run, silently re-inflating the KB.
    out_oku_dir = out_root / "OKU"
    if out_oku_dir.exists():
        shutil.rmtree(out_oku_dir)
    out_oku_dir.mkdir(parents=True, exist_ok=True)

    file_idx = 1
    written_ids: dict[str, str] = {}   # global_id → output filename

    for root_idx, idxs in components.items():
        units = [all_okus[i] for i in idxs]
        merged, winner_global_id = _merge_group(units)

        fname = f"OKU-{file_idx:04d}.yaml"
        (out_oku_dir / fname).write_text(
            yaml.dump(merged, allow_unicode=True, sort_keys=False)
        )
        written_ids[winner_global_id] = fname
        file_idx += 1

    print(f"\nWrote {file_idx - 1} merged OKUs → {out_oku_dir}")

    # ── Deduplicate CKU and ECKU edge layers → single source (C8_merged) ────
    # All layers deduped here, before anchoring. ECKU text includes the
    # epistemic_relation so different stances on the same cause->effect
    # (establishes vs contests) are NOT merged.
    print("\nDeduplicating edge layers ...")
    _dedup_and_write_edges("CKU",  kb_dirs, out_root, threshold, False, intra_paper)
    _dedup_and_write_edges("ECKU", kb_dirs, out_root, threshold, True,  intra_paper)

    # ── Write metadata ─────────────────────────────────────────────────────
    meta = {
        "label": "cross-paper reconciled KB",
        "threshold": threshold,
        "source_dirs": [str(d) for d in kb_dirs],
        "stats": {
            "input_okus": n,
            "merge_groups": len(merged_groups),
            "singletons": singletons,
            "output_okus": file_idx - 1,
            "okus_absorbed": total_absorbed,
        },
    }
    (out_root / "run_metadata.yaml").write_text(
        yaml.dump(meta, allow_unicode=True, sort_keys=False)
    )
    print(f"\nMetadata written → {out_root / 'run_metadata.yaml'}")


def _discover_kb_dirs(corpus_root: Path, label: str) -> list[Path]:
    """Find every run dir matching *_<label> under corpus_root/<paper>/.
    Used by --corpus to reconcile a whole gastro/other corpus without hardcoding."""
    dirs = sorted(
        d for d in corpus_root.glob(f"*/*_{label}")
        if d.is_dir() and (d / "OKU").exists()
    )
    return dirs


def main():
    ap = argparse.ArgumentParser(description="Cross-paper OKU reconciliation.")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"Cosine similarity threshold (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report stats and top merge groups without writing files")
    ap.add_argument("--kb-dir", action="append", default=None,
                    help="Explicit KB run dir to include (repeatable). "
                         "Overrides the default C8 dirs.")
    ap.add_argument("--corpus", default=None,
                    help="Discover all run dirs matching --label under "
                         "KnowledgeBase/Papers (e.g. --corpus gastro).")
    ap.add_argument("--out", default=None,
                    help="Output root for the merged KB "
                         "(default KnowledgeBase/C8_merged).")
    ap.add_argument("--intra-paper", action="store_true", dest="intra_paper",
                    help="Also merge near-duplicate OKUs WITHIN a paper "
                         "(default: cross-paper only).")
    args = ap.parse_args()

    kb_dirs = None
    if args.kb_dir:
        kb_dirs = [Path(d) for d in args.kb_dir]
    elif args.corpus:
        kb_dirs = _discover_kb_dirs(KB_ROOT, args.corpus)
        if not kb_dirs:
            raise SystemExit(f"No '*_{args.corpus}' run dirs with OKU/ found under {KB_ROOT}")
        print(f"Discovered {len(kb_dirs)} '{args.corpus}' run dirs:")
        for d in kb_dirs:
            print(f"  {d}")

    out_root = Path(args.out) if args.out else None
    run(threshold=args.threshold, dry_run=args.dry_run,
        kb_dirs=kb_dirs, out_root=out_root, intra_paper=args.intra_paper)


if __name__ == "__main__":
    main()
