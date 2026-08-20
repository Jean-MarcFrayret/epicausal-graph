"""
suggest_gold_candidates.py

For each query in Benchmark/queries.yaml, embed the query text and find the
top-N most similar KUs from the active KB (Run_010), filtered by type:
  WHAT  → OKU
  WHY   → CKU
  HOW-SURE → PKU

Results are written back to queries.yaml as a `candidates` list under each query:

  candidates:
    - id: OKU-0042
      score: 0.87
      label: "Episodic Memory"
      preview: "A memory type that stores..."

Usage:
  python scripts/suggest_gold_candidates.py [--top-k 8] [--runs Run_004 Run_007 ...]
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import ollama
import yaml

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = ROOT / "Benchmark"
QUERIES_FILE = BENCHMARK_DIR / "queries.yaml"
KB_RUNS_DIR = ROOT / "KnowledgeBase" / "Runs"

EMBED_MODEL = "nomic-embed-text"
DEFAULT_RUNS = ["Run_004", "Run_007", "Run_008", "Run_009", "Run_010"]
DEFAULT_TOP_K = 8


# ── Embedding ──────────────────────────────────────────────────────────────

def embed(text: str) -> np.ndarray:
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(resp["embedding"], dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


# ── KU loaders ─────────────────────────────────────────────────────────────

def load_okus(run_dirs: list[Path]) -> list[dict]:
    units = []
    for run_dir in run_dirs:
        for f in sorted((run_dir / "OKU").glob("OKU-*.yaml")):
            d = yaml.safe_load(f.read_text())
            if d.get("validation_status", "ACCEPTED") == "FLAGGED":
                continue
            definition = d.get("definition") or ""
            if not definition.strip():
                continue
            text = f"{d['label']}. {definition}"
            units.append({
                "id": d["id"],
                "type": "OKU",
                "label": d["label"],
                "preview": definition[:120],
                "embed_text": text,
                "run": run_dir.name,
            })
    return units


def load_ckus(run_dirs: list[Path]) -> list[dict]:
    units = []
    for run_dir in run_dirs:
        for f in sorted((run_dir / "CKU").glob("CKU-*.yaml")):
            d = yaml.safe_load(f.read_text())
            if d.get("validation_status", "ACCEPTED") == "FLAGGED":
                continue
            cause = d.get("cause", "")
            effect = d.get("effect", "")
            mechanism = d.get("mechanism") or ""
            text = f"{cause} causes {effect}. {mechanism}"
            units.append({
                "id": d["id"],
                "type": "CKU",
                "label": f"{cause} → {effect}",
                "preview": text[:120],
                "embed_text": text,
                "run": run_dir.name,
            })
    return units


def load_pkus(run_dirs: list[Path]) -> list[dict]:
    units = []
    for run_dir in run_dirs:
        for f in sorted((run_dir / "PKU").glob("PKU-*.yaml")):
            d = yaml.safe_load(f.read_text())
            if d.get("validation_status", "ACCEPTED") == "FLAGGED":
                continue
            claim = d.get("claim", "")
            basis = d.get("confidence_basis") or ""
            text = f"{claim} {basis}"
            units.append({
                "id": d["id"],
                "type": "PKU",
                "label": d.get("subject", claim[:60]),
                "preview": claim[:120],
                "embed_text": text,
                "run": run_dir.name,
            })
    return units


# ── Keyword matching ───────────────────────────────────────────────────────

# Words too generic to use as keywords
_STOPWORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "in","of","to","for","and","or","but","with","on","at","by",
    "from","as","its","it","this","that","these","those","do","does",
    "what","why","how","when","where","who","which","does","have",
    "has","had","not","no","can","could","would","should","will",
    "agent","agents","ai","llm","llms","large","language","model","models",
    "memory","memories","context","contexts","system","systems",
}

def _keywords(query_text: str, min_len: int = 4) -> list[str]:
    """Extract significant lowercase words from query text."""
    import re
    words = re.findall(r"[a-zA-Z]+", query_text.lower())
    return [w for w in words if len(w) >= min_len and w not in _STOPWORDS]


def keyword_matches(query_text: str, pool: list[dict]) -> list[dict]:
    """
    Return KUs whose label contains at least one keyword from the query.
    Scored by fraction of keywords matched (0..1), tagged with match_type='keyword'.
    """
    kws = _keywords(query_text)
    if not kws:
        return []
    hits = []
    for ku in pool:
        label_lower = ku["label"].lower()
        matched = [kw for kw in kws if kw in label_lower]
        if matched:
            score = len(matched) / len(kws)
            hits.append((score, ku, matched))
    hits.sort(key=lambda x: -x[0])
    return hits


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Suggest gold KU candidates for benchmark queries")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Candidates per query")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="Which runs to include")
    args = parser.parse_args()

    run_dirs = []
    for name in args.runs:
        p = KB_RUNS_DIR / name
        if not p.exists():
            print(f"  Warning: run dir not found: {p}", file=sys.stderr)
        else:
            run_dirs.append(p)

    if not run_dirs:
        print("No valid run directories found.", file=sys.stderr)
        sys.exit(1)

    # Load all KUs by type
    print("Loading KUs...")
    okus = load_okus(run_dirs)
    ckus = load_ckus(run_dirs)
    pkus = load_pkus(run_dirs)
    print(f"  OKU: {len(okus)}  CKU: {len(ckus)}  PKU: {len(pkus)}")

    # Pre-embed all KUs
    print("Embedding KUs (this takes a minute)...")
    for pool in [okus, ckus, pkus]:
        for i, ku in enumerate(pool):
            print(f"  [{ku['type']}] {i+1}/{len(pool)} {ku['id']}", end="\r")
            ku["vec"] = embed(ku["embed_text"])
        print()

    # Load queries
    data = yaml.safe_load(QUERIES_FILE.read_text())
    queries = data["queries"]

    type_pool = {"WHAT": okus, "WHY": ckus, "HOW-SURE": pkus}

    print("\nScoring queries...")
    for q in queries:
        qtype = q["type"]
        pool = type_pool.get(qtype, [])
        if not pool:
            continue

        print(f"  {q['id']} ({qtype}): {q['text'][:60]}")
        q_vec = embed(q["text"])

        # Embedding-ranked top-k
        scored = []
        for ku in pool:
            s = cosine(q_vec, ku["vec"])
            scored.append((s, ku))
        scored.sort(key=lambda x: -x[0])

        candidates: list[dict] = []
        seen_ids: set[str] = set()

        for s, ku in scored[: args.top_k]:
            candidates.append({
                "id": ku["id"],
                "score": round(s, 4),
                "match_type": "embedding",
                "run": ku["run"],
                "label": ku["label"],
                "preview": ku["preview"],
            })
            seen_ids.add(ku["id"])

        # Keyword matches — inject any not already in the top-k
        kw_hits = keyword_matches(q["text"], pool)
        kw_added = 0
        for kw_score, ku, matched in kw_hits:
            if ku["id"] in seen_ids:
                continue
            candidates.append({
                "id": ku["id"],
                "score": round(kw_score, 4),
                "match_type": "keyword",
                "matched_keywords": matched,
                "run": ku["run"],
                "label": ku["label"],
                "preview": ku["preview"],
            })
            seen_ids.add(ku["id"])
            kw_added += 1

        if kw_added:
            print(f"    + {kw_added} keyword match(es) injected")

        q["candidates"] = candidates

    # Strip vec before writing
    for pool in [okus, ckus, pkus]:
        for ku in pool:
            ku.pop("vec", None)

    # Write back
    with open(QUERIES_FILE, "w") as f:
        f.write("# ══════════════════════════════════════════════════════════════════════════════\n")
        f.write("# Benchmark query set — 40 typed queries\n")
        f.write("# ══════════════════════════════════════════════════════════════════════════════\n")
        f.write("#\n")
        f.write("# For each query, fill in:\n")
        f.write("#   gold_okus  : list of OKU IDs that are correct/relevant answers (WHAT queries)\n")
        f.write("#   gold_ckus  : list of CKU IDs that are correct/relevant answers (WHY queries)\n")
        f.write("#   gold_pkus  : list of PKU IDs that are correct/relevant answers (HOW-SURE queries)\n")
        f.write("#   cross_paper: true if the query requires synthesising across multiple papers\n")
        f.write("#   notes      : optional annotation\n")
        f.write("#\n")
        f.write("# candidates  : auto-suggested by suggest_gold_candidates.py — review and\n")
        f.write("#               move IDs you agree with into the gold_* list above.\n")
        f.write("#\n")
        f.write("# Query types:\n")
        f.write("#   WHAT  → structural/definitional — routed to OKU layer\n")
        f.write("#   WHY   → causal — routed to CKU layer\n")
        f.write("#   HOW-SURE → epistemic/hedged — routed to PKU layer\n")
        f.write("# ══════════════════════════════════════════════════════════════════════════════\n\n")
        yaml.dump({"queries": queries}, f, allow_unicode=True, sort_keys=False, default_flow_style=False)

    print(f"\nDone. Updated {QUERIES_FILE}")
    print("Review candidates in queries.yaml — move agreed IDs into gold_okus/gold_ckus/gold_pkus.")


if __name__ == "__main__":
    main()
