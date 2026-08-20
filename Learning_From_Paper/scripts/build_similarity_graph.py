"""
build_similarity_graph.py — Build a passage-level semantic similarity graph over all KUs.

For each KU, embed its source_passages text (full page text from all sources,
including dedup-loser copies) using nomic-embed-text.  Then compute pairwise
cosine similarity and store the top-K nearest neighbours per KU as an undirected
"reminds-me-of" graph.

This graph is used by C4b to expand the candidate pool with semantically related
KUs that share passage-level content, bypassing the weak-definition retrieval limit.

Output
──────
  Benchmark/ku_similarity_graph.json
    {
      "built_at": "...",
      "model": "nomic-embed-text",
      "top_k": 5,
      "graph": {
        "OKU-0001": [
          {"id": "OKU-0042", "score": 0.91},
          ...
        ],
        ...
      }
    }

Usage
──────
  python scripts/build_similarity_graph.py            # build with default top-k=5
  python scripts/build_similarity_graph.py --top-k 3
  python scripts/build_similarity_graph.py --dry-run  # stats only, no write
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT       = Path(__file__).resolve().parent.parent
KU_INDEX   = ROOT / "Benchmark" / "ku_index.json"
GRAPH_FILE = ROOT / "Benchmark" / "ku_similarity_graph.json"
_CACHE     = Path("/tmp/benchmark_cache")
KU_META    = _CACHE / "ku_meta.json"

EMBED_MODEL   = "nomic-embed-text"
DEFAULT_TOP_K = 5
MAX_PASSAGE_CHARS = 8_000   # ~2,000 tokens — nomic context limit


def _embed(text: str) -> np.ndarray:
    import ollama
    resp = ollama.embed(model=EMBED_MODEL, input=text[:MAX_PASSAGE_CHARS])
    return np.array(resp["embeddings"][0], dtype=np.float32)


def _load_entries() -> list[dict]:
    """Load KU entries from cache (fast) or fall back to full JSON."""
    print("Loading KU index …", end="", flush=True)
    if KU_META.exists():
        entries = json.loads(KU_META.read_text())["entries"]
    else:
        entries = json.loads(KU_INDEX.read_text())["entries"]
    print(f" {len(entries)} KUs")
    return entries


def build_graph(top_k: int = DEFAULT_TOP_K, dry_run: bool = False) -> None:
    entries = _load_entries()
    n = len(entries)

    # ── Choose embedding text: passage > definition ───────────────────────────
    texts = []
    n_passage = 0
    n_fallback = 0
    for e in entries:
        passage = (e.get("source_passages") or "").strip()
        if passage:
            texts.append(passage[:MAX_PASSAGE_CHARS])
            n_passage += 1
        else:
            texts.append(e.get("text", ""))   # weak definition fallback
            n_fallback += 1

    print(f"  Embedding source: {n_passage} passage-based, {n_fallback} definition fallback")

    if dry_run:
        print("  [dry-run] Skipping embedding and graph computation.")
        return

    # ── Embed all KUs ─────────────────────────────────────────────────────────
    print(f"  Embedding {n} KUs with {EMBED_MODEL} …")
    t0 = time.time()
    vectors = np.zeros((n, 1), dtype=np.float32)   # placeholder, resized on first embed
    for i, text in enumerate(texts):
        v = _embed(text)
        if i == 0:
            vectors = np.zeros((n, len(v)), dtype=np.float32)
        vectors[i] = v
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (n - i - 1)
            print(f"  … {i+1}/{n} ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    embed_s = time.time() - t0
    print(f"  Done embedding in {embed_s:.1f}s")

    # ── Pairwise cosine similarity ────────────────────────────────────────────
    print("  Computing pairwise cosine similarity …", end="", flush=True)
    t1 = time.time()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10
    normed = vectors / norms
    sim_matrix = normed @ normed.T   # (n × n)
    print(f" done in {time.time()-t1:.1f}s")

    # ── Extract top-K neighbours per KU (excluding same-source pairs) ──────────
    # KUs sharing the same source passage get cosine≈1.0, which is provenance
    # (co-extracted from same page), not semantic relatedness across documents.
    print(f"  Extracting top-{top_k} neighbours per KU (excluding same-source) …", end="", flush=True)
    t2 = time.time()
    ids = [e["id"] for e in entries]
    passage_key = [
        (e.get("source_passages") or "").strip()[:200]   # first 200 chars as key
        for e in entries
    ]
    graph: dict[str, list[dict]] = {}

    # Build same-source mask matrix: True where i and j share a non-empty passage
    # Use integer group IDs for vectorized comparison
    key_to_gid: dict[str, int] = {}
    gids = np.zeros(n, dtype=np.int32)
    next_gid = 1
    for i, key in enumerate(passage_key):
        if key:
            if key not in key_to_gid:
                key_to_gid[key] = next_gid
                next_gid += 1
            gids[i] = key_to_gid[key]
        # gids[i] == 0 means no passage → never masked by source

    for i in range(n):
        row = sim_matrix[i].copy()
        row[i] = -1.0   # exclude self
        if gids[i] > 0:
            row[gids == gids[i]] = -1.0   # mask all same-source neighbours
        candidate_idx = np.where(row > 0)[0]
        if len(candidate_idx) == 0:
            graph[ids[i]] = []
            continue
        k = min(top_k, len(candidate_idx))
        top_idx = candidate_idx[np.argsort(row[candidate_idx])[::-1][:k]]
        graph[ids[i]] = [
            {"id": ids[j], "score": float(row[j])}
            for j in top_idx
        ]

    print(f" done in {time.time()-t2:.1f}s")

    # ── Stats ─────────────────────────────────────────────────────────────────
    all_scores = [nb["score"] for neighbours in graph.values() for nb in neighbours]
    print(f"\n  Graph stats:")
    print(f"    Nodes          : {n}")
    print(f"    Edges (top-{top_k})  : {sum(len(v) for v in graph.values())}")
    print(f"    Score mean     : {np.mean(all_scores):.3f}")
    print(f"    Score median   : {np.median(all_scores):.3f}")
    print(f"    Score min      : {np.min(all_scores):.3f}")
    print(f"    Score max      : {np.max(all_scores):.3f}")

    # Cross-layer edge breakdown
    layer_of = {e["id"]: e["layer"] for e in entries}
    cross = sum(
        1 for kid, nbs in graph.items()
        for nb in nbs if layer_of.get(nb["id"]) != layer_of.get(kid)
    )
    print(f"    Cross-layer edges: {cross} ({100*cross/max(1,sum(len(v) for v in graph.values())):.1f}%)")

    # ── Save ─────────────────────────────────────────────────────────────────
    output = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model":    EMBED_MODEL,
        "top_k":    top_k,
        "n_passage_embedded": n_passage,
        "n_fallback_embedded": n_fallback,
        "graph":    graph,
    }
    GRAPH_FILE.write_text(json.dumps(output, indent=2))
    size_kb = GRAPH_FILE.stat().st_size // 1024
    print(f"\n  Saved → {GRAPH_FILE}  ({size_kb} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build passage-level KU similarity graph")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Neighbours per KU (default: {DEFAULT_TOP_K})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Stats only — no embedding or file write")
    args = parser.parse_args()

    print(f"\n── Building KU similarity graph (top-k={args.top_k}) ────────────────")
    build_graph(top_k=args.top_k, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
