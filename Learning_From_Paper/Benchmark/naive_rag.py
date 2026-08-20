"""
Naive RAG baseline (Condition C1).

Pipeline:
  1. Chunk all corpus PDFs (paragraph strategy, same as extraction).
  2. Embed chunks with nomic-embed-text via Ollama.
  3. For each query, embed the query text and retrieve top-K chunks by cosine similarity.
  4. Return ranked chunk list with scores.

Usage:
  python Benchmark/naive_rag.py --build                    # chunk + embed corpus → saves index
  python Benchmark/naive_rag.py --query "What is episodic memory?"
  python Benchmark/naive_rag.py --query "..." --top-k 5
  python Benchmark/naive_rag.py --check-relevance          # score all queries.yaml queries
  python Benchmark/naive_rag.py --check-relevance --threshold 0.55
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
CORPUS_DIR  = ROOT / "Corpus"
INDEX_PATH          = Path(__file__).parent / "rag_index.json"
QUERIES_PATH        = Path(__file__).parent / "queries.yaml"
RELEVANCE_THRESHOLD = 0.60   # queries with max_corpus_sim below this are off-corpus
EMBED_MODEL         = "nomic-embed-text"


# ── Chunker (reuse project chunker) ───────────────────────────────────────
def _chunk_corpus() -> list[dict]:
    """Return list of {text, source, page, section, chunk_id}."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.chunker import chunk_pdf

    chunks = []
    pdfs = sorted(CORPUS_DIR.glob("*.pdf"))
    print(f"  Found {len(pdfs)} PDFs in corpus.")
    for pdf in pdfs:
        print(f"  Chunking {pdf.name} …", end="", flush=True)
        paper_chunks = chunk_pdf(pdf, strategy="paragraph")
        for c in paper_chunks:
            chunks.append({
                "chunk_id": f"{pdf.stem}::{c.section}::p{c.page}::{len(chunks)}",
                "text":     c.text,
                "source":   pdf.name,
                "section":  c.section,
                "page":     c.page,
            })
        print(f" {len(paper_chunks)} chunks")
    return chunks


# ── Embedding ──────────────────────────────────────────────────────────────
def _embed(texts: list[str]) -> np.ndarray:
    """Embed a list of texts using nomic-embed-text. Returns (N, D) array."""
    import ollama
    vectors = []
    for text in texts:
        resp = ollama.embed(model=EMBED_MODEL, input=text)
        vectors.append(resp["embeddings"][0])
    return np.array(vectors, dtype=np.float32)


def _embed_single(text: str) -> np.ndarray:
    import ollama
    resp = ollama.embed(model=EMBED_MODEL, input=text)
    return np.array(resp["embeddings"][0], dtype=np.float32)


# ── Cosine similarity ──────────────────────────────────────────────────────
def _cosine(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Return cosine similarity of query_vec against each row in matrix."""
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    m_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return (m_norm @ q_norm).astype(float)


# ── Build index ────────────────────────────────────────────────────────────
def build_index() -> None:
    print("\n── Naive RAG: building index ────────────────────────")
    chunks = _chunk_corpus()
    print(f"  Total chunks: {len(chunks)}")

    print(f"  Embedding {len(chunks)} chunks with {EMBED_MODEL} …")
    texts = [c["text"] for c in chunks]
    t0 = time.time()
    vectors = _embed(texts)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s  shape={vectors.shape}")

    index = {
        "chunks":  chunks,
        "vectors": vectors.tolist(),
        "model":   EMBED_MODEL,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2))
    print(f"  Index saved → {INDEX_PATH}")


# ── Query ──────────────────────────────────────────────────────────────────
def query_rag(query_text: str, top_k: int = 5) -> tuple[list[dict], float]:
    """
    Returns (results, max_corpus_sim).

    results: top-K chunks as list of {rank, score, chunk_id, source, section, page, text}
    max_corpus_sim: highest cosine similarity across ALL chunks — used as a corpus
                    relevance signal. If below RELEVANCE_THRESHOLD the query is
                    likely off-corpus and should be excluded from MRR analysis.
    """
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"Index not found at {INDEX_PATH}. Run --build first.")

    index = json.loads(INDEX_PATH.read_text())
    chunks  = index["chunks"]
    matrix  = np.array(index["vectors"], dtype=np.float32)

    q_vec  = _embed_single(query_text)
    scores = _cosine(q_vec, matrix)
    max_corpus_sim = float(scores.max())
    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_idx, 1):
        c = chunks[idx]
        results.append({
            "rank":     rank,
            "score":    float(scores[idx]),
            "chunk_id": c["chunk_id"],
            "source":   c["source"],
            "section":  c["section"],
            "page":     c["page"],
            "text":     c["text"],
        })
    return results, max_corpus_sim


# ── Corpus relevance check ─────────────────────────────────────────────────
def check_relevance(threshold: float = RELEVANCE_THRESHOLD) -> None:
    """
    For every query in queries.yaml, compute max_corpus_sim and flag queries
    that fall below the threshold as off-corpus.

    Writes max_corpus_sim and corpus_relevant back into queries.yaml so the
    benchmark runner can filter automatically.
    """
    import yaml

    if not QUERIES_PATH.exists():
        raise FileNotFoundError(f"queries.yaml not found at {QUERIES_PATH}")

    raw = yaml.safe_load(QUERIES_PATH.read_text())
    queries = raw.get("queries", [])

    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"Index not found at {INDEX_PATH}. Run --build first.")

    index  = json.loads(INDEX_PATH.read_text())
    matrix = np.array(index["vectors"], dtype=np.float32)

    print(f"\n── Corpus relevance check  (threshold={threshold}) ─────────────────")
    print(f"  {'ID':<6}  {'Type':<8}  {'MaxSim':>7}  {'Pass?':<6}  Query")
    print(f"  {'──':<6}  {'────':<8}  {'──────':>7}  {'─────':<6}  ─────")

    pass_count = 0
    for q in queries:
        qid   = q["id"]
        qtype = q.get("type", "?")
        text  = q["text"]

        t0    = time.time()
        q_vec = _embed_single(text)
        scores = _cosine(q_vec, matrix)
        max_sim = float(scores.max())
        elapsed = time.time() - t0

        relevant = max_sim >= threshold
        if relevant:
            pass_count += 1

        flag = "✅ yes" if relevant else "❌ NO "
        print(f"  {qid:<6}  {qtype:<8}  {max_sim:>7.4f}  {flag}  {text[:60]}")

        q["max_corpus_sim"] = round(max_sim, 4)
        q["corpus_relevant"] = relevant

    print(f"\n  Result: {pass_count}/{len(queries)} queries pass (max_sim ≥ {threshold})")
    if pass_count < len(queries):
        failed = [q["id"] for q in queries if not q.get("corpus_relevant")]
        print(f"  Off-corpus queries: {', '.join(failed)}")
    print(f"  These fields written to queries.yaml: max_corpus_sim, corpus_relevant")

    with open(QUERIES_PATH, "w", encoding="utf-8") as f:
        f.write("# ══════════════════════════════════════════════════════════════════════════════\n")
        f.write("# Benchmark query set — 40 typed queries\n")
        f.write("# ══════════════════════════════════════════════════════════════════════════════\n")
        f.write("#\n")
        f.write("# max_corpus_sim : highest cosine sim between query and any RAG chunk\n")
        f.write("# corpus_relevant: true if max_corpus_sim >= threshold used at check time\n")
        f.write("# gold_* fields  : confirmed correct KU IDs for MRR scoring\n")
        f.write("# ══════════════════════════════════════════════════════════════════════════════\n\n")
        yaml.dump({"queries": queries}, f, allow_unicode=True, sort_keys=False, default_flow_style=False)


# ── MRR helper ─────────────────────────────────────────────────────────────
def compute_mrr(results: list[dict], gold_chunk_ids: list[str]) -> float:
    """
    Mean Reciprocal Rank: 1/rank of first relevant result.
    gold_chunk_ids: list of chunk_ids considered relevant.
    """
    gold_set = set(gold_chunk_ids)
    for r in results:
        if r["chunk_id"] in gold_set:
            return 1.0 / r["rank"]
    return 0.0


# ── CLI ────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Naive RAG baseline (C1)")
    parser.add_argument("--build", action="store_true",
                        help="Build the chunk+embedding index from corpus PDFs")
    parser.add_argument("--query", type=str, metavar="TEXT",
                        help="Query text to retrieve against the index")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--check-relevance", action="store_true",
                        help="Score all queries in queries.yaml for corpus relevance")
    parser.add_argument("--threshold", type=float, default=RELEVANCE_THRESHOLD,
                        help=f"Corpus relevance threshold (default: {RELEVANCE_THRESHOLD})")
    args = parser.parse_args()

    if args.build:
        build_index()
    elif args.check_relevance:
        check_relevance(threshold=args.threshold)
    elif args.query:
        t0 = time.time()
        results, max_sim = query_rag(args.query, top_k=args.top_k)
        elapsed = time.time() - t0
        relevant = max_sim >= args.threshold
        print(f"\nQuery : {args.query}")
        print(f"max_corpus_sim: {max_sim:.4f}  {'✅ corpus-relevant' if relevant else f'❌ off-corpus (below {args.threshold})'}")
        print(f"Top-{args.top_k} results  ({elapsed:.2f}s):\n")
        for r in results:
            print(f"  [{r['rank']}] {r['score']:.4f}  {r['source']} / {r['section']} p.{r['page']}")
            print(f"       {r['text'][:120].strip()} …\n")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
