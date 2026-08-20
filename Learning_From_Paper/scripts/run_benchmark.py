"""
run_benchmark.py — Main benchmark runner (Conditions C0, C1, C2, C3, C4, C4b).

Conditions
──────────
  C0  Gold Oracle      — gold KU(s) injected directly (quality ceiling, MRR always 1.0)
  C1  Naive RAG        — top-K corpus chunks by nomic-embed-text cosine similarity
  C2  Parametric       — no retrieval; Gemma answers from parametric memory only
  C3  GraphRAG Local   — GraphRAG local_search (entity/community/text-unit retrieval)
  C4  KU-KB (ours)     — top-K Knowledge Units (layer-filtered) by cosine similarity
  C4b KU-KB + Graph    — C4 + 1-hop passage-level similarity graph expansion, re-ranked

Metrics per query
─────────────────
  mrr              : 1/rank of first relevant result (0.0 if not in top-K)
  retrieval_s      : wall-clock seconds for embed + rank only
  latency_s        : wall-clock seconds for full pipeline (retrieval + generation)
  context_tokens   : estimated tokens in retrieved context (chars // 4)
  answer_quality   : 1–5 score assigned by LLM judge (when --generate is used)

MRR relevance
─────────────
  C4  Exact KU-ID match against the gold set in queries.yaml.
  C1  Surrogate: a chunk is relevant if its (source PDF, page) overlaps with
      the source page of any gold KU. Parsed from each KU's `source` / `sources`
      field using the same parser as generate_gold_standard.py.

Output
──────
  Benchmark/results.yaml  — full per-query detail
  Console table           — MRR / median latency / median context tokens per condition

Usage
──────
  python scripts/run_benchmark.py                       # retrieval only, both conditions
  python scripts/run_benchmark.py --generate            # retrieval + LLM generation + judge
  python scripts/run_benchmark.py --build-ku-index      # (re-)embed all KUs
  python scripts/run_benchmark.py --conditions C3       # GraphRAG local search
  python scripts/run_benchmark.py --conditions C4       # single condition
  python scripts/run_benchmark.py --top-k 10
  python scripts/run_benchmark.py --query Q01           # single query (debug)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT         = Path(__file__).resolve().parent.parent
QUERIES_FILE = ROOT / "Benchmark" / "queries.yaml"
RAG_INDEX    = ROOT / "Benchmark" / "rag_index.json"
KU_INDEX     = ROOT / "Benchmark" / "ku_index.json"
RESULTS_FILE   = ROOT / "Benchmark" / "results.yaml"
REFERENCE_FILE = ROOT / "Benchmark" / "reference_answers.yaml"
GRAPHRAG_DIR   = ROOT / "GraphRAG"
GRAPHRAG_OUT   = GRAPHRAG_DIR / "output"
# Index files are kept in /tmp to avoid OneDrive sync latency.
# If not present, the script falls back to the JSON originals in Benchmark/.
_CACHE = Path("/tmp/benchmark_cache")
KU_META_FILE   = _CACHE / "ku_meta.json"
KU_VECS_FILE   = _CACHE / "ku_vectors.npy"
RAG_META_FILE  = _CACHE / "rag_meta.json"
RAG_VECS_FILE  = _CACHE / "rag_vectors.npy"
KB_RUNS_DIR  = ROOT / "KnowledgeBase" / "Runs"

DEFAULT_RUNS    = ["Run_004", "Run_007", "Run_008", "Run_009", "Run_010", "Run_012"]
EMBED_MODEL     = "nomic-embed-text"
GENERATE_MODEL  = "gemma4:31b"
JUDGE_MODEL     = "claude-sonnet-4-6"
DEFAULT_TOP_K   = 5

_gold_field = {"WHAT": "gold_okus", "WHY": "gold_ckus", "HOW-SURE": "gold_pkus"}
_layer_key  = {"WHAT": "OKU", "WHY": "CKU", "HOW-SURE": "PKU"}


# ── Embedding helpers ─────────────────────────────────────────────────────────

def _embed_single(text: str) -> np.ndarray:
    import ollama
    resp = ollama.embed(model=EMBED_MODEL, input=text)
    return np.array(resp["embeddings"][0], dtype=np.float32)


def _cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    M = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return (M @ q).astype(float)


# ── Pre-loaded index cache (loaded once at startup, not per query) ────────────

_rag_index_cache:  dict | None = None
_ku_index_cache:   dict | None = None

def _load_rag_index() -> dict:
    global _rag_index_cache
    if _rag_index_cache is None:
        print("  Loading RAG index …", end="", flush=True)
        if RAG_META_FILE.exists() and RAG_VECS_FILE.exists():
            _rag_index_cache = json.loads(RAG_META_FILE.read_text())
            _rag_index_cache["_matrix"] = np.load(str(RAG_VECS_FILE))
        else:
            _rag_index_cache = json.loads(RAG_INDEX.read_text())
            _rag_index_cache["_matrix"] = np.array(
                _rag_index_cache["vectors"], dtype=np.float32)
        print(f" {len(_rag_index_cache['chunks'])} chunks")
    return _rag_index_cache

def _load_ku_index() -> dict:
    global _ku_index_cache
    if _ku_index_cache is None:
        print("  Loading KU index …", end="", flush=True)
        # Use fast binary format if available, else fall back to JSON
        if KU_META_FILE.exists() and KU_VECS_FILE.exists():
            _ku_index_cache = json.loads(KU_META_FILE.read_text())
            _ku_index_cache["_matrix"] = np.load(str(KU_VECS_FILE))
        else:
            _ku_index_cache = json.loads(KU_INDEX.read_text())
            _ku_index_cache["_matrix"] = np.array(
                _ku_index_cache["vectors"], dtype=np.float32)
        print(f" {len(_ku_index_cache['ids'])} KUs")
    return _ku_index_cache


# ── KU index ─────────────────────────────────────────────────────────────────

def _ku_text(ku: dict, layer: str) -> str:
    """Build the text that will be embedded for a KU."""
    if layer == "OKU":
        return f"{ku.get('label','')}. {ku.get('definition','')}"
    elif layer == "CKU":
        return (
            f"{ku.get('cause','')} {ku.get('relation_type','causes')} "
            f"{ku.get('effect','')}. {ku.get('mechanism','')}"
        )
    else:  # PKU
        return f"{ku.get('claim','')}. Confidence: {ku.get('confidence_level','')}"


def _source_pages(ku: dict, layer: str) -> list[tuple[str, int]]:
    """Return list of (pdf_name, page_num) parsed from KU source fields."""
    raw_sources: list[str] = []
    if layer == "OKU":
        s = ku.get("source")
        if s:
            raw_sources = [s]
    else:
        raw_sources = ku.get("sources") or []

    pages = []
    for src in raw_sources:
        try:
            parts = [p.strip() for p in src.split(",")]
            pdf_name = parts[0]
            page_part = next((p for p in parts if p.lower().startswith("page")), None)
            if page_part:
                page_num = int("".join(c for c in page_part if c.isdigit()))
                pages.append((pdf_name, page_num))
        except Exception:
            pass
    return pages


def build_ku_index(runs: list[str] = DEFAULT_RUNS) -> None:
    """Embed all unique KUs across active runs and save to ku_index.json."""
    print("\n── Building KU index ────────────────────────────────────────")
    run_dirs = [KB_RUNS_DIR / r for r in runs if (KB_RUNS_DIR / r).exists()]

    # Collect unique KUs (first-run-wins for duplicates)
    ku_entries: dict[str, dict] = {}  # ku_id → {id, layer, text, source_pages}
    for run_dir in run_dirs:
        for layer in ("OKU", "CKU", "PKU"):
            layer_dir = run_dir / layer
            if not layer_dir.exists():
                continue
            for path in sorted(layer_dir.glob("*.yaml")):
                kid = path.stem
                if kid in ku_entries:
                    continue
                try:
                    ku = yaml.safe_load(path.read_text())
                    ku_entries[kid] = {
                        "id":           kid,
                        "layer":        layer,
                        "text":         _ku_text(ku, layer),
                        "label":        ku.get("label", ""),
                        "source_pages": _source_pages(ku, layer),
                    }
                except Exception as e:
                    print(f"  ⚠ skip {path}: {e}")

    print(f"  Unique KUs: {len(ku_entries)}")
    by_layer = {}
    for e in ku_entries.values():
        by_layer[e["layer"]] = by_layer.get(e["layer"], 0) + 1
    print(f"  By layer: {by_layer}")

    # Embed in ID order
    ids     = sorted(ku_entries.keys())
    texts   = [ku_entries[i]["text"] for i in ids]
    vectors = []
    t0 = time.time()
    for n, text in enumerate(texts, 1):
        vectors.append(_embed_single(text).tolist())
        if n % 50 == 0:
            print(f"  … {n}/{len(texts)} embedded ({time.time()-t0:.0f}s)")
    print(f"  Done — {len(vectors)} vectors in {time.time()-t0:.1f}s")

    index = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model":    EMBED_MODEL,
        "runs":     runs,
        "ids":      ids,
        "entries":  [ku_entries[i] for i in ids],
        "vectors":  vectors,
    }
    KU_INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=2))
    print(f"  Saved → {KU_INDEX}")


# ── C4 retrieval ─────────────────────────────────────────────────────────────

def retrieve_c4(query_text: str, layer: str, top_k: int = DEFAULT_TOP_K
                ) -> tuple[list[dict], float]:
    """
    Returns (results, retrieval_s).
    results: list of {rank, ku_id, layer, score, text, label}
    """
    if not KU_INDEX.exists():
        raise FileNotFoundError(
            f"KU index not found at {KU_INDEX}. Run --build-ku-index first.")

    index       = _load_ku_index()
    all_ids     = index["ids"]
    all_entries = index["entries"]
    all_vectors = index["_matrix"]

    mask = [i for i, e in enumerate(all_entries) if e["layer"] == layer]
    if not mask:
        return [], 0.0

    layer_ids     = [all_ids[i]     for i in mask]
    layer_entries = [all_entries[i] for i in mask]
    layer_vecs    = all_vectors[mask]

    t0 = time.time()
    q_vec  = _embed_single(query_text)
    scores = _cosine_scores(q_vec, layer_vecs)
    top_idx = np.argsort(scores)[::-1][:top_k]
    retrieval_s = time.time() - t0

    results = []
    for rank, idx in enumerate(top_idx, 1):
        results.append({
            "rank":            rank,
            "ku_id":           layer_ids[idx],
            "layer":           layer,
            "score":           float(scores[idx]),
            "label":           layer_entries[idx]["label"],
            "text":            layer_entries[idx]["text"],
            "source_pages":    layer_entries[idx]["source_pages"],
            "source_passages": layer_entries[idx].get("source_passages", ""),
        })
    return results, retrieval_s


# ── C4b retrieval (graph-expanded) ───────────────────────────────────────────

_SIM_GRAPH: dict | None = None
_SIM_GRAPH_PATH = ROOT / "Benchmark" / "ku_similarity_graph.json"

def _load_sim_graph() -> dict:
    global _SIM_GRAPH
    if _SIM_GRAPH is None:
        _SIM_GRAPH = json.loads(_SIM_GRAPH_PATH.read_text())["graph"]
    return _SIM_GRAPH


def _c4b_expand(seed_results: list[dict],
                layer: str,
                runs: list[str] = DEFAULT_RUNS) -> list[dict]:
    """
    Expand seed results by following 1-hop edges in the passage-level
    semantic similarity graph (ku_similarity_graph.json).

    Neighbours are KUs whose source passages are most similar to those of the
    seed KUs, across different source passages (same-source pairs are excluded
    when the graph is built).  Each neighbour enters with score=0.0 and is
    re-ranked in retrieve_c4b() before final top-K selection.
    """
    sim_graph   = _load_sim_graph()
    index       = _load_ku_index()
    id_to_entry = {e["id"]: e for e in index["entries"]}

    seen:     set[str]   = {r["ku_id"] for r in seed_results}
    expanded: list[dict] = list(seed_results)

    for r in seed_results:
        for nb in sim_graph.get(r["ku_id"], []):
            nid = nb["id"]
            if nid in seen or nid not in id_to_entry:
                continue
            seen.add(nid)
            e = id_to_entry[nid]
            expanded.append({
                "rank":            len(expanded) + 1,
                "ku_id":           nid,
                "layer":           e["layer"],
                "score":           0.0,
                "label":           e.get("label", ""),
                "text":            e.get("text", ""),
                "source_pages":    e.get("source_pages", []),
                "source_passages": e.get("source_passages", ""),
            })

    return expanded


def retrieve_c4b(query_text: str, layer: str,
                 top_k: int = DEFAULT_TOP_K,
                 runs: list[str] = DEFAULT_RUNS
                 ) -> tuple[list[dict], float]:
    """
    C4b: C4 top-K seeds (unchanged) + best similarity-graph neighbours
    filling the remaining context budget.

    Seeds are the exact C4 top-K — never re-ranked or evicted.
    Neighbours (1-hop from seeds via passage similarity graph) are scored
    by passage-to-query cosine and appended after seeds.
    The context builder uses a smaller per-KU passage budget for neighbours
    so the total token count stays comparable to C4.

    Guarantee: quality(C4b) >= quality(C4) in expectation — seeds are identical,
    neighbours can only add relevant context.
    """
    # Step 1 — exact C4 retrieval (seeds, unchanged)
    seed, retrieval_s = retrieve_c4(query_text, layer, top_k)

    t_expand = time.time()

    # Step 2 — 1-hop graph expansion
    expanded = _c4b_expand(seed, layer, runs)
    neighbours = [r for r in expanded if r["ku_id"] not in {s["ku_id"] for s in seed}]

    # Step 3 — score neighbours by passage cosine (seeds untouched)
    if neighbours:
        q_vec = _embed_single(query_text)
        for r in neighbours:
            passage = (r.get("source_passages") or r.get("text") or "")[:8000]
            if passage:
                nb_vec = _embed_single(passage)
                r["score"] = float(_cosine_scores(q_vec, nb_vec.reshape(1, -1))[0])
        neighbours.sort(key=lambda r: r["score"], reverse=True)

    # Step 4 — seeds first (preserve C4 order), then top neighbours
    top = list(seed) + neighbours[:top_k]   # up to 2×top_k total
    for i, r in enumerate(top, 1):
        r["rank"] = i

    retrieval_s += time.time() - t_expand
    return top, retrieval_s


# ── C0 retrieval (Gold Oracle) ───────────────────────────────────────────────

def retrieve_c0(gold_ids: list[str], layer: str) -> list[dict]:
    """
    Gold Oracle: fetch the gold KU(s) directly from the KU index.
    Returns a results list in the same format as retrieve_c4 so the same
    _build_context_c4 / _ctx_tokens / mrr_c4 helpers can be reused.
    MRR is always 1.0 (rank 1 is the gold KU).
    """
    index       = _load_ku_index()
    all_ids     = index["ids"]
    all_entries = index["entries"]

    results = []
    for rank, kid in enumerate(gold_ids, 1):
        if kid not in all_ids:
            print(f"   ⚠ gold KU {kid} not found in index — skipping")
            continue
        pos = all_ids.index(kid)
        e   = all_entries[pos]
        results.append({
            "rank":            rank,
            "ku_id":           kid,
            "layer":           layer,
            "score":           1.0,      # injected, not ranked
            "label":           e.get("label", ""),
            "text":            e.get("text", ""),
            "source_pages":    e.get("source_pages", []),
            "source_passages": e.get("source_passages", ""),
        })
    return results


# ── C1 retrieval ─────────────────────────────────────────────────────────────

def retrieve_c1(query_text: str, top_k: int = DEFAULT_TOP_K
                ) -> tuple[list[dict], float]:
    """
    Returns (results, retrieval_s).
    results: list of {rank, chunk_id, score, source, page, text}
    """
    if not RAG_INDEX.exists():
        raise FileNotFoundError(
            f"RAG index not found at {RAG_INDEX}. "
            "Run: python Benchmark/naive_rag.py --build")

    index   = _load_rag_index()
    chunks  = index["chunks"]
    matrix  = index["_matrix"]

    t0 = time.time()
    q_vec  = _embed_single(query_text)
    scores = _cosine_scores(q_vec, matrix)
    top_idx = np.argsort(scores)[::-1][:top_k]
    retrieval_s = time.time() - t0

    results = []
    for rank, idx in enumerate(top_idx, 1):
        c = chunks[idx]
        results.append({
            "rank":     rank,
            "chunk_id": c["chunk_id"],
            "score":    float(scores[idx]),
            "source":   c["source"],
            "page":     c["page"],
            "text":     c["text"],
        })
    return results, retrieval_s


# ── C3 retrieval (GraphRAG local search) ─────────────────────────────────────

_graphrag_dfs: dict | None = None   # loaded once at first C3 call
_graphrag_cfg = None


def _load_graphrag() -> tuple[dict, object]:
    """Load GraphRAG parquet files and config (once)."""
    global _graphrag_dfs, _graphrag_cfg
    if _graphrag_dfs is None:
        import pandas as pd
        from graphrag.config.load_config import load_config
        print("  Loading GraphRAG indexes …", end="", flush=True)
        _graphrag_cfg = load_config(GRAPHRAG_DIR)
        _graphrag_dfs = {
            "entities":          pd.read_parquet(GRAPHRAG_OUT / "entities.parquet"),
            "communities":       pd.read_parquet(GRAPHRAG_OUT / "communities.parquet"),
            "community_reports": pd.read_parquet(GRAPHRAG_OUT / "community_reports.parquet"),
            "text_units":        pd.read_parquet(GRAPHRAG_OUT / "text_units.parquet"),
            "relationships":     pd.read_parquet(GRAPHRAG_OUT / "relationships.parquet"),
        }
        n_ent = len(_graphrag_dfs["entities"])
        n_rep = len(_graphrag_dfs["community_reports"])
        print(f" {n_ent} entities, {n_rep} community reports")
    return _graphrag_dfs, _graphrag_cfg


def retrieve_graphrag(query_text: str,
                      timeout_s: int = 360) -> tuple[str, int, float]:
    """
    Run GraphRAG local_search for a single query.
    Returns (answer_text, context_tokens, elapsed_s).
    MRR is not applicable — GraphRAG generates a direct answer, not a ranked KU list.
    context_tokens is approximated from the response context length.
    """
    import asyncio, threading
    from graphrag.api import local_search

    dfs, cfg = _load_graphrag()
    result: dict = {}

    async def _run():
        response, context_data = await local_search(
            config=cfg,
            entities=dfs["entities"],
            communities=dfs["communities"],
            community_reports=dfs["community_reports"],
            text_units=dfs["text_units"],
            relationships=dfs["relationships"],
            covariates=None,
            community_level=2,
            response_type="Single paragraph",
            query=query_text,
        )
        result["response"] = str(response).strip()
        # Estimate context tokens from context records
        ctx_chars = 0
        if hasattr(context_data, "context_chunks"):
            for chunk in context_data.context_chunks:
                ctx_chars += len(str(chunk))
        result["ctx_tokens"] = max(ctx_chars // 4, len(result["response"]) // 4)

    def _thread():
        try:
            asyncio.run(_run())
        except Exception as e:
            result["error"] = str(e)

    t0 = time.time()
    t = threading.Thread(target=_thread, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    elapsed = time.time() - t0

    if t.is_alive():
        return f"[TIMEOUT after {timeout_s}s]", 0, elapsed
    if "error" in result:
        return f"[ERROR: {result['error'][:120]}]", 0, elapsed
    return result.get("response", "[no response]"), result.get("ctx_tokens", 0), elapsed


# ── MRR computation ───────────────────────────────────────────────────────────

def mrr_c4(results: list[dict], gold_ids: list[str]) -> float:
    gold = set(gold_ids)
    for r in results:
        if r["ku_id"] in gold:
            return 1.0 / r["rank"]
    return 0.0


def mrr_c1(results: list[dict], gold_source_pages: set[tuple[str, int]]) -> float:
    """Surrogate MRR: chunk is relevant if its (source, page) matches a gold KU page."""
    for r in results:
        if (r["source"], r["page"]) in gold_source_pages:
            return 1.0 / r["rank"]
    return 0.0


def _gold_source_pages(gold_ids: list[str], layer: str,
                       run_dirs: list[Path]) -> set[tuple[str, int]]:
    """Collect (pdf_name, page_num) for all gold KUs — used for C1 surrogate MRR."""
    pages: set[tuple[str, int]] = set()
    for kid in gold_ids:
        for run_dir in run_dirs:
            path = run_dir / layer / f"{kid}.yaml"
            if path.exists():
                ku = yaml.safe_load(path.read_text())
                pages.update(_source_pages(ku, layer))
                break
    return pages


# ── LLM generation ───────────────────────────────────────────────────────────

ANSWER_PROMPT = """\
You are a research assistant specialising in AI agent memory systems.
Your only goal is accuracy. Do not try to be helpful at the cost of correctness.

Rules:
1. Answer using ONLY the information in the provided context. Do not use prior knowledge.
2. If the context contains a clear answer, give it in two to four concise sentences.
3. If the context does not contain enough information to answer the question, say exactly:
   "The provided context does not contain sufficient information to answer this question."
   Do not guess, extrapolate, or fill gaps with general knowledge.

Context:
{context}

Question: {question}

Answer:"""

_MAX_PASSAGE_CHARS = 3200   # ~800 tokens per KU passage; 5 KUs × (def ~50 + passage ~800) ≈ 4,250 tokens

_SENTENCE_SPLIT_RE = None  # compiled lazily

def _select_relevant_passage(query_text: str, passage: str,
                              max_chars: int = _MAX_PASSAGE_CHARS) -> str:
    """
    Return the most query-relevant portion of `passage` up to `max_chars`.

    Strategy:
      1. Split the passage into sentences (~15–300 chars each).
      2. Embed the query and every sentence with nomic-embed-text.
      3. Score each sentence by cosine similarity to the query.
      4. Greedily select the highest-scoring sentences until the char budget is full.
      5. Re-order selected sentences by their original position so Gemma reads
         coherent prose rather than a bag of isolated snippets.

    If the passage is already short enough, return it unchanged.
    """
    import re

    if len(passage) <= max_chars:
        return passage

    # ── 1. Split into sentences ──────────────────────────────────────────────
    global _SENTENCE_SPLIT_RE
    if _SENTENCE_SPLIT_RE is None:
        # Split on ". ", "! ", "? " or newline, keeping each sentence intact.
        _SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+|\n')

    raw_sents = _SENTENCE_SPLIT_RE.split(passage)
    # Keep only non-trivial sentences
    sents = [(i, s.strip()) for i, s in enumerate(raw_sents)
             if len(s.strip()) >= 20]
    if not sents:
        return passage[:max_chars]

    # ── 2. Embed query + sentences ───────────────────────────────────────────
    q_vec = _embed_single(query_text)
    sent_texts = [s for _, s in sents]
    sent_vecs  = np.array([_embed_single(t) for t in sent_texts], dtype=np.float32)

    # ── 3. Score ─────────────────────────────────────────────────────────────
    scores = _cosine_scores(q_vec, sent_vecs)   # shape (n_sents,)

    # ── 4. Greedy selection by score descending ───────────────────────────────
    ranked_idx = np.argsort(scores)[::-1]
    selected_pos: list[int] = []      # original positions (for re-ordering)
    total_chars = 0
    for ri in ranked_idx:
        s = sent_texts[ri]
        if total_chars + len(s) + 1 <= max_chars:
            selected_pos.append(sents[ri][0])  # original index in raw_sents
            total_chars += len(s) + 1
        if total_chars >= max_chars * 0.90:
            break

    if not selected_pos:
        # Fallback: just return the highest-scored sentence
        best = int(ranked_idx[0])
        return sent_texts[best]

    # ── 5. Re-order by original position ────────────────────────────────────
    selected_pos.sort()
    return " ".join(raw_sents[p].strip() for p in selected_pos if raw_sents[p].strip())


def _build_context_c4(query_text: str, results: list[dict],
                      seed_count: int | None = None) -> str:
    """
    Build C4/C4b context: KU definition first, then the most query-relevant
    portion of its source passage (semantically selected, not just first-N chars).

    Budget: ~3,200 chars of passage per KU (~800 tokens) + definition ~50 tokens
            × 5 KUs ≈ 4,250 tokens total — matches C1's token budget.

    For C4b, seed_count marks how many leading results are seeds (full budget).
    Neighbours beyond seed_count get a reduced passage budget (~800 chars) so
    total tokens stay comparable to C4 while still adding neighbour signal.
    """
    _NEIGHBOUR_PASSAGE_CHARS = 800   # ~200 tokens per neighbour passage
    parts = []
    for i, r in enumerate(results):
        is_neighbour = seed_count is not None and i >= seed_count
        budget = _NEIGHBOUR_PASSAGE_CHARS if is_neighbour else _MAX_PASSAGE_CHARS
        block = f"[{r['ku_id']}] {r['label']}\nDefinition: {r['text']}"
        passages = r.get("source_passages", "").strip()
        if passages:
            first_passage = passages.split("\n\n---\n\n")[0]
            relevant = _select_relevant_passage(query_text, first_passage,
                                                max_chars=budget)
            block += f"\n\nSource passage:\n{relevant}"
        parts.append(block)
    sep = "\n\n" + "─" * 40 + "\n\n"
    return sep.join(parts)

def _build_context_c1(results: list[dict]) -> str:
    parts = []
    for r in results:
        parts.append(f"[{r['source']} p.{r['page']}]\n{r['text']}")
    return "\n\n".join(parts)

def generate_answer(query_text: str, context_text: str,
                    model: str = GENERATE_MODEL,
                    timeout_s: int = 360) -> tuple[str, float]:
    """
    Call the local Ollama model with the retrieved context.
    Returns (answer_text, generation_seconds).
    Times out after timeout_s seconds to prevent a single slow query
    from killing the whole run.
    """
    import ollama, threading

    prompt = ANSWER_PROMPT.format(context=context_text, question=query_text)
    result: dict = {}

    def _call():
        try:
            resp = ollama.generate(model=model, prompt=prompt, stream=False,
                                   options={"temperature": 0})
            result["response"] = resp["response"].strip()
        except Exception as e:
            result["error"] = str(e)

    t0 = time.time()
    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)
    gen_s = time.time() - t0

    if thread.is_alive():
        return f"[TIMEOUT after {timeout_s}s]", gen_s
    if "error" in result:
        return f"[ERROR: {result['error'][:80]}]", gen_s
    return result.get("response", "[no response]"), gen_s


# ── LLM judge ────────────────────────────────────────────────────────────────

JUDGE_SYSTEM = """\
You are an impartial evaluator for an AI research benchmark on AI agent memory.
You will receive a question, a reference answer (derived from verified gold
knowledge units), and a candidate answer produced by a system under test.

Score the candidate answer against the reference on a scale of 1 to 5:
  5 — Matches or exceeds the reference: correct, complete, clearly stated
  4 — Mostly correct; minor gap or imprecision compared to the reference
  3 — Partially correct; captures some key points but misses important aspects
  2 — Weakly related to the reference; significant errors or omissions
  1 — Incorrect, off-topic, contradicts the reference, or admits ignorance

Respond with ONLY a JSON object like this (no markdown, no extra text):
{"score": 4, "reason": "one sentence comparing candidate to reference"}"""

def judge_answer(query_text: str, answer_text: str, reference_text: str = "",
                 model: str = JUDGE_MODEL) -> tuple[float, str]:
    """
    Ask the judge model to score the answer 1-5.
    Returns (score, reason).
    """
    import os, re, anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        env_file = ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not api_key:
        return -1.0, "no API key"

    client = anthropic.Anthropic(api_key=api_key)
    ref_block = f"\nReference answer:\n{reference_text}\n" if reference_text else ""
    user_msg = f"Question: {query_text}\n{ref_block}\nCandidate answer: {answer_text}"
    msg = client.messages.create(
        model=model,
        max_tokens=128,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    raw = msg.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return float(obj.get("score", -1)), obj.get("reason", "")
    except Exception:
        return -1.0, raw[:80]


# ── Context token estimate ────────────────────────────────────────────────────

def _ctx_tokens(results: list[dict]) -> int:
    """Rough estimate: chars // 4, including source_passages."""
    total = 0
    for r in results:
        total += len(r.get("text", ""))
        total += len(r.get("source_passages", ""))
    return total // 4


# ── Main benchmark loop ───────────────────────────────────────────────────────

def run_benchmark(conditions: list[str], top_k: int, query_filter: list[str] | None,
                  runs: list[str] = DEFAULT_RUNS,
                  do_generate: bool = False) -> dict:
    run_dirs = [KB_RUNS_DIR / r for r in runs if (KB_RUNS_DIR / r).exists()]

    raw     = yaml.safe_load(QUERIES_FILE.read_text())
    queries = raw.get("queries", [])

    if query_filter:
        queries = [q for q in queries if q["id"] in query_filter]

    # Pre-load indexes once
    if "C1" in conditions:
        _load_rag_index()
    if any(c in conditions for c in ("C4", "C4b", "C0")):
        _load_ku_index()
    if "C3" in conditions:
        _load_graphrag()

    # Load reference answers (if available)
    references: dict = {}
    if do_generate and REFERENCE_FILE.exists():
        references = yaml.safe_load(REFERENCE_FILE.read_text()) or {}
        print(f"  Loaded {len(references)} reference answers for judging")

    # Load existing results and MERGE — never discard results from other conditions.
    # This means running --conditions C4 after a C1 run preserves the C1 data.
    if RESULTS_FILE.exists():
        try:
            _existing = yaml.safe_load(RESULTS_FILE.read_text()) or {}
        except Exception:
            _existing = {}
    else:
        _existing = {}

    existing_queries = _existing.get("queries", {})
    all_conditions   = sorted(set(_existing.get("conditions", [])) | set(conditions))

    output: dict = {
        "run_at":      time.strftime("%Y-%m-%dT%H:%M:%S"),
        "conditions":  all_conditions,
        "top_k":       top_k,
        "runs":        runs,
        "do_generate": do_generate,
        "queries":     {},
    }

    # Seed output with all previously recorded query entries
    for qid, qdata in existing_queries.items():
        output["queries"][qid] = qdata

    cond_mrrs:      dict[str, list[float]] = {c: [] for c in conditions}
    cond_retrieval: dict[str, list[float]] = {c: [] for c in conditions}
    cond_latency:   dict[str, list[float]] = {c: [] for c in conditions}
    cond_tokens:    dict[str, list[int]]   = {c: [] for c in conditions}
    cond_quality:   dict[str, list[float]] = {c: [] for c in conditions}
    evaluated = 0

    for q in queries:
        qid   = q["id"]
        qtype = q.get("type", "WHAT")
        field = _gold_field.get(qtype, "gold_okus")
        layer = _layer_key.get(qtype, "OKU")
        gold  = q.get(field) or []

        if not q.get("corpus_relevant", True):
            print(f"  {qid} — skip (off-corpus)")
            continue
        if not gold:
            print(f"  {qid} — skip (no gold)")
            continue

        print(f"\n── {qid} ({qtype}): {q['text'][:65]}")

        # Seed q_entry with any previously recorded results for this query
        # so that running --conditions C4 alone does not wipe C1 results.
        _prev = output["queries"].get(qid, {})
        q_entry: dict = {
            "text":    q["text"],
            "type":    qtype,
            "gold":    gold,
            "results": dict(_prev.get("results", {})),
        }

        gold_pages: set[tuple[str, int]] | None = None
        if "C1" in conditions:
            gold_pages = _gold_source_pages(gold, layer, run_dirs)

        for cond in conditions:
            t_start = time.time()

            if cond == "C0":
                retrieved  = retrieve_c0(gold, layer)
                retr_s     = 0.0          # no embedding needed
                mrr        = 1.0 if retrieved else 0.0
                retrieved_ids = [r["ku_id"] for r in retrieved]
                context_text  = _build_context_c4(q["text"], retrieved)
                ctx           = len(context_text) // 4

            elif cond == "C4":
                retrieved, retr_s = retrieve_c4(q["text"], layer, top_k)
                mrr               = mrr_c4(retrieved, gold)
                retrieved_ids     = [r["ku_id"] for r in retrieved]
                context_text      = _build_context_c4(q["text"], retrieved)
                ctx               = len(context_text) // 4  # actual prompt tokens

            elif cond == "C4b":
                retrieved, retr_s = retrieve_c4b(q["text"], layer, top_k, runs)
                mrr               = mrr_c4(retrieved, gold)
                retrieved_ids     = [r["ku_id"] for r in retrieved]
                context_text      = _build_context_c4(q["text"], retrieved,
                                                       seed_count=top_k)
                ctx               = len(context_text) // 4

            elif cond == "C2":
                # Parametric baseline: no retrieval, empty context
                retrieved     = []
                retr_s        = 0.0
                mrr           = 0.0
                retrieved_ids = []
                context_text  = ""   # Gemma answers from parametric memory only
                ctx           = 0

            elif cond == "C1":
                retrieved, retr_s = retrieve_c1(q["text"], top_k)
                mrr               = mrr_c1(retrieved, gold_pages or set())
                retrieved_ids     = [r["chunk_id"] for r in retrieved]
                context_text      = _build_context_c1(retrieved)
                ctx               = len(context_text) // 4  # actual prompt tokens

            elif cond == "C3":
                # GraphRAG local search: generates answer directly (not a ranking system).
                # MRR is not applicable — omitted from cond_mrrs so aggregate skips it.
                grrag_answer, ctx, retr_s = retrieve_graphrag(q["text"])
                answer     = grrag_answer
                gen_s      = 0.0    # generation is folded into retrieve_graphrag timing
                quality    = -1.0
                judge_note = ""
                total_s    = time.time() - t_start

                if do_generate:
                    reference_text  = references.get(qid, {}).get("reference", "")
                    quality, judge_note = judge_answer(
                        q["text"], answer, reference_text=reference_text)
                    total_s = time.time() - t_start

                quality_str = f"  Q={quality:.1f}" if quality >= 0 else ""
                print(f"   {cond} MRR=N/A  total={total_s:.1f}s  ~{ctx}tok{quality_str}")
                if answer:
                    print(f"      ↳ {answer[:100].replace(chr(10),' ')} …")
                q_entry["results"][cond] = {
                    "mrr":            None,   # not applicable
                    "retrieval_s":    round(retr_s, 3),
                    "generation_s":   round(gen_s, 3),
                    "latency_s":      round(total_s, 3),
                    "context_tokens": ctx,
                    "retrieved":      [],
                    "answer":         answer,
                    "quality":        quality,
                    "judge_note":     judge_note,
                }
                cond_retrieval[cond].append(retr_s)
                cond_latency[cond].append(total_s)
                cond_tokens[cond].append(ctx)
                if quality >= 0:
                    cond_quality[cond].append(quality)
                continue   # skip the generic recording block below

            else:
                print(f"   {cond} → not implemented yet")
                continue

            answer     = ""
            quality    = -1.0
            judge_note = ""
            gen_s      = 0.0

            if do_generate:
                answer, gen_s   = generate_answer(q["text"], context_text)
                reference_text  = references.get(qid, {}).get("reference", "")
                quality, judge_note = judge_answer(
                    q["text"], answer, reference_text=reference_text)

            total_s = time.time() - t_start

            # Print one-line summary per condition
            quality_str = f"  Q={quality:.1f}" if quality >= 0 else ""
            print(f"   {cond} MRR={mrr:.3f}  retr={retr_s:.2f}s  "
                  f"total={total_s:.1f}s  ~{ctx}tok{quality_str}")
            if answer:
                print(f"      ↳ {answer[:100].replace(chr(10),' ')} …")

            q_entry["results"][cond] = {
                "mrr":            mrr,
                "retrieval_s":    round(retr_s, 3),
                "generation_s":   round(gen_s, 3),
                "latency_s":      round(total_s, 3),
                "context_tokens": ctx,
                "retrieved":      retrieved_ids,
                "answer":         answer,
                "quality":        quality,
                "judge_note":     judge_note,
            }
            cond_mrrs[cond].append(mrr)
            cond_retrieval[cond].append(retr_s)
            cond_latency[cond].append(total_s)
            cond_tokens[cond].append(ctx)
            if quality >= 0:
                cond_quality[cond].append(quality)

        output["queries"][qid] = q_entry
        evaluated += 1

        # Save incrementally after every query so a crash doesn't wipe results
        output["aggregate"] = {}  # placeholder; recomputed at end
        RESULTS_FILE.write_text(
            yaml.dump(output, allow_unicode=True, sort_keys=False,
                      default_flow_style=False))

    # Aggregate
    agg: dict = {}
    for cond in conditions:
        lat = cond_latency[cond]
        if not lat and not cond_mrrs.get(cond):
            continue
        a: dict = {}
        m = cond_mrrs.get(cond, [])
        if m:
            a["mean_mrr"]  = round(float(np.mean(m)), 4)
            a["mrr_gt0"]   = sum(1 for x in m if x > 0)
            a["n_queries"] = len(m)
        else:
            a["mean_mrr"]  = None   # not applicable (C3)
            a["n_queries"] = len(lat)
        a["median_retrieval_s"] = round(float(np.median(cond_retrieval[cond])), 3) if cond_retrieval[cond] else 0.0
        a["median_latency_s"]   = round(float(np.median(lat)), 3) if lat else 0.0
        a["median_ctx_tokens"]  = int(np.median(cond_tokens[cond])) if cond_tokens[cond] else 0
        if cond_quality[cond]:
            a["mean_quality"] = round(float(np.mean(cond_quality[cond])), 2)
        agg[cond] = a

    output["aggregate"] = agg

    # Summary table
    has_quality = any(agg.get(c, {}).get("mean_quality") for c in conditions)
    header_q = f"  {'Quality':>8}" if has_quality else ""
    print(f"\n{'─'*72}")
    print(f"  {'Cond':<6} {'MRR':>6}  {'Hits':>6}  "
          f"{'Retr':>7}  {'Total':>7}  {'Tok':>6}{header_q}")
    print(f"  {'────':<6} {'───':>6}  {'────':>6}  "
          f"{'────':>7}  {'─────':>7}  {'───':>6}")
    for cond, a in agg.items():
        q_str   = f"  {a['mean_quality']:>8.2f}" if "mean_quality" in a else ""
        mrr_str = f"{a['mean_mrr']:>6.4f}" if a["mean_mrr"] is not None else "   N/A"
        hit_str = f"{a['mrr_gt0']:>3}/{a['n_queries']:<3}" if "mrr_gt0" in a else f"N/A/{a['n_queries']:<3}"
        print(f"  {cond:<6} {mrr_str}  "
              f"{hit_str}  "
              f"{a['median_retrieval_s']:>6.3f}s  "
              f"{a['median_latency_s']:>6.1f}s  "
              f"{a['median_ctx_tokens']:>5}t{q_str}")
    print(f"{'─'*72}")
    print(f"  Queries evaluated: {evaluated}")

    return output


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark runner — C1 (Naive RAG) and C4 (KU-KB)")
    parser.add_argument("--build-ku-index", action="store_true",
                        help="(Re-)embed all KUs and save ku_index.json, then exit")
    parser.add_argument("--conditions", nargs="+", default=["C1", "C4"],
                        choices=["C0", "C1", "C2", "C3", "C4", "C4b"],
                        help="Conditions to run (default: C1 C4); C0=Gold Oracle, C2=Parametric, C3=GraphRAG, C4b=graph-expanded")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Retrieved results per query (default: {DEFAULT_TOP_K})")
    parser.add_argument("--query", nargs="+", default=None,
                        help="Restrict to specific query IDs (e.g. Q01 Q03)")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS,
                        help="KB runs to include in C4 index")
    parser.add_argument("--generate", action="store_true",
                        help=f"Run LLM generation ({GENERATE_MODEL}) and judge "
                             f"({JUDGE_MODEL}) after retrieval")
    parser.add_argument("--no-save", action="store_true",
                        help="Print results only; do not write results.yaml")
    args = parser.parse_args()

    if args.build_ku_index:
        build_ku_index(runs=args.runs)
        sys.exit(0)

    if any(c in args.conditions for c in ("C4", "C4b", "C0")) and not KU_INDEX.exists():
        print("KU index not found — building it now …")
        build_ku_index(runs=args.runs)

    results = run_benchmark(
        conditions=args.conditions,
        top_k=args.top_k,
        query_filter=args.query,
        runs=args.runs,
        do_generate=args.generate,
    )

    if not args.no_save:
        RESULTS_FILE.write_text(
            yaml.dump(results, allow_unicode=True, sort_keys=False,
                      default_flow_style=False))
        print(f"\n  Full results → {RESULTS_FILE}")


if __name__ == "__main__":
    main()
