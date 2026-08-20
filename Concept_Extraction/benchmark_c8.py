"""
C8 Benchmark — Epistemic causal graph + hierarchical community reports.

Key differences from C6b/C7:
  * ECKUs replace PKUs and are FIRST-CLASS GRAPH EDGES (not a floating layer).
    They participate in Leiden clustering and appear inside community reports.
  * Graph edges for CKU/ECKU use the precomputed anchor links
    (cause_oku_id / effect_oku_id from run_anchor_pass.py) instead of on-the-fly
    string matching.
  * Community reports are epistemic-aware: ECKU edges carry relation_type +
    epistemic_relation, so the generator writes calibrated language
    ("evidence suggests…" vs "it is established that…").
  * Presupposition verification (C7) is dropped — it did not help.

Clustering (unchanged split approach):
  level-1: Leiden, then recursively split clusters > MAX_CLUSTER_SIZE,
           tiny clusters (< MIN_CLUSTER_SIZE) go to an "other" bin.
  level-2: collapse L1 clusters to super-nodes, run Leiden again, keep only
           super-clusters that merged >= 2 L1 clusters. By construction L2 < L1.

Usage:
  python benchmark_c8.py --build-index   # graph → clusters → reports → index
  python benchmark_c8.py --inspect       # print graph/cluster summary, no LLM
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import yaml

from src import telemetry

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT   = Path(__file__).parent
KB_ROOT   = PROJECT / "KnowledgeBase" / "Papers"
BENCH_DIR = PROJECT / "Benchmark"
BENCH_DIR.mkdir(exist_ok=True)

INDEX_PATH   = BENCH_DIR / "c8_index.json"
RESULTS_PATH = BENCH_DIR / "c8_results.yaml"

# Corpus-specific config (default = agent-memory / "c8"). configure_corpus()
# rebinds these for another corpus (e.g. "drone") so one codebase serves many.
MERGED_DIR = PROJECT / "KnowledgeBase" / "C8_merged"   # reconciled KB root
CORPUS_TAG = "c8"                                       # output-filename prefix

_LFP = Path(__file__).resolve().parent.parent / "Learning_From_Paper" / "Benchmark"
QUERIES_PATH   = _LFP / "queries.yaml"
REFERENCE_PATH = _LFP / "reference_answers.yaml"

# Canonical official query set (single source of truth). Non-official queries
# (e.g. Q17, dropped early with no C0–C4b baseline) are never scored.
OFFICIAL_MANIFEST = _LFP / "official_benchmark_queries.yaml"


def configure_corpus(name):
    """Retarget all corpus-specific paths. Default/None/'c8' = agent-memory.
    Keeps one codebase serving multiple corpora without hardcoded forks."""
    global MERGED_DIR, CORPUS_TAG, QUERIES_PATH, REFERENCE_PATH
    global OFFICIAL_MANIFEST, KB_DIRS, INDEX_PATH, RESULTS_PATH, JUDGE_SYSTEM
    if name in (None, "c8", "agent-memory"):
        return
    if name == "drone":
        MERGED_DIR     = PROJECT / "KnowledgeBase" / "drone_merged"
        CORPUS_TAG     = "drone"
        bench          = PROJECT / "Benchmark_drone"
        QUERIES_PATH   = bench / "queries.yaml"
        REFERENCE_PATH = bench / "reference_answers.yaml"
        OFFICIAL_MANIFEST = None    # no official subset — score every drone query
        KB_DIRS = [(p.parent.name, p.name)
                   for p in sorted((PROJECT / "KnowledgeBase" / "Papers").glob("*/*_drone"))
                   if (p / "OKU").exists()]
        INDEX_PATH   = BENCH_DIR / f"{CORPUS_TAG}_index.json"
        RESULTS_PATH = BENCH_DIR / f"{CORPUS_TAG}_results.yaml"
    elif name == "scm":
        MERGED_DIR     = PROJECT / "KnowledgeBase" / "scm_merged"
        CORPUS_TAG     = "scm"
        bench          = PROJECT / "Benchmark_scm"
        QUERIES_PATH   = bench / "queries.yaml"
        REFERENCE_PATH = bench / "reference_answers.yaml"
        OFFICIAL_MANIFEST = None    # no official subset — score every SCM query
        KB_DIRS = [(p.parent.name, p.name)
                   for p in sorted((PROJECT / "KnowledgeBase" / "Papers").glob("*/*_scm"))
                   if (p / "OKU").exists()]
        INDEX_PATH   = BENCH_DIR / f"{CORPUS_TAG}_index.json"
        RESULTS_PATH = BENCH_DIR / f"{CORPUS_TAG}_results.yaml"
    else:
        raise SystemExit(f"unknown --corpus '{name}' (expected 'c8', 'drone', or 'scm')")
    # Judge under the active corpus's domain, not the c8 default.
    JUDGE_SYSTEM = _JUDGE_SYSTEM_TEMPLATE.format(
        domain=JUDGE_DOMAIN.get(CORPUS_TAG, JUDGE_DOMAIN["c8"]))


def load_official_ids():
    if OFFICIAL_MANIFEST is None or not OFFICIAL_MANIFEST.exists():
        if OFFICIAL_MANIFEST is not None:
            print(f"  WARNING: official manifest not found at {OFFICIAL_MANIFEST}")
        return None
    m = yaml.safe_load(OFFICIAL_MANIFEST.read_text()).get("official_queries", {})
    ids = set()
    for grp in m.values():
        ids.update(grp)
    return ids

EMBED_MODEL     = "nomic-embed-text"
REPORT_MODEL    = "gemma4:31b"
GENERATOR_MODEL = "gemma4:31b"
JUDGE_MODEL     = "claude-sonnet-4-6"

MIN_CLUSTER_SIZE = 3
MAX_CLUSTER_SIZE = 25

# Retrieval
TOP_K_PER_POOL = 3
TOP_N_FINAL    = 10
CONSISTENCY_W  = 0.2

# Graph expansion (--graph-expand). After embedding retrieval, walk the
# reconciled graph from the strongest candidates and pull in structural
# neighbours (parent/child OKUs, causal-partner OKUs, and the CKU/ECKU
# mechanism edges) so they can compete in final scoring.
GRAPH_SEEDS  = 4      # expand from the N strongest base candidates
GRAPH_FANOUT = 4      # max neighbours pulled per seed
GRAPH_MAX    = 6      # cap on total neighbours added per query
GRAPH_BONUS  = 0.25   # structural-endorsement term: + GRAPH_BONUS * seed_score

# Pool weight table by query TYPE. C8: ECKU replaces PKU; EPISTEMIC leans on
# reports (epistemic register now baked in) + the ecku pool (raw confidence).
# "chunks" = the raw-text pool (C9 hybrid, --chunks). High for fact-style
# queries where raw text carries the specifics; lower for epistemic/field-level
# so the KU/synthesis structure still competes there.
POOL_WEIGHTS = {
    "DEFINITIONAL": {"reports": 0.3, "oku": 0.9, "cku": 0.3, "ecku": 0.2, "chunks": 0.9},
    "COMPARATIVE":  {"reports": 0.5, "oku": 0.7, "cku": 0.5, "ecku": 0.5, "chunks": 0.7},
    "MECHANISTIC":  {"reports": 0.7, "oku": 0.3, "cku": 0.9, "ecku": 0.5, "chunks": 0.5},
    "ENUMERATIVE":  {"reports": 0.5, "oku": 0.7, "cku": 0.4, "ecku": 0.3, "chunks": 0.9},
    "EPISTEMIC":    {"reports": 0.8, "oku": 0.2, "cku": 0.4, "ecku": 0.9, "chunks": 0.4},
    "FIELD-LEVEL":  {"reports": 0.9, "oku": 0.2, "cku": 0.5, "ecku": 0.6, "chunks": 0.4},
    "EXPLORATORY":  {"reports": 0.8, "oku": 0.5, "cku": 0.5, "ecku": 0.5, "chunks": 0.6},
    "RELATIONAL":   {"reports": 0.7, "oku": 0.8, "cku": 0.6, "ecku": 0.4, "chunks": 0.6},
}
DEFAULT_WEIGHTS = {"reports": 0.6, "oku": 0.5, "cku": 0.5, "ecku": 0.5, "chunks": 0.6}
# A2 ablation toggle: when True, plan_retrieval ignores per-query-type routing and
# uses DEFAULT_WEIGHTS for every query (set via --uniform-weights). Off by default.
UNIFORM_POOL_WEIGHTS = False
# A1 ablation toggle: when True, plan_retrieval zeros the ECKU pool weight. Off by default.
ECKU_OFF = False
# Reports-off ablation: when True, retrieve() skips the community/set-cover reports pool
# entirely (context = OKU/CKU/ECKU only). Off by default.
REPORTS_OFF = False

KB_DIRS = [
    ("2602.05665v1",          "sections_c8b_embedding"),
    ("Survey_of_Memory_SSRN", "incremental_c8b_embedding"),
    ("2505.00675v3",          "incremental_c8b_embedding"),
    ("2512.13564v2",          "incremental_c8b_embedding"),
    ("2602.19320v2",          "incremental_c8b_embedding"),
    ("2603.07670v1",          "incremental_c8b_embedding"),
    ("AI_Memory",             "incremental_c8b_embedding"),
]


# ── Embedding helpers ──────────────────────────────────────────────────────

OLLAMA_HOST = "http://localhost:11434"


def _check_ollama():
    """Abort early if Ollama is unreachable or the required models are missing."""
    import requests
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise SystemExit(
            f"\nERROR: Ollama is not reachable at {OLLAMA_HOST} ({e.__class__.__name__}).\n"
            f"Start it first:  ollama serve   (or launch the Ollama app)\n"
        )
    have = {m.get("name", "").split(":")[0] for m in r.json().get("models", [])}
    for needed in {EMBED_MODEL.split(":")[0], REPORT_MODEL.split(":")[0]}:
        if needed not in have:
            print(f"  WARNING: model '{needed}' not found in Ollama (have: {sorted(have)})")


def _embed(text: str) -> list[float]:
    # nomic-embed-text rejects inputs over its 2048-token physical batch with a
    # 500 ("input too large to process"). Almost all texts fit; only a few very
    # long grsyn reports don't. So try the full text first, then fall back to
    # progressively shorter prefixes (head = THEME/SUMMARY/top findings, which is
    # what matters for retrieval). This also retries genuinely transient 500s.
    import requests, time
    last = None
    for frac in (1.0, 0.5, 0.33, 0.25):
        t = text if frac >= 1.0 else text[:int(len(text) * frac)]
        try:
            r = requests.post(
                f"{OLLAMA_HOST}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": t},
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["embedding"]
        except requests.exceptions.RequestException as e:
            last = e
            time.sleep(2)
    raise RuntimeError(f"embedding failed after 4 attempts ({last})")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


# ── KU loading ─────────────────────────────────────────────────────────────

def _oku_label(d: dict) -> str:
    return d.get("label", "")


def _paper_id_of(base: Path) -> str:
    return base.parent.name


def load_all_kus():
    """Return (okus, ckus, eckus, oku_id_to_label).

    Each OKU dict gets an injected '_oku_id' = "<paper_id>/<ku_id>" so the graph
    builder can resolve anchor links (cause_oku_id/effect_oku_id) to node labels.
    """
    okus, ckus, eckus = [], [], []
    oku_id_to_label: dict[str, str] = {}
    seen: set[str] = set()
    for paper_id, run_dir in KB_DIRS:
        base = KB_ROOT / paper_id / run_dir
        for ku_type, target in [("OKU", okus), ("CKU", ckus), ("ECKU", eckus)]:
            type_dir = base / ku_type
            if not type_dir.exists():
                continue
            for f in sorted(type_dir.glob("*.yaml")):
                key = str(f.resolve())
                if key in seen:
                    continue
                seen.add(key)
                d = yaml.safe_load(f.read_text()) or {}
                kid = d.get("ku_id") or d.get("id") or f.stem
                d["_global_id"] = f"{paper_id}/{kid}"
                if ku_type == "OKU":
                    oid = d["_global_id"]
                    d["_oku_id"] = oid
                    lbl = _oku_label(d)
                    if lbl:
                        oku_id_to_label[oid] = lbl
                target.append(d)
    return okus, ckus, eckus, oku_id_to_label


# ── Graph construction ─────────────────────────────────────────────────────

def build_graph(okus, ckus, eckus, oku_id_to_label):
    """Build an undirected igraph from OKU nodes + IS-A/HAS-PART edges +
    CKU/ECKU causal edges resolved via anchor links.

    Returns (graph, node_labels).
    """
    import igraph as ig

    node_labels: list[str] = []
    label_to_idx: dict[str, int] = {}

    def _get_or_add(label: str) -> int:
        label = (label or "").strip()
        if not label:
            return -1
        if label not in label_to_idx:
            label_to_idx[label] = len(node_labels)
            node_labels.append(label)
        return label_to_idx[label]

    # OKU nodes
    for d in okus:
        lbl = _oku_label(d)
        if lbl:
            _get_or_add(lbl)

    edges: list[tuple[int, int]] = []
    edge_types: list[str] = []

    # OKU internal edges (IS-A / HAS-PART)
    for d in okus:
        src_lbl = _oku_label(d)
        if not src_lbl:
            continue
        src = label_to_idx.get(src_lbl, -1)
        for v in d.get("versions", [d]):
            parent = v.get("parent_concept", "")
            if parent:
                tgt = _get_or_add(str(parent))
                if src >= 0 and tgt >= 0 and src != tgt:
                    edges.append((src, tgt)); edge_types.append("is_a")
            for child in v.get("child_concepts", []) or []:
                tgt = _get_or_add(str(child))
                if src >= 0 and tgt >= 0 and src != tgt:
                    edges.append((src, tgt)); edge_types.append("has_child")
            for part in v.get("parts", []) or []:
                tgt = _get_or_add(str(part))
                if src >= 0 and tgt >= 0 and src != tgt:
                    edges.append((src, tgt)); edge_types.append("has_part")

    def _resolve(d: dict, role: str) -> str:
        """Resolve a cause/effect to a node label using anchor links, falling
        back to the raw phrase if unanchored."""
        strong = d.get(f"{role}_oku_id")
        cand   = d.get(f"possible_{role}_oku_id")
        if strong and strong in oku_id_to_label:
            return oku_id_to_label[strong]
        if cand and cand in oku_id_to_label:
            return oku_id_to_label[cand]
        return (d.get(role) or "").strip()

    # CKU causal edges
    for d in ckus:
        s = _get_or_add(_resolve(d, "cause"))
        t = _get_or_add(_resolve(d, "effect"))
        if s >= 0 and t >= 0 and s != t:
            edges.append((s, t)); edge_types.append("causal")

    # ECKU epistemic causal edges — the C8 addition
    for d in eckus:
        s = _get_or_add(_resolve(d, "cause"))
        t = _get_or_add(_resolve(d, "effect"))
        if s >= 0 and t >= 0 and s != t:
            edges.append((s, t)); edge_types.append("epistemic")

    g = ig.Graph(n=len(node_labels), edges=edges, directed=False)
    g.vs["label"] = node_labels
    g.es["rel_type"] = edge_types
    return g, node_labels


# ── Leiden clustering ──────────────────────────────────────────────────────

def run_leiden(g):
    import leidenalg
    return leidenalg.find_partition(
        g, leidenalg.ModularityVertexPartition, n_iterations=-1, seed=42
    )


def recursive_split(g, node_indices, node_labels, max_size, depth=0):
    if len(node_indices) <= max_size or depth > 8:
        return [[node_labels[v] for v in node_indices]]
    subg = g.induced_subgraph(node_indices)
    if subg.ecount() == 0:
        labels = [node_labels[v] for v in node_indices]
        return [labels[i:i + max_size] for i in range(0, len(labels), max_size)]
    out = []
    for sub_members in run_leiden(subg):
        orig = [node_indices[v] for v in sub_members]
        out.extend(recursive_split(g, orig, node_labels, max_size, depth + 1))
    return out


def cluster(g, node_labels):
    """Return (l1_clusters, l2_clusters) as lists of label-lists."""
    import igraph as ig

    partition1 = run_leiden(g)
    l1_clusters: list[list[str]] = []
    other: list[str] = []
    for members in partition1:
        if len(members) > MAX_CLUSTER_SIZE:
            for s in recursive_split(g, list(members), node_labels, MAX_CLUSTER_SIZE):
                (l1_clusters if len(s) >= MIN_CLUSTER_SIZE else other).extend(
                    [s] if len(s) >= MIN_CLUSTER_SIZE else s)
        elif len(members) >= MIN_CLUSTER_SIZE:
            l1_clusters.append([node_labels[v] for v in members])
        else:
            other.extend([node_labels[v] for v in members])
    if other:
        if len(other) > MAX_CLUSTER_SIZE:
            for i in range(0, len(other), MAX_CLUSTER_SIZE):
                chunk = other[i:i + MAX_CLUSTER_SIZE]
                if len(chunk) >= MIN_CLUSTER_SIZE:
                    l1_clusters.append(chunk)
        elif len(other) >= MIN_CLUSTER_SIZE:
            l1_clusters.append(other)

    # Level-2: collapse L1 → super-nodes, keep only merged (>=2 L1) super-clusters
    label_to_l1 = {lbl: cid for cid, mem in enumerate(l1_clusters) for lbl in mem}
    super_edges: set[tuple[int, int]] = set()
    for e in g.es:
        cs = label_to_l1.get(node_labels[e.source], -1)
        ct = label_to_l1.get(node_labels[e.target], -1)
        if cs >= 0 and ct >= 0 and cs != ct:
            super_edges.add((min(cs, ct), max(cs, ct)))
    sg = ig.Graph(n=len(l1_clusters), edges=list(super_edges), directed=False)
    l2_clusters: list[list[str]] = []
    for super_members in run_leiden(sg):
        if len(super_members) > 1:
            combined: list[str] = []
            for cid in super_members:
                combined.extend(l1_clusters[cid])
            l2_clusters.append(combined)
    return l1_clusters, l2_clusters


# ── Community report generation (epistemic-aware) ──────────────────────────

def _generate_report(level, cluster_id, member_labels, oku_map, ckus, eckus):
    import requests

    member_set = set(member_labels)

    oku_snip = []
    for lbl in member_labels[:30]:
        d = oku_map.get(lbl)
        if d:
            versions = d.get("versions", [d])
            defn = versions[0].get("definition", "") if versions else d.get("definition", "")
            if defn:
                oku_snip.append(f"- {lbl}: {defn[:200]}")

    cku_snip = []
    for d in ckus:
        if d.get("cause") in member_set or d.get("effect") in member_set:
            mech = d.get("mechanism", "")
            line = f"- {d.get('cause','')} → [{d.get('relation_type','')}] → {d.get('effect','')}"
            if mech:
                line += f" (mechanism: {str(mech)[:140]})"
            cku_snip.append(line)
            if len(cku_snip) >= 15:
                break

    ecku_snip = []
    for d in eckus:
        if d.get("cause") in member_set or d.get("effect") in member_set:
            line = (f"- {d.get('cause','')} → [{d.get('relation_type','')}] → "
                    f"{d.get('effect','')}  (confidence: {d.get('epistemic_relation','')})")
            ecku_snip.append(line)
            if len(ecku_snip) >= 15:
                break

    oku_block  = "\n".join(oku_snip)  or "(none)"
    cku_block  = "\n".join(cku_snip)  or "(none)"
    ecku_block = "\n".join(ecku_snip) or "(none)"

    prompt = f"""You are summarizing a knowledge cluster from a scientific literature KB on AI agent memory.

CLUSTER ({level}, id={cluster_id}) — {len(member_labels)} concepts:
Concepts: {", ".join(member_labels[:20])}{"..." if len(member_labels) > 20 else ""}

CONCEPT DEFINITIONS:
{oku_block}

ESTABLISHED CAUSAL RELATIONS:
{cku_block}

EPISTEMIC CAUSAL RELATIONS (hedged — respect the stated confidence level):
{ecku_block}

Write a concise community report (3–5 sentences) that:
1. Names the central theme of this cluster.
2. Describes the key structural and causal relationships.
3. Reflects the EPISTEMIC REGISTER of the evidence: use confident language
   ("it is established that…") for established relations, and calibrated language
   ("evidence suggests…", "it is proposed that…") for epistemic relations
   according to their confidence level (establishes > supports > suggests >
   speculates). Do NOT overstate hedged claims.

Write in clear prose. No bullet points. No headings."""

    t0 = time.time()
    r = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": REPORT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 2048},
            "stream": False,
        },
        timeout=300,
    )
    r.raise_for_status()
    _d = r.json()
    telemetry.log_call("chat", REPORT_MODEL, _d.get("prompt_eval_count", 0),
                       _d.get("eval_count", 0), time.time() - t0)
    return _d["message"]["content"].strip()


# ── Build index ────────────────────────────────────────────────────────────

def build_index(inspect_only: bool = False):
    if not inspect_only:
        _check_ollama()
    print("Loading KUs ...")
    okus, ckus, eckus, oku_id_to_label = load_all_kus()
    print(f"  {len(okus)} OKU, {len(ckus)} CKU, {len(eckus)} ECKU")

    print("Building epistemic causal graph ...")
    g, node_labels = build_graph(okus, ckus, eckus, oku_id_to_label)
    from collections import Counter
    etypes = Counter(g.es["rel_type"])
    print(f"  Graph: {g.vcount()} nodes, {g.ecount()} edges  {dict(etypes)}")

    print("Clustering (Leiden, split approach) ...")
    l1, l2 = cluster(g, node_labels)
    s1 = sorted((len(c) for c in l1), reverse=True)
    print(f"  Level-1: {len(l1)} clusters (max={s1[0]}, median={s1[len(s1)//2]}, min={s1[-1]})")
    print(f"  Level-2: {len(l2)} super-clusters  (guaranteed < L1: {len(l2) < len(l1)})")

    if inspect_only:
        print("\n(--inspect: skipping report generation)")
        return

    oku_map = {_oku_label(d): d for d in okus if _oku_label(d)}
    reports = []

    print(f"Generating {len(l1)} level-1 reports ...")
    for i, members in enumerate(l1):
        print(f"  L1-{i} ({len(members)}) ...", end=" ", flush=True)
        try:
            text = _generate_report("L1", i, members, oku_map, ckus, eckus)
            print("done")
        except Exception as e:
            text = f"[report generation failed: {e}]"; print(f"ERROR {e}")
        reports.append({"report_id": f"L1-{i}", "level": 1,
                        "n_concepts": len(members), "concepts": members, "text": text})

    print(f"Generating {len(l2)} level-2 reports ...")
    for i, members in enumerate(l2):
        print(f"  L2-{i} ({len(members)}) ...", end=" ", flush=True)
        try:
            text = _generate_report("L2", i, members, oku_map, ckus, eckus)
            print("done")
        except Exception as e:
            text = f"[report generation failed: {e}]"; print(f"ERROR {e}")
        reports.append({"report_id": f"L2-{i}", "level": 2,
                        "n_concepts": len(members), "concepts": members, "text": text})

    n_failed = sum(1 for r in reports if r["text"].startswith("[report"))
    if n_failed > 0.1 * len(reports):
        raise SystemExit(
            f"\nERROR: {n_failed}/{len(reports)} reports failed to generate. "
            f"Aborting WITHOUT saving the index (would be garbage). "
            f"Check Ollama and re-run.\n"
        )
    if n_failed:
        print(f"  WARNING: {n_failed} reports failed (under 10% threshold — proceeding)")

    print("Embedding community reports ...")
    for rep in reports:
        rep["embedding"] = _embed(rep["text"]) if not rep["text"].startswith("[report") else []

    INDEX_PATH.write_text(json.dumps({
        "reports": reports,
        "graph": {"nodes": g.vcount(), "edges": g.ecount(),
                  "edge_types": dict(etypes)},
        "counts": {"oku": len(okus), "cku": len(ckus), "ecku": len(eckus),
                   "l1": len(l1), "l2": len(l2)},
    }))
    print(f"\nSaved index → {INDEX_PATH}")


# ── Pool context/embed builders ────────────────────────────────────────────

# Post-submission change (07496dc): OKU properties flow into retrieval embed text
# and generator context. The REVIEWED C8d run predates this — default OFF so the
# camera-ready rerun reproduces the reviewed condition; OKU_PROPERTIES=1 enables
# it as an explicit ablation. See PROVENANCE.md.
_PROPS_ENABLED = os.environ.get("OKU_PROPERTIES", "0") == "1"


def _oku_properties(d):
    """Collect the OKU's properties (atomic facts like weight_range: 150-600 kg)
    from the flat dict and/or any versions."""
    props = dict(d.get("properties") or {})
    for v in d.get("versions", []) or []:
        for k, val in (v.get("properties") or {}).items():
            props.setdefault(k, val)
    return props


def _props_str(props):
    return "; ".join(f"{k}: {v}" for k, v in props.items() if v not in (None, "", []))


def _oku_embed_text(d):
    label = d.get("label", "")
    versions = d.get("versions", [d])
    defn = versions[-1].get("definition", "") or versions[0].get("definition", "") if versions else ""
    base = f"{label}: {defn}".strip() if defn else label
    # Fold properties into the embed text so fact-bearing OKUs (e.g. weight_range)
    # are retrievable for definitional/enumerative queries (fixes under-retrieval).
    pstr = _props_str(_oku_properties(d)) if _PROPS_ENABLED else ""
    return f"{base} [{pstr}]" if pstr else base


def _oku_context(d):
    label = d.get("label", "")
    defn = parent = ""
    parts, children = [], []
    for v in d.get("versions", [d]):
        if v.get("definition"):
            defn = v["definition"]
        if v.get("parent_concept"):
            parent = v["parent_concept"]
        parts    += [p for p in v.get("parts", []) or [] if p not in parts]
        children += [c for c in v.get("child_concepts", []) or [] if c not in children]
    props = _oku_properties(d) if _PROPS_ENABLED else {}
    lines = [f"[OKU] {label}"]
    if defn:     lines.append(f"  definition: {defn}")
    # Deliver atomic facts (weight_range, cost, range, …) to the generator
    # verbatim — the lossless path, vs hoping the synthesis preserves them.
    if props:    lines.append(f"  properties: {_props_str(props)}")
    if parent:   lines.append(f"  IS-A: {parent}")
    if children: lines.append(f"  children: {', '.join(children[:5])}")
    if parts:    lines.append(f"  parts: {', '.join(parts[:5])}")
    return "\n".join(lines)


def _cku_embed_text(d):
    t = f"{d.get('cause','')} → {d.get('effect','')}"
    if d.get("mechanism"):
        t += f". Mechanism: {d['mechanism']}"
    return t


def _cku_context(d):
    lines = [f"[CKU] {d.get('cause','')} —[{d.get('relation_type','causes')}]→ {d.get('effect','')}"]
    if d.get("mechanism"):  lines.append(f"  mechanism: {d['mechanism']}")
    if d.get("conditions"): lines.append(f"  conditions: {d['conditions']}")
    if d.get("direction_confidence"): lines.append(f"  direction confidence: {d['direction_confidence']}")
    return "\n".join(lines)


def _ecku_embed_text(d):
    t = f"{d.get('cause','')} → {d.get('effect','')}. confidence: {d.get('epistemic_relation','')}"
    if d.get("mechanism"):
        t += f". {d['mechanism']}"
    return t


def _ecku_context(d):
    # Confidence metadata kept verbatim — this is what EPISTEMIC queries need.
    lines = [f"[ECKU] {d.get('cause','')} —[{d.get('relation_type','causes')}]→ {d.get('effect','')}",
             f"  confidence: {d.get('epistemic_relation','')}"]
    if d.get("mechanism"):  lines.append(f"  basis/mechanism: {d['mechanism']}")
    if d.get("conditions"): lines.append(f"  conditions: {d['conditions']}")
    return "\n".join(lines)


def _build_graph_adjacency(okus, ckus, eckus):
    """Build the reconciled-graph adjacency used by --graph-expand.

    Returns {node_id: [[neighbour_id, neighbour_pool, relation], ...]} where:
      * IS-A links connect OKUs via strong parent_oku_id (and the reverse child).
      * Each CKU/ECKU edge node attaches to its anchored cause/effect OKUs, and
        the two endpoint OKUs are linked directly (causes / caused_by).
    All ids are global so they match the pool item_ids.
    """
    from collections import defaultdict
    adj = defaultdict(list)
    oku_ids = {(d.get("ku_id") or d.get("_oku_id")) for d in okus}

    # IS-A (strong parent links only — candidate links are noisier)
    for d in okus:
        oid = d.get("ku_id") or d.get("_oku_id")
        p = d.get("parent_oku_id")
        if p and p in oku_ids and p != oid:
            adj[oid].append([p, "oku", "is_a_parent"])
            adj[p].append([oid, "oku", "is_a_child"])

    # Causal / epistemic edges
    for d, pool in ([(c, "cku") for c in ckus] + [(c, "ecku") for c in eckus]):
        eid = d.get("_global_id") or d.get("ku_id")
        ca = d.get("cause_oku_id")
        ef = d.get("effect_oku_id")
        ca = ca if ca in oku_ids else None
        ef = ef if ef in oku_ids else None
        if ca:
            adj[ca].append([eid, pool, "as_cause"])
            adj[eid].append([ca, "oku", "cause"])
        if ef:
            adj[ef].append([eid, pool, "as_effect"])
            adj[eid].append([ef, "oku", "effect"])
        if ca and ef and ca != ef:
            adj[ca].append([ef, "oku", "causes"])
            adj[ef].append([ca, "oku", "caused_by"])

    return {k: v for k, v in adj.items()}


def augment_index_with_pools():
    """Add embedded OKU/CKU/ECKU pools + graph adjacency to an existing index."""
    _check_ollama()
    if not INDEX_PATH.exists():
        raise SystemExit("No index — run --build-index first.")
    index = json.loads(INDEX_PATH.read_text())

    have_pools = bool(index.get("okus") and index.get("eckus"))
    have_graph = bool(index.get("adjacency"))
    if have_pools and have_graph:
        print("Pools + graph already present in index.")
        return index

    print("Loading KUs for pool embedding / graph build ...")
    okus, ckus, eckus, _ = load_all_kus()

    def _pool(items, id_prefix, embed_fn, ctx_fn):
        out = []
        for i, d in enumerate(items):
            out.append({
                "item_id": d.get("_global_id") or d.get("ku_id") or d.get("_oku_id") or f"{id_prefix}-{i}",
                "context": ctx_fn(d),
                "embedding": _embed(embed_fn(d)),
            })
        return out

    # Rebuild pools whenever the graph is being (re)built, so pool item_ids are
    # globalised consistently with the adjacency keys.
    if not have_pools or not have_graph:
        print(f"Embedding {len(okus)} OKU + {len(ckus)} CKU + {len(eckus)} ECKU ...")
        index["okus"]  = _pool(okus,  "OKU",  _oku_embed_text,  _oku_context)
        index["ckus"]  = _pool(ckus,  "CKU",  _cku_embed_text,  _cku_context)
        index["eckus"] = _pool(eckus, "ECKU", _ecku_embed_text, _ecku_context)

    if not have_graph:
        index["adjacency"] = _build_graph_adjacency(okus, ckus, eckus)
        n_edges = sum(len(v) for v in index["adjacency"].values())
        print(f"Graph adjacency: {len(index['adjacency'])} nodes, {n_edges} directed links")

    INDEX_PATH.write_text(json.dumps(index))
    print("Pools + graph written to index.")
    return index


def _center_index(index):
    """In-memory mean-centering (--center). Compute the KB centroid over ALL
    pool embeddings (reports + OKU + CKU + ECKU), subtract it from every pool
    embedding, and store it so the query can be centered in the same frame.
    Removes nomic's anisotropic common component so cosine reflects
    domain-relative, not absolute, similarity. Not written to disk."""
    pools = [c["embedding"] for key in ("reports", "okus", "ckus", "eckus")
             for c in index.get(key, []) if c.get("embedding")]
    if not pools:
        print("  (--center) no embeddings to center"); return
    dim = len(pools[0])
    centroid = [0.0] * dim
    for e in pools:
        for i, x in enumerate(e):
            centroid[i] += x
    centroid = [x / len(pools) for x in centroid]
    for key in ("reports", "okus", "ckus", "eckus"):
        for c in index.get(key, []):
            e = c.get("embedding")
            if e:
                c["embedding"] = [a - b for a, b in zip(e, centroid)]
    index["_centroid"] = centroid
    print(f"  (--center) centered {len(pools)} embeddings on KB centroid (dim {dim})")


# ── Query characterization (TYPE + GRANULARITY; no presupposition in C8) ────

CHARACTERIZE_PROMPT = """\
You are a query analyst. Analyze the structure of the question — do not answer it.
Extract two properties:

1. TYPE — the primary information need:
   - DEFINITIONAL: asks what something is
   - COMPARATIVE: asks how two things differ or relate
   - MECHANISTIC: asks how a process works or why something happens
   - ENUMERATIVE: asks for a list of things
   - EPISTEMIC: asks about strength of evidence or confidence in a claim
   - FIELD-LEVEL: asks about the state of a research area as a whole
   - EXPLORATORY: open-ended, no specific answer presupposed
   - RELATIONAL: asks what concepts surround or connect to something

2. GRANULARITY: SPECIFIC (one concept) or BROAD (synthesis across several).

Respond with ONLY a JSON object: {"type": "...", "granularity": "..."}

QUERY: {query}"""


def _extract_json_object(text):
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try: return json.loads(text[start:i+1])
                except json.JSONDecodeError: return None
    return None


def characterize_query(query):
    import requests
    fallback = {"type": "EXPLORATORY", "granularity": "BROAD"}
    try:
        t0 = time.time()
        r = requests.post(f"{OLLAMA_HOST}/api/chat", json={
            "model": GENERATOR_MODEL,
            "messages": [{"role": "user", "content": CHARACTERIZE_PROMPT.replace("{query}", query)}],
            "think": False, "options": {"temperature": 0.0, "num_predict": 100}, "stream": False,
        }, timeout=120)
        r.raise_for_status()
        _d = r.json()
        telemetry.log_call("chat", GENERATOR_MODEL, _d.get("prompt_eval_count", 0),
                           _d.get("eval_count", 0), time.time() - t0, meta={"call": "router"})
        parsed = _extract_json_object(_d["message"]["content"])
        return parsed if parsed and "type" in parsed else fallback
    except Exception:
        return fallback


# ── Retrieval ──────────────────────────────────────────────────────────────

def plan_retrieval(query_type, granularity):
    base = DEFAULT_WEIGHTS if UNIFORM_POOL_WEIGHTS else POOL_WEIGHTS.get(query_type, DEFAULT_WEIGHTS)
    weights = dict(base)
    if granularity == "BROAD":
        weights["reports"] = min(1.0, weights["reports"] + 0.2)
    else:
        weights["oku"] = min(1.0, weights["oku"] + 0.2)
    if ECKU_OFF:
        weights["ecku"] = 0.0
    return weights


def load_chunk_pool():
    """C9 hybrid: the raw-text pool, reusing the embedded corpus chunks built by
    the C1 naive-RAG baseline (<corpus>_naive_chunks.json)."""
    import json
    p = BENCH_DIR / f"{CORPUS_TAG}_naive_chunks.json"
    if not p.exists():
        raise SystemExit(f"ERROR: {p.name} missing — run the C1 naive-RAG baseline "
                         "first (run_drone_baselines.py --condition C1) to build the chunk index.")
    d = json.loads(p.read_text())
    return [{"item_id": f"CHUNK-{i}",
             "context": f"[{c['paper']} — {c['section']}] {c['text']}",
             "embedding": e}
            for i, (c, e) in enumerate(zip(d["chunks"], d["embeddings"]))]


def _top_k(pool, q_vec, pool_name, weight, k):
    scored = sorted(pool, key=lambda c: _cosine(q_vec, c["embedding"]), reverse=True)
    out = []
    for c in scored[:k]:
        out.append({"item_id": c["item_id"], "pool": pool_name, "context": c["context"],
                    "embedding": c["embedding"], "weight": weight,
                    "cosine": round(_cosine(q_vec, c["embedding"]), 4)})
    return out


def _index_by_id(index):
    """Lazily build & cache {item_id: pool_item} across OKU/CKU/ECKU pools."""
    if "_by_id" not in index:
        by_id = {}
        for pool_name, key in (("okus", "oku"), ("ckus", "cku"), ("eckus", "ecku")):
            for c in index.get(pool_name, []):
                item = dict(c)
                item["pool"] = key
                by_id[c["item_id"]] = item
        index["_by_id"] = by_id
    return index["_by_id"]


def _expand_graph(base_cands, q_vec, index, weights):
    """Pull structural neighbours of the strongest base candidates into the
    candidate set. Each neighbour competes on its own query-cosine plus a
    structural-endorsement bonus proportional to the seed's score."""
    adj = index.get("adjacency") or {}
    if not adj:
        return base_cands
    by_id = _index_by_id(index)
    have = {c["item_id"] for c in base_cands}
    seeds = sorted(base_cands, key=lambda c: c["final_score"], reverse=True)[:GRAPH_SEEDS]

    added = []
    for seed in seeds:
        if len(added) >= GRAPH_MAX:
            break
        fan = 0
        for nb_id, nb_pool, rel in adj.get(seed["item_id"], []):
            if fan >= GRAPH_FANOUT or len(added) >= GRAPH_MAX:
                break
            if nb_id in have:
                continue
            item = by_id.get(nb_id)
            if not item or not item.get("embedding"):
                continue
            cos = _cosine(q_vec, item["embedding"])
            w = weights.get(nb_pool, 0.5)
            score = round(w * cos + GRAPH_BONUS * seed["final_score"], 4)
            added.append({
                "item_id": nb_id, "pool": nb_pool, "context": item["context"],
                "embedding": item["embedding"], "weight": w, "cosine": round(cos, 4),
                "final_score": score, "via_graph": f"{rel}<-{seed['item_id']}",
            })
            have.add(nb_id)
            fan += 1
    return base_cands + added


# ── Golden retriever (gold layer): goal-directed typed traversal ────────────
GOLDEN_SEEDS = 5     # query-anchored seed OKUs
GOLDEN_HOPS  = 2     # BFS depth over OKU nodes
GOLDEN_MAX   = 12    # cap on gold KUs returned

# Which adjacency relations to follow, by query type. The query goal selects the
# edge types: WHY follows causal chains; HOW-SURE collects the epistemic edges on
# the seeds; WHAT/RELATIONAL walks the IS-A ego-graph; etc.
TRAVERSAL_POLICY = {
    "DEFINITIONAL": {"is_a_parent", "is_a_child", "as_cause", "as_effect"},
    "RELATIONAL":   {"is_a_parent", "is_a_child", "causes", "caused_by", "as_cause", "as_effect"},
    "ENUMERATIVE":  {"is_a_parent", "is_a_child"},
    "MECHANISTIC":  {"causes", "caused_by", "as_cause", "as_effect"},
    "COMPARATIVE":  {"is_a_parent", "is_a_child", "causes", "caused_by"},
    "EPISTEMIC":    {"as_cause", "as_effect", "causes", "caused_by"},
    "FIELD-LEVEL":  {"causes", "caused_by", "as_cause", "as_effect"},
    "EXPLORATORY":  {"is_a_parent", "is_a_child", "causes", "caused_by", "as_cause", "as_effect"},
}
_ALL_RELS = {"is_a_parent", "is_a_child", "causes", "caused_by", "as_cause", "as_effect"}


def _gold_centroid(index):
    """Centroid over the GOLD pools only (OKU+CKU+ECKU) — the KB units. Used to
    center the local/gold search (sharp discrimination) while the context/report
    search stays uncentered (coarse topical match). Cached on the index."""
    if "_gold_centroid" not in index:
        embs = [c["embedding"] for k in ("okus", "ckus", "eckus")
                for c in index.get(k, []) if c.get("embedding")]
        if not embs:
            index["_gold_centroid"] = None
        else:
            dim = len(embs[0]); cen = [0.0] * dim
            for e in embs:
                for i, x in enumerate(e):
                    cen[i] += x
            index["_gold_centroid"] = [x / len(embs) for x in cen]
    return index["_gold_centroid"]


def _golden_traverse(q_vec, index, query_type, weights, centroid=None):
    """Gold layer: anchor the query to seed OKUs, then walk the typed graph
    following the relations selected by the query goal. Returns scored
    OKU/CKU/ECKU candidates (BFS expands only through OKU nodes; CKU/ECKU edge
    nodes are collected as terminal gold)."""
    adj = index.get("adjacency") or {}
    by_id = _index_by_id(index)
    okus = index.get("okus", [])
    if not adj or not okus:
        return []  # caller falls back to plain pools

    # Optionally center the LOCAL search (query + candidate embeddings) on the
    # gold centroid — sharp discrimination — while reports stay uncentered.
    def _c(v):
        return [a - b for a, b in zip(v, centroid)] if centroid else v
    qc = _c(q_vec)

    allowed = TRAVERSAL_POLICY.get(query_type, _ALL_RELS)
    seeds = sorted(okus, key=lambda c: _cosine(qc, _c(c["embedding"])), reverse=True)[:GOLDEN_SEEDS]

    collected = {s["item_id"]: by_id.get(s["item_id"]) for s in seeds}
    frontier = [s["item_id"] for s in seeds]
    visited = set(frontier)
    for _ in range(GOLDEN_HOPS):
        nxt = []
        for nid in frontier:
            for nb_id, nb_pool, rel in adj.get(nid, []):
                if rel not in allowed:
                    continue
                item = by_id.get(nb_id)
                if not item:
                    continue
                collected.setdefault(nb_id, item)
                if nb_pool == "oku" and nb_id not in visited:
                    visited.add(nb_id); nxt.append(nb_id)
        frontier = nxt
        if not frontier:
            break

    cands = []
    for nid, item in collected.items():
        if not item or not item.get("embedding"):
            continue
        cos = _cosine(qc, _c(item["embedding"]))
        w = weights.get(item["pool"], 0.5)
        cands.append({"item_id": nid, "pool": item["pool"], "context": item["context"],
                      "embedding": item["embedding"], "weight": w, "cosine": round(cos, 4)})
    cands.sort(key=lambda c: c["weight"] * c["cosine"], reverse=True)
    return cands[:GOLDEN_MAX]


def retrieve(query_text, index, weights, graph_expand=False, golden=False,
             query_type=None, center_local=False):
    q_vec = _embed(query_text)
    if index.get("_centroid"):
        q_vec = [a - b for a, b in zip(q_vec, index["_centroid"])]
    pools = {}

    rep_cands = []
    if not REPORTS_OFF:
        for c in sorted(index["reports"], key=lambda c: _cosine(q_vec, c["embedding"]) if c.get("embedding") else -1, reverse=True)[:TOP_K_PER_POOL]:
            if not c.get("embedding"):
                continue
            rep_cands.append({"item_id": c["report_id"], "pool": "reports", "context": c["text"],
                              "embedding": c["embedding"], "weight": weights.get("reports", 0.5),
                              "cosine": round(_cosine(q_vec, c["embedding"]), 4)})
    pools["reports"] = rep_cands  # context layer — always plain cosine (uncentered topical match)

    gold = (_golden_traverse(q_vec, index, query_type, weights,
                             centroid=(_gold_centroid(index) if center_local else None))
            if golden else None)
    if gold:  # gold layer via goal-directed traversal; group by type for the consistency term
        pools["oku"]  = [c for c in gold if c["pool"] == "oku"]
        pools["cku"]  = [c for c in gold if c["pool"] == "cku"]
        pools["ecku"] = [c for c in gold if c["pool"] == "ecku"]
    else:         # baseline: flat top-k per pool
        pools["oku"]  = _top_k(index["okus"],  q_vec, "oku",  weights.get("oku", 0.5),  TOP_K_PER_POOL)
        pools["cku"]  = _top_k(index["ckus"],  q_vec, "cku",  weights.get("cku", 0.5),  TOP_K_PER_POOL)
        pools["ecku"] = _top_k(index["eckus"], q_vec, "ecku", weights.get("ecku", 0.5), TOP_K_PER_POOL)

    if index.get("chunks"):   # C9 hybrid: raw-text pool competes alongside the KU pools
        pools["chunks"] = _top_k(index["chunks"], q_vec, "chunks",
                                 weights.get("chunks", 0.5), TOP_K_PER_POOL)

    all_c = [c for pool in pools.values() for c in pool]
    for cand in all_c:
        other_top1 = [p[0]["embedding"] for pn, p in pools.items() if pn != cand["pool"] and p]
        consistency = sum(_cosine(cand["embedding"], o) for o in other_top1) / len(other_top1) if other_top1 else 0.0
        cand["final_score"] = round(cand["weight"] * cand["cosine"] + CONSISTENCY_W * consistency, 4)

    if graph_expand:
        all_c = _expand_graph(all_c, q_vec, index, weights)

    all_c.sort(key=lambda c: c["final_score"], reverse=True)
    top_n = all_c[:TOP_N_FINAL]
    coherence = round(sum(c["final_score"] for c in top_n) / len(top_n), 4) if top_n else 0.0
    for c in top_n:
        c.pop("embedding", None)
    return top_n, coherence


# ── Generation ─────────────────────────────────────────────────────────────

def synthesize(query, profile, retrieved, coherence):
    import requests
    qt = profile.get("type", "EXPLORATORY")
    gran = profile.get("granularity", "BROAD")
    register = {
        "DEFINITIONAL": "Focus on definitions, IS-A relationships, distinguishing properties.",
        "COMPARATIVE":  "Focus on similarities, differences, relational contrasts.",
        "MECHANISTIC":  "Focus on causal chains, mechanisms, process steps.",
        "ENUMERATIVE":  "Produce a structured enumeration of the relevant items.",
        "EPISTEMIC":    "Focus on confidence levels and epistemic qualifications.",
        "FIELD-LEVEL":  "Synthesize the overall landscape: themes, consensus, open questions.",
        "EXPLORATORY":  "Cover the concept space broadly, highlighting key connections.",
        "RELATIONAL":   "Map the concept and its neighbors: parents, children, causes, effects.",
    }.get(qt, "")
    scope = ("Write a detailed synthesis (3–5 sentences)." if gran == "BROAD"
             else "Write a focused, precise answer (2–3 sentences).")
    coh = ("\nNOTE: sources are scattered; flag uncertainty where they diverge."
           if coherence < 0.40 else "")
    src = "\n".join(f"[Source {i} — {c['pool'].upper()}]\n{c['context']}\n"
                    for i, c in enumerate(retrieved, 1)).strip()
    prompt = (f"You are a research briefing assistant. Rewrite the provided sources into a "
              f"coherent briefing answering the question. Use ONLY the sources — no outside knowledge.\n\n"
              f"QUESTION: {query}\n\nQUERY TYPE: {qt} | GRANULARITY: {gran}\n"
              f"REGISTER: {register}\n{scope}{coh}\n\nSOURCES:\n{src}\n\n"
              f"Write the briefing now. Address the question directly. Weave content into prose.")
    t0 = time.time()
    r = requests.post(f"{OLLAMA_HOST}/api/chat", json={
        "model": GENERATOR_MODEL, "messages": [{"role": "user", "content": prompt}],
        "think": False, "options": {"temperature": 0.0, "num_predict": 1024}, "stream": False,
    }, timeout=300)
    r.raise_for_status()
    _d = r.json()
    # Log the synthesize call's real input tokens — this is where ALL retrieved sources
    # enter the generator. Previously unlogged, which undercounted per-query context.
    telemetry.log_call("chat", GENERATOR_MODEL, _d.get("prompt_eval_count", len(prompt) // 4),
                       _d.get("eval_count", 0), time.time() - t0, meta={"call": "synthesize"})
    return _d["message"]["content"].strip(), time.time() - t0


def generate_epistemic(query, retrieved):
    """EPISTEMIC path: send raw KUs (ECKU confidence metadata verbatim), no synthesis."""
    import requests
    src = "\n".join(f"[{c['pool'].upper()} — {c['item_id']}]\n{c['context']}\n"
                    for c in retrieved).strip()
    system = (f"You are evaluating the strength of evidence in a scientific literature KB on "
              f"{CORPUS_DOMAIN.get(CORPUS_TAG, CORPUS_DOMAIN['c8'])}. Enumerate every confidence "
              f"qualification in the sources (relation type, epistemic confidence, basis). Then "
              f"give an overall verdict on the strength of evidence. If sources are thin, say so. "
              f"Use ONLY the sources.")
    user = f"SOURCES:\n{src}\n\nQUESTION: {query}"
    in_tokens = (len(system) + len(user)) // 4   # generator-input token estimate
    t0 = time.time()
    r = requests.post(f"{OLLAMA_HOST}/api/chat", json={
        "model": GENERATOR_MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "think": False, "options": {"temperature": 0.0, "num_predict": 1024}, "stream": False,
    }, timeout=300)
    r.raise_for_status()
    _d = r.json()
    in_tokens = _d.get("prompt_eval_count", in_tokens)   # real count when available
    telemetry.log_call("chat", GENERATOR_MODEL, in_tokens, _d.get("eval_count", 0),
                       time.time() - t0, meta={"call": "generate_epistemic"})
    return _d["message"]["content"].strip(), time.time() - t0, in_tokens


# Verbatim generation prompt of the reviewed paper's C1/C2/C3 runs
# (Learning_From_Paper/scripts/run_benchmark.py::ANSWER_PROMPT). The C8/EpiCausal
# condition historically used the softer "briefing" system prompt below — the two
# must not be silently conflated; see BENCHMARK_CONDITIONS.md.
# Domain line per corpus; "AI agent memory systems" is the verbatim reviewed wording.
# (The judge rubric's domain clause is parameterized separately via JUDGE_DOMAIN /
# configure_corpus — see the Judge section below.)
CORPUS_DOMAIN = {"c8": "AI agent memory systems",
                 "drone": "military drone warfare and defence innovation",
                 "scm": "supply chain management"}

STRICT_ANSWER_PROMPT = """\
You are a research assistant specialising in {domain}.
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


def generate(query, narrative, strict_honesty=False):
    import requests
    if strict_honesty:
        system = ""
        user = STRICT_ANSWER_PROMPT.format(
            domain=CORPUS_DOMAIN.get(CORPUS_TAG, CORPUS_DOMAIN["c8"]),
            context=narrative, question=query)
    else:
        system = ("You are a precise research assistant. A briefing addressing the question has been "
                  "prepared. Deliver the answer clearly and concisely using only the briefing.")
        user = f"BRIEFING:\n{narrative}\n\nQUESTION: {query}\n\nAnswer:"
    in_tokens = (len(system) + len(user)) // 4   # generator-input token estimate
    t0 = time.time()
    r = requests.post(f"{OLLAMA_HOST}/api/chat", json={
        "model": GENERATOR_MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "think": False, "options": {"temperature": 0.0, "num_predict": 512}, "stream": False,
    }, timeout=300)
    r.raise_for_status()
    _d = r.json()
    in_tokens = _d.get("prompt_eval_count", in_tokens)   # real count when available
    telemetry.log_call("chat", GENERATOR_MODEL, in_tokens, _d.get("eval_count", 0),
                       time.time() - t0, meta={"call": "generate"})
    return _d["message"]["content"].strip(), time.time() - t0, in_tokens


# ── Prompt-regime ablation (Arm A): GraphRAG's stock answer prompt over ─────
# EpiCausal retrieval. Verbatim port of GraphRAG_scm/prompts/
# local_search_system_prompt.txt (incl. its duplicated Goal block, the
# general-knowledge clause, [Data:] citation mandate, markdown/multi-paragraph
# target); only the {context_data} records are ours (retrieved typed KUs with
# their item ids). Tests how much of the C3-C8d gap is generation regime, not
# retrieval. The synthesize()/generate_epistemic() steps are SKIPPED — they
# belong to EpiCausal's own generation regime, which this arm swaps out.
GRAPHRAG_STYLE_PROMPT = """/no_think


---Role---

You are a helpful assistant responding to questions about data in the tables provided.


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.

If you don't know the answer, just say so. Do not make anything up.

Points supported by data should list their data references as follows:

"This is an example sentence supported by multiple data references [Data: <dataset name> (record ids); <dataset name> (record ids)]."

Do not list more than 5 record ids in a single reference. Instead, list the top 5 most relevant record ids and add "+more" to indicate that there are more.

Do not include information where the supporting evidence for it is not provided.


---Target response length and format---

{response_type}


---Data tables---

{context_data}


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.

If you don't know the answer, just say so. Do not make anything up.

Points supported by data should list their data references as follows:

"This is an example sentence supported by multiple data references [Data: <dataset name> (record ids); <dataset name> (record ids)]."

Do not list more than 5 record ids in a single reference. Instead, list the top 5 most relevant record ids and add "+more" to indicate that there are more.

Do not include information where the supporting evidence for it is not provided.


---Target response length and format---

{response_type}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown."""


def generate_graphrag_style(query, retrieved):
    """Arm A: one generation call under the ported GraphRAG regime.
    Context = the retrieved typed records, formatted as tables with ids so the
    [Data:] citation mandate has real record ids to point at."""
    import requests
    by_pool: dict = {}
    for c in retrieved:
        by_pool.setdefault(c["pool"], []).append(c)
    tables = []
    for pool, items in by_pool.items():
        rows = "\n".join(f"id: {c['item_id']}\n{c['context']}" for c in items)
        tables.append(f"-----{pool.upper()}-----\n{rows}")
    system = GRAPHRAG_STYLE_PROMPT.format(response_type="Multiple Paragraphs",
                                          context_data="\n\n".join(tables))
    t0 = time.time()
    r = requests.post(f"{OLLAMA_HOST}/api/chat", json={
        "model": GENERATOR_MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": query}],
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 2000, "num_ctx": 8192},
        "stream": False,
    }, timeout=600)
    r.raise_for_status()
    _d = r.json()
    in_tokens = _d.get("prompt_eval_count", 0)
    telemetry.log_call("chat", GENERATOR_MODEL, in_tokens, _d.get("eval_count", 0),
                       time.time() - t0, meta={"call": "generate_graphrag_style"})
    return _d["message"]["content"].strip(), time.time() - t0, in_tokens


# ── Judge ──────────────────────────────────────────────────────────────────

# Judge rubric is corpus-agnostic except its opening domain clause. We keep the
# rubric text in one template and swap only the domain, so a --corpus run judges
# under the right domain (fixes the SCM/drone judge running under the c8 line).
# NOTE: JUDGE_DOMAIN["c8"] intentionally reads "AI agent memory" (NOT the
# "…systems" wording in CORPUS_DOMAIN) — that is the verbatim FROZEN Study-1
# judge rubric; do not change it. configure_corpus() overrides JUDGE_SYSTEM for
# non-c8 corpora.
_JUDGE_SYSTEM_TEMPLATE = """\
You are an impartial evaluator for an AI research benchmark on {domain}.
Score the candidate answer against the reference on a scale of 1 to 5:
  5 — Matches or exceeds the reference: correct, complete, clearly stated
  4 — Mostly correct; minor gap or imprecision
  3 — Partially correct; misses important aspects
  2 — Weakly related; significant errors or omissions
  1 — Incorrect, off-topic, contradicts the reference, or admits ignorance
Respond with ONLY a JSON object: {{"score": 4, "reason": "one sentence"}}"""

JUDGE_DOMAIN = {"c8": "AI agent memory",   # frozen Study-1 wording — do not edit
                "drone": "military drone warfare and defence innovation",
                "scm": "supply chain management"}

JUDGE_SYSTEM = _JUDGE_SYSTEM_TEMPLATE.format(domain=JUDGE_DOMAIN["c8"])


def judge(query, candidate, reference):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    t0 = time.time()
    msg = client.messages.create(
        model=JUDGE_MODEL, max_tokens=200, temperature=0.0, system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content":
                   f"QUESTION: {query}\n\nREFERENCE ANSWER:\n{reference}\n\nCANDIDATE ANSWER:\n{candidate}"}],
    )
    raw = msg.content[0].text.strip()
    telemetry.log_call("judge", JUDGE_MODEL, msg.usage.input_tokens,
                       msg.usage.output_tokens, time.time() - t0)
    try:
        p = json.loads(raw)
        return float(p["score"]), p.get("reason", ""), time.time() - t0
    except Exception:
        m = re.search(r'"score"\s*:\s*(\d)', raw)
        return (float(m.group(1)) if m else 1.0), raw[:100], time.time() - t0


# ── Run benchmark ──────────────────────────────────────────────────────────

def run_benchmark(query_filter=None, graph_expand=False, results_tag="", center=False,
                  golden=False, center_local=False, chunks=False, graphrag_prompt=False):
    _check_ollama()
    index = augment_index_with_pools()
    if chunks:
        index["chunks"] = load_chunk_pool()
        print(f"  [C9 hybrid] raw-chunk pool: {len(index['chunks'])} chunks")
    if center:
        _center_index(index)
    if results_tag:
        results_path = BENCH_DIR / f"{CORPUS_TAG}_results_{results_tag}.yaml"
    else:
        results_path = BENCH_DIR / (f"{CORPUS_TAG}_results_graph.yaml" if graph_expand
                                    else f"{CORPUS_TAG}_results.yaml")
    print(f"\n── C8 Benchmark ──  {len(index['reports'])} reports, "
          f"{len(index['okus'])} OKU, {len(index['ckus'])} CKU, {len(index['eckus'])} ECKU"
          f"{'  [GRAPH-EXPAND]' if graph_expand else ''}")
    if graph_expand:
        print(f"  results → {results_path.name}")

    queries = yaml.safe_load(QUERIES_PATH.read_text())["queries"]
    references = yaml.safe_load(REFERENCE_PATH.read_text())

    official = load_official_ids()
    if official is not None:
        dropped = [q["id"] for q in queries if q["id"] not in official]
        queries = [q for q in queries if q["id"] in official]
        if dropped:
            print(f"  (excluding non-official queries: {sorted(dropped)})")

    if query_filter:
        queries = [q for q in queries if q["id"] == query_filter]
        if not queries:
            print(f"Query {query_filter} not found or not official."); return

    results = {}
    if results_path.exists():
        results = yaml.safe_load(results_path.read_text()) or {}
    results.setdefault("condition", "C8")
    results.setdefault("generator", GENERATOR_MODEL)
    results.setdefault("queries", {})

    scores_by_type = {}
    for q in queries:
        qid, text = q["id"], q["text"]
        if qid in results["queries"] and not query_filter:
            print(f"  {qid} [skip — done, score={results['queries'][qid].get('quality')}]")
            continue
        ref = references.get(qid, {}).get("reference", "")
        if not ref:
            print(f"  {qid} [skip — no reference]"); continue

        print(f"\n  {qid} [{q.get('type','?')}] {text[:70]}")
        profile = characterize_query(text)
        qt = profile.get("type", "EXPLORATORY")
        weights = plan_retrieval(qt, profile.get("granularity", "BROAD"))
        try:
            retrieved, coherence = retrieve(text, index, weights, graph_expand=graph_expand,
                                            golden=golden, query_type=qt, center_local=center_local)
        except Exception as e:
            print(f"    retrieve ERROR: {e}"); retrieved, coherence = [], 0.0
        print(f"    type={qt}  retrieved={[r['item_id'] for r in retrieved]}  coh={coherence}")

        in_tokens = 0
        try:
            if graphrag_prompt:
                # Arm A regime swap: ONE prompt for every query type (as GraphRAG
                # does) — no synthesize(), no epistemic special-case.
                answer, gen_s, in_tokens = generate_graphrag_style(text, retrieved)
            elif qt == "EPISTEMIC":
                answer, gen_s, in_tokens = generate_epistemic(text, retrieved)
            else:
                narrative, _ = synthesize(text, profile, retrieved, coherence)
                answer, gen_s, in_tokens = generate(text, narrative)
        except Exception as e:
            print(f"    generation ERROR: {e} — score=1")
            answer = "[generation error]"

        try:
            score, reason, _ = judge(text, answer, ref)
        except Exception as e:
            print(f"    judge ERROR: {e}"); score, reason = 1.0, "judge error"
        print(f"    score={score}  {reason[:70]}")

        results["queries"][qid] = {
            "text": text, "type": q.get("type", qt), "profile_type": qt,
            "retrieved": [{"id": r["item_id"], "pool": r["pool"], "score": r["final_score"],
                           **({"via_graph": r["via_graph"]} if r.get("via_graph") else {})}
                          for r in retrieved],
            "coherence": coherence, "context_tokens": in_tokens,
            "answer": answer, "quality": score, "judge_note": reason,
        }
        print(f"    generator-input tokens ~{in_tokens}")
        scores_by_type.setdefault(q.get("type", qt), []).append(score)
        results_path.write_text(yaml.dump(results, allow_unicode=True, sort_keys=False))

    # Aggregate
    all_scores = [v["quality"] for v in results["queries"].values()]
    if all_scores:
        print(f"\n── C8 RESULTS ──")
        print(f"  Overall: {sum(all_scores)/len(all_scores):.2f}/5.0  (n={len(all_scores)})")
        by_type = {}
        for v in results["queries"].values():
            by_type.setdefault(v.get("type", "?"), []).append(v["quality"])
        for t, s in sorted(by_type.items()):
            print(f"    {t:14s} {sum(s)/len(s):.2f}  (n={len(s)})")


def _patch_load_merged():
    """
    Monkey-patch load_all_kus() to use the reconciled OKU set from
    KnowledgeBase/C8_merged/OKU/ while still loading CKU/ECKU from per-paper dirs.
    Called before build_index() when --use-merged is passed.
    """
    import sys
    merged_oku_dir = MERGED_DIR / "OKU"
    if not merged_oku_dir.exists():
        print(f"ERROR: {merged_oku_dir} not found — run run_cross_reconcile.py first")
        sys.exit(1)

    original_load = globals()["load_all_kus"]

    def load_all_kus_merged():
        # Load merged OKUs (flat format — no versions list)
        okus: list[dict] = []
        oku_id_to_label: dict[str, str] = {}
        for f in sorted(merged_oku_dir.glob("*.yaml")):
            d = yaml.safe_load(f.read_text()) or {}
            if not d:
                continue
            # ku_id was set to winner's global id by run_cross_reconcile.py
            oid = d.get("ku_id") or f.stem
            d["_oku_id"] = oid
            lbl = _oku_label(d)
            if lbl:
                oku_id_to_label[oid] = lbl
            okus.append(d)
        print(f"  (--use-merged) Loaded {len(okus)} reconciled OKUs from {merged_oku_dir}")

        # Load CKU/ECKU from the SINGLE SOURCE (C8_merged) — already deduped and
        # anchored by run_cross_reconcile + run_anchor_pass. No per-paper reads,
        # no in-loader dedup (reconcile owns it).
        merged_root = merged_oku_dir.parent   # KnowledgeBase/C8_merged
        ckus, eckus = [], []
        for ku_type, target in [("CKU", ckus), ("ECKU", eckus)]:
            type_dir = merged_root / ku_type
            if not type_dir.exists():
                continue
            for f in sorted(type_dir.glob("*.yaml")):
                d = yaml.safe_load(f.read_text()) or {}
                if not d:
                    continue
                # reconcile wrote ku_id = global id (e.g. "2602.05665v1/CKU-0003")
                d["_global_id"] = d.get("ku_id") or f.stem
                target.append(d)
        print(f"  (--use-merged) loaded from C8_merged: {len(okus)} OKU, "
              f"{len(ckus)} CKU, {len(eckus)} ECKU")
        return okus, ckus, eckus, oku_id_to_label

    globals()["load_all_kus"] = load_all_kus_merged
    print("Patched load_all_kus() → single source C8_merged (OKU+CKU+ECKU, deduped)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="c8",
                    help="Which corpus/KB to target: 'c8' (agent-memory, default) or 'drone'")
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--add-pools", action="store_true", help="Add OKU/CKU/ECKU embeddings to index")
    ap.add_argument("--run", action="store_true", help="Run the 40-query benchmark")
    ap.add_argument("--uniform-weights", action="store_true",
                    help="A2 ablation: disable per-query-type pool routing (DEFAULT_WEIGHTS for all)")
    ap.add_argument("--ecku-off", action="store_true",
                    help="A1 ablation: zero the ECKU pool weight at retrieval")
    ap.add_argument("--setcover-tag", default="",
                    help="read a tagged set-cover index (e.g. A1eckuoff) and tag results accordingly")
    ap.add_argument("--reports-off", action="store_true",
                    help="Ablation: drop the reports pool entirely (context = OKU/CKU/ECKU only)")
    ap.add_argument("--graphrag-prompt", action="store_true",
                    help="Prompt-regime ablation (Arm A): answer with GraphRAG's stock "
                         "local-search prompt over EpiCausal retrieval (skips synthesis; "
                         "one regime for all query types). Tags results 'grprompt'.")
    ap.add_argument("--results-tag", default="",
                    help="extra suffix on the results filename (isolates ablation output; index unchanged)")
    ap.add_argument("--query", default=None, help="Run a single query id (debug)")
    ap.add_argument("--use-merged", action="store_true",
                    help="Load OKUs from KnowledgeBase/C8_merged/OKU/ (post-reconciliation)")
    ap.add_argument("--graph-expand", action="store_true",
                    help="Expand retrieval over the reconciled graph (writes c8_results_graph.yaml)")
    ap.add_argument("--setcover", action="store_true",
                    help="Use the set-cover synthesis index (c8_setcover_index.json) as the prose pool")
    ap.add_argument("--chunks", action="store_true",
                    help="C9 hybrid: add a raw-text chunk pool (writes <corpus>_results_C9.yaml)")
    ap.add_argument("--center", action="store_true",
                    help="Mean-center all pool + query embeddings on the KB centroid before scoring")
    ap.add_argument("--golden", action="store_true",
                    help="Gold layer: goal-directed graph traversal for OKU/CKU/ECKU (reports stay plain)")
    ap.add_argument("--center-local", action="store_true", dest="center_local",
                    help="Center ONLY the gold/local search on the gold centroid (reports stay uncentered)")
    args = ap.parse_args()

    configure_corpus(args.corpus)

    if args.use_merged:
        _patch_load_merged()

    results_tag = ""
    if args.setcover:
        globals()["INDEX_PATH"] = BENCH_DIR / f"{CORPUS_TAG}_setcover_index.json"
        results_tag = "setcover_graph" if args.graph_expand else "setcover"
    if args.setcover_tag:
        globals()["INDEX_PATH"] = BENCH_DIR / f"{CORPUS_TAG}_setcover_index_{args.setcover_tag}.json"
        results_tag = (results_tag + f"_{args.setcover_tag}") if results_tag else args.setcover_tag
    if args.ecku_off:
        globals()["ECKU_OFF"] = True
    if args.reports_off:
        globals()["REPORTS_OFF"] = True
        results_tag = (results_tag + "_reportsoff") if results_tag else "reportsoff"
    if args.results_tag:
        results_tag = (results_tag + f"_{args.results_tag}") if results_tag else args.results_tag
    if args.center:
        results_tag = (results_tag + "_center") if results_tag else "center"
    if args.golden:
        results_tag = (results_tag + "_golden") if results_tag else "golden"
    if args.center_local:
        results_tag = (results_tag + "_lcenter") if results_tag else "lcenter"
    if args.chunks:
        results_tag = "C9"   # the hybrid condition gets its own results file
    if args.uniform_weights:
        globals()["UNIFORM_POOL_WEIGHTS"] = True
        results_tag = (results_tag + "_A2uniform") if results_tag else "A2uniform"
    if args.graphrag_prompt:
        results_tag = (results_tag + "_grprompt") if results_tag else "grprompt"

    if args.build_index:
        build_index(inspect_only=False)
    elif args.inspect:
        build_index(inspect_only=True)
    elif args.add_pools:
        augment_index_with_pools()
    elif args.run or args.query:
        run_benchmark(query_filter=args.query, graph_expand=args.graph_expand,
                      results_tag=results_tag, center=args.center, golden=args.golden,
                      center_local=args.center_local, chunks=args.chunks,
                      graphrag_prompt=args.graphrag_prompt)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
