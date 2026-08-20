"""
Greedy max-coverage construction of OVERLAPPING, coherent, answer-bearing
synthesis sets — a replacement for Leiden community partitions as the offline
prose-generation units.

Idea (Idea #2, refined):
  * Centrality (PageRank) picks the SEED concept to write a synthesis about.
  * Membership = OKUs within H hops of the seed (causal neighbourhood, multi-hop
    allowed) ranked by semantic relevance, capped at MAX_SET (anti-dilution).
  * Greedy: seed on the highest-centrality UNCOVERED OKU, build its set, mark
    members covered, repeat until coverage target reached. Sets may OVERLAP.

This is LLM-free — it only builds the sets and measures their structural quality
so we can decide whether to pay for prose generation + benchmarking.

Metrics (vs Leiden + semantic-kmeans baselines, all over the 594 OKU concepts):
  * coverage        — % of OKUs in >=1 set (completeness; blank model needs all)
  * n_sets, sizes   — focus / dilution control
  * cohesion        — mean pairwise cosine within a set (semantic coherence)
  * internal edges  — relational connectivity (does the set have mechanisms?)

Usage:
  python synthesis_setcover.py --max-set 15 --hops 3 --tau 0.45 --coverage 0.95
"""
from __future__ import annotations

import argparse
import numpy as np

import benchmark_c8 as B
from leiden_semantic_consistency import embed_nodes


def _oku_node_mask(node_labels, okus):
    oku_labels = {B._oku_label(d) for d in okus if B._oku_label(d)}
    return np.array([lbl in oku_labels for lbl in node_labels])


def mean_cohesion(member_lists, E):
    """Size-weighted mean pairwise cosine within each member set (size>=2)."""
    num = den = 0.0
    for members in member_lists:
        if len(members) < 2:
            continue
        M = E[members]
        S = M @ M.T
        m = len(members)
        intra = (S.sum() - m) / (m * (m - 1))
        num += intra * m; den += m
    return num / den if den else 0.0


def internal_edges(member_lists, g):
    """Mean number of graph edges internal to each set, and % sets with >=1."""
    counts = []
    for members in member_lists:
        if len(members) < 2:
            counts.append(0); continue
        sub = g.induced_subgraph(members)
        counts.append(sub.ecount())
    counts = np.array(counts)
    pct = float((counts >= 1).mean()) if len(counts) else 0.0
    return float(counts.mean()) if len(counts) else 0.0, pct


def build_setcover(g, E, oku_idx, centrality, hops, tau, max_set, coverage_target):
    """Greedy max-coverage. Returns list of member-index lists (over OKU nodes)."""
    oku_set = set(oku_idx.tolist())
    # precompute centrality ranking of OKUs (descending)
    order = sorted(oku_idx.tolist(), key=lambda i: centrality[i], reverse=True)
    covered = set()
    sets = []
    target = int(coverage_target * len(oku_idx))

    for seed in order:
        if len(covered) >= target:
            break
        if seed in covered:
            continue
        # candidate OKUs within H hops of the seed
        dist = g.distances(source=[seed])[0]
        cand = [i for i in oku_set
                if i != seed and dist[i] is not None and dist[i] != float("inf")
                and dist[i] <= hops]
        # rank by semantic relevance to seed, keep those above tau, cap size
        sims = {i: float(E[seed] @ E[i]) for i in cand}
        ranked = sorted(cand, key=lambda i: sims[i], reverse=True)
        members = [seed] + [i for i in ranked if sims[i] >= tau][:max_set - 1]
        sets.append(members)
        covered.update(members)

    return sets, len(covered) / len(oku_idx)


def baseline_partition_cohesion(membership, oku_mask, E):
    """Cohesion of a partition restricted to OKU nodes."""
    memb = np.asarray(membership)
    groups = {}
    for i, c in enumerate(memb):
        if oku_mask[i]:
            groups.setdefault(c, []).append(i)
    return mean_cohesion(list(groups.values()), E)


def run(args):
    import leidenalg

    B.configure_corpus(getattr(args, "corpus", "c8"))
    B._patch_load_merged()
    okus, ckus, eckus, lbl = B.load_all_kus()
    g, node_labels = B.build_graph(okus, ckus, eckus, lbl)
    E = embed_nodes(node_labels)
    oku_mask = _oku_node_mask(node_labels, okus)
    oku_idx = np.where(oku_mask)[0]
    print(f"Graph {g.vcount()} nodes ({len(oku_idx)} OKU concepts), {g.ecount()} edges\n")

    centrality = np.array(g.pagerank())

    # ---- set-cover construction ----
    sets, cov = build_setcover(
        g, E, oku_idx, centrality,
        hops=args.hops, tau=args.tau, max_set=args.max_set,
        coverage_target=args.coverage)
    sizes = np.array([len(s) for s in sets])
    coh = mean_cohesion(sets, E)
    me, pct_e = internal_edges(sets, g)

    print("── Set-cover syntheses ──")
    print(f"  n_sets:        {len(sets)}")
    print(f"  coverage:      {cov:.1%} of OKUs in >=1 set")
    print(f"  set size:      mean={sizes.mean():.1f}  min={sizes.min()}  max={sizes.max()}")
    print(f"  cohesion:      {coh:.4f}   (mean intra-set cosine)")
    print(f"  internal edges:mean={me:.2f}/set   {pct_e:.0%} of sets have >=1")

    # ---- baselines over the same OKU concepts ----
    part = leidenalg.find_partition(
        g, leidenalg.ModularityVertexPartition, n_iterations=-1, seed=8)
    leiden_coh = baseline_partition_cohesion(part.membership, oku_mask, E)

    # semantic k-means over OKU embeddings at k = n_sets
    from control_semantic_kmeans import spherical_kmeans
    Eo = E[oku_idx]
    km = spherical_kmeans(Eo, k=len(sets), restarts=5, seed=1)
    km_lists = {}
    for local_i, c in enumerate(km):
        km_lists.setdefault(c, []).append(oku_idx[local_i])
    km_coh = mean_cohesion(list(km_lists.values()), E)

    print("\n── Cohesion comparison (OKU concepts only) ──")
    print(f"  Leiden (modularity):   {leiden_coh:.4f}")
    print(f"  Semantic k-means:      {km_coh:.4f}")
    print(f"  Set-cover (ours):      {coh:.4f}")
    print("\nReading: set-cover should approach k-means cohesion (semantic quality)")
    print("  WHILE keeping internal causal edges (mechanisms) that pure k-means lacks.")
    # k-means internal-edge check for contrast
    me_km, pct_km = internal_edges(list(km_lists.values()), g)
    print(f"  k-means internal edges: mean={me_km:.2f}/set  {pct_km:.0%} have >=1"
          f"   ← contrast: semantic-only clusters lose causal connectivity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="c8", help="'c8' (agent-memory) or 'drone'")
    ap.add_argument("--max-set", type=int, default=15)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.45)
    ap.add_argument("--coverage", type=float, default=0.95)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
