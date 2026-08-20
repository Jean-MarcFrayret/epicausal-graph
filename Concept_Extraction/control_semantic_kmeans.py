"""
Control for the Leiden semantic-consistency experiment.

Question: is Leiden's negative silhouette (~ -0.08) the fault of modularity
(edge-only objective), or just an artifact of a homogeneous domain where every
KU is similar to every other?

Test: cluster the SAME node embeddings by semantics alone (spherical k-means,
ignoring the graph) and measure silhouette with the SAME metric.
  * If semantic-only silhouette >> Leiden → modularity is leaving semantic
    quality on the table → a semantics-aware objective is a real lever.
  * If semantic-only ≈ Leiden (still ~0/negative) → the domain is homogeneous;
    silhouette is the wrong yardstick and we need an LLM-judged measure.

Baselines reported: Leiden (graph/modularity), random partition (floor),
spherical k-means (semantic ceiling) over a small sweep of k.

Usage:
  python control_semantic_kmeans.py
"""
from __future__ import annotations

import numpy as np

import benchmark_c8 as B
from leiden_semantic_consistency import embed_nodes, semantic_metrics


def spherical_kmeans(E, k, restarts=5, iters=60, seed=0):
    """Cosine k-means on L2-normalised rows. Returns best membership by inertia."""
    rng = np.random.default_rng(seed)
    n = E.shape[0]
    best_memb, best_obj = None, -np.inf
    for _ in range(restarts):
        cent = E[rng.choice(n, k, replace=False)].copy()
        memb = np.zeros(n, dtype=int)
        for _ in range(iters):
            sims = E @ cent.T                 # (n × k) cosine to each centroid
            new = sims.argmax(axis=1)
            if np.array_equal(new, memb):
                memb = new; break
            memb = new
            for j in range(k):
                members = E[memb == j]
                if len(members):
                    v = members.mean(axis=0)
                    nrm = np.linalg.norm(v)
                    cent[j] = v / nrm if nrm else cent[j]
        obj = float((E * cent[memb]).sum())   # total cosine to own centroid
        if obj > best_obj:
            best_obj, best_memb = obj, memb.copy()
    return best_memb


def run():
    import leidenalg

    B._patch_load_merged()
    okus, ckus, eckus, lbl = B.load_all_kus()
    g, node_labels = B.build_graph(okus, ckus, eckus, lbl)
    print(f"Merged causal graph: {g.vcount()} nodes, {g.ecount()} edges")

    E = embed_nodes(node_labels)
    S = (E @ E.T).astype(np.float32)
    n = E.shape[0]

    # --- Leiden reference (best of the earlier seeds for a fair ceiling) ---
    part = leidenalg.find_partition(
        g, leidenalg.ModularityVertexPartition, n_iterations=-1, seed=8)
    leiden_k = len(set(part.membership))
    sil_l, coh_l = semantic_metrics(S, part.membership)

    print(f"\n{'method':28} {'k':>4} {'silhouette':>11} {'cohesion':>9}")
    print(f"{'Leiden (modularity, seed8)':28} {leiden_k:>4} {sil_l:>11.4f} {coh_l:>9.4f}")

    # --- random partition floor (k = Leiden's k) ---
    rng = np.random.default_rng(0)
    rand_memb = rng.integers(0, leiden_k, size=n)
    sil_r, coh_r = semantic_metrics(S, rand_memb)
    print(f"{'Random partition (floor)':28} {leiden_k:>4} {sil_r:>11.4f} {coh_r:>9.4f}")

    # --- semantic k-means ceiling over a sweep of k ---
    print()
    for k in sorted({30, leiden_k, 80, 120}):
        memb = spherical_kmeans(E, k, restarts=5, seed=1)
        sil, coh = semantic_metrics(S, memb)
        print(f"{'Semantic k-means':28} {k:>4} {sil:>11.4f} {coh:>9.4f}")

    print("\nReading:")
    print("  semantic k-means clearly > Leiden  → modularity is semantics-blind (real lever)")
    print("  semantic k-means ≈ Leiden          → homogeneous domain (need LLM-judged measure)")


if __name__ == "__main__":
    run()
