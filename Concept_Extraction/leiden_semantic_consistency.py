"""
Does Leiden's seed change the SEMANTIC consistency of the clusters?

Motivation: Leiden maximises modularity (edge density only) — it has no notion
of whether the KUs it groups are semantically alike. On the reconciled C8 graph
the modularity landscape is flat (~0.742) but partitions differ a lot (ARI~0.6).
If *semantic* consistency also swings across seeds while modularity stays flat,
then modularity is blind to semantics and a multi-start / GRASP wrapper that
picks the semantically-best partition is a real optimisation lever.

Semantic consistency metrics (embedding space, nomic-embed-text):
  * Silhouette (cosine): per node, (b - a) / max(a, b)
      a = mean distance to own-cluster members (cohesion)
      b = mean distance to the nearest *other* cluster (separation)
    Mean silhouette over nodes ∈ [-1, 1]; higher = clusters are semantically
    tight and well separated. Directly answers "do these KUs belong together?"
  * Mean intra-cluster cohesion: size-weighted mean pairwise cosine within
    clusters (separation-agnostic).

We run Leiden with N seeds on the SAME merged graph (no report generation) and
report whether silhouette/cohesion vary — and crucially whether modularity
predicts silhouette (it should NOT, if the thesis holds).

Usage:
  python leiden_semantic_consistency.py --seeds 10
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import benchmark_c8 as B

CACHE = Path("Benchmark") / "_node_embeddings_cache.pkl"


def embed_nodes(node_labels):
    """Return an (n, d) L2-normalised embedding matrix for the node labels,
    caching per-label embeddings so reruns are cheap."""
    cache = {}
    if CACHE.exists():
        cache = pickle.loads(CACHE.read_bytes())
    uniq = [l for l in set(node_labels) if l and l not in cache]
    if uniq:
        print(f"Embedding {len(uniq)} new node labels (cache has {len(cache)}) ...")
        for i, lab in enumerate(uniq):
            cache[lab] = np.asarray(B._embed(lab), dtype=np.float32)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(uniq)}")
        CACHE.write_bytes(pickle.dumps(cache))
    dim = len(next(iter(cache.values())))
    E = np.zeros((len(node_labels), dim), dtype=np.float32)
    for i, lab in enumerate(node_labels):
        v = cache.get(lab)
        if v is not None:
            E[i] = v
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return E / norms


def semantic_metrics(S, membership):
    """Given cosine-similarity matrix S (n×n) and a cluster label per node,
    return (mean_silhouette, weighted_cohesion)."""
    memb = np.asarray(membership)
    clusters = np.unique(memb)
    n = len(memb)
    # indicator matrix C (n × K) and per-cluster sizes
    K = len(clusters)
    cid = {c: k for k, c in enumerate(clusters)}
    C = np.zeros((n, K), dtype=np.float32)
    for i, c in enumerate(memb):
        C[i, cid[c]] = 1.0
    sizes = C.sum(axis=0)                     # (K,)
    sum_sim = S @ C                           # (n × K): sum of sim to each cluster
    own = np.array([cid[c] for c in memb])    # own cluster index per node

    # a(i): mean intra-cluster distance (exclude self; S[i,i]=1)
    own_sum = sum_sim[np.arange(n), own]      # includes self (=1)
    own_size = sizes[own]
    with np.errstate(invalid="ignore", divide="ignore"):
        a_sim = (own_sum - 1.0) / (own_size - 1.0)   # mean intra cosine excl self
    a = 1.0 - a_sim                           # distance

    # b(i): min distance to nearest OTHER cluster = 1 - max mean-sim to other cluster
    mean_sim = sum_sim / np.maximum(sizes, 1)  # (n × K) mean sim to each cluster
    mean_sim[np.arange(n), own] = -np.inf      # mask own cluster
    b_sim = mean_sim.max(axis=1)               # best (closest) other cluster
    b = 1.0 - b_sim

    sil = (b - a) / np.maximum(a, b)
    # singletons (own_size==1) → silhouette 0 by convention
    sil = np.where(own_size > 1, sil, 0.0)
    sil = np.nan_to_num(sil, nan=0.0)
    mean_sil = float(sil.mean())

    # weighted cohesion: per-cluster mean pairwise cosine, size-weighted (size>=2)
    coh_num = coh_den = 0.0
    for c in clusters:
        idx = np.where(memb == c)[0]
        m = len(idx)
        if m < 2:
            continue
        block = S[np.ix_(idx, idx)]
        intra = (block.sum() - m) / (m * (m - 1))   # exclude diagonal
        coh_num += intra * m
        coh_den += m
    cohesion = float(coh_num / coh_den) if coh_den else 0.0
    return mean_sil, cohesion


def run(n_seeds: int):
    import leidenalg

    B._patch_load_merged()
    okus, ckus, eckus, lbl = B.load_all_kus()
    g, node_labels = B.build_graph(okus, ckus, eckus, lbl)
    print(f"Merged causal graph: {g.vcount()} nodes, {g.ecount()} edges")

    E = embed_nodes(node_labels)
    print("Computing node similarity matrix ...")
    S = (E @ E.T).astype(np.float32)          # cosine (rows L2-normalised)

    rows = []
    print(f"\n{'seed':>4} {'clusters':>9} {'modularity':>11} {'silhouette':>11} {'cohesion':>9}")
    for s in range(n_seeds):
        part = leidenalg.find_partition(
            g, leidenalg.ModularityVertexPartition, n_iterations=-1, seed=s
        )
        sil, coh = semantic_metrics(S, part.membership)
        rows.append((s, len(set(part.membership)), part.modularity, sil, coh))
        print(f"{s:>4} {rows[-1][1]:>9} {part.modularity:>11.5f} {sil:>11.4f} {coh:>9.4f}")

    mod = np.array([r[2] for r in rows])
    sil = np.array([r[3] for r in rows])
    coh = np.array([r[4] for r in rows])

    def spread(name, x):
        rng = x.max() - x.min()
        rel = rng / abs(x.mean()) if x.mean() else 0.0
        print(f"  {name:11} mean={x.mean():.4f}  min={x.min():.4f}  max={x.max():.4f}"
              f"  range={rng:.4f}  (±{100*rel/2:.1f}% of mean)")

    print("\nSpread across seeds:")
    spread("modularity", mod)
    spread("silhouette", sil)
    spread("cohesion",   coh)

    # Does modularity predict silhouette? If not → modularity is semantics-blind.
    if mod.std() > 1e-9 and sil.std() > 1e-9:
        r = float(np.corrcoef(mod, sil)[0, 1])
        print(f"\nPearson(modularity, silhouette) across seeds: {r:+.3f}")
        print("  ~0 → modularity does NOT track semantic quality (optimisation opportunity).")
    best = max(rows, key=lambda r: r[3])
    worst = min(rows, key=lambda r: r[3])
    print(f"\nBest  silhouette: seed {best[0]} = {best[3]:.4f} (modularity {best[2]:.5f})")
    print(f"Worst silhouette: seed {worst[0]} = {worst[3]:.4f} (modularity {worst[2]:.5f})")
    gain = (best[3] - worst[3])
    print(f"Multi-start gain (best-worst silhouette): {gain:.4f}"
          f"  → picking best of {n_seeds} seeds buys this much semantic quality.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    run(args.seeds)


if __name__ == "__main__":
    main()
