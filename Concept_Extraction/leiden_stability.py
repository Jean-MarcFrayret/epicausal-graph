"""
Leiden stability experiment on the post-reconciliation C8 graph.

Question: now that reconciliation changed the graph, does the Leiden seed matter?
Run Leiden 10x with 10 different seeds on the SAME (merged) causal graph and
measure how much the partitions differ. NO reports are generated.

Metrics (pairwise across the 10 runs):
  * cluster count + modularity spread
  * Adjusted Rand Index (ARI): 1.0 = identical partitions, 0 = chance-level
  * Normalized Mutual Information (NMI): 1.0 = identical, 0 = independent
Both ARI and NMI are computed from the contingency table (no sklearn needed).

Usage:
  python leiden_stability.py            # 10 seeds, merged graph
  python leiden_stability.py --seeds 20
"""
from __future__ import annotations

import argparse
import itertools
import numpy as np

import benchmark_c8 as B


def _contingency(a, b):
    """Contingency table counts between two integer label vectors."""
    a = np.asarray(a); b = np.asarray(b)
    ca = {v: i for i, v in enumerate(np.unique(a))}
    cb = {v: i for i, v in enumerate(np.unique(b))}
    m = np.zeros((len(ca), len(cb)), dtype=np.int64)
    for x, y in zip(a, b):
        m[ca[x], cb[y]] += 1
    return m


def adjusted_rand_index(a, b):
    m = _contingency(a, b)
    n = m.sum()
    if n < 2:
        return 1.0
    comb2 = lambda x: x * (x - 1) / 2
    sum_ij = comb2(m).sum()
    ai = comb2(m.sum(axis=1)).sum()
    bj = comb2(m.sum(axis=0)).sum()
    expected = ai * bj / comb2(n)
    maxidx = (ai + bj) / 2
    if maxidx == expected:
        return 1.0
    return (sum_ij - expected) / (maxidx - expected)


def normalized_mutual_info(a, b):
    m = _contingency(a, b).astype(float)
    n = m.sum()
    pij = m / n
    pi = pij.sum(axis=1, keepdims=True)
    pj = pij.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(pij * np.log(pij / (pi * pj)))
        hi = -np.nansum(pi * np.log(pi))
        hj = -np.nansum(pj * np.log(pj))
    denom = (hi + hj) / 2
    return float(mi / denom) if denom > 0 else 1.0


def run(n_seeds: int):
    import leidenalg

    B._patch_load_merged()
    okus, ckus, eckus, lbl = B.load_all_kus()
    g, node_labels = B.build_graph(okus, ckus, eckus, lbl)
    print(f"Merged causal graph: {g.vcount()} nodes, {g.ecount()} edges\n")

    memberships = []
    print(f"{'seed':>4} {'clusters':>9} {'modularity':>11} {'largest':>8}")
    for s in range(n_seeds):
        part = leidenalg.find_partition(
            g, leidenalg.ModularityVertexPartition, n_iterations=-1, seed=s
        )
        memb = np.array(part.membership)
        memberships.append(memb)
        sizes = np.bincount(memb)
        print(f"{s:>4} {len(set(memb)):>9} {part.modularity:>11.5f} {sizes.max():>8}")

    # pairwise stability
    aris, nmis = [], []
    for i, j in itertools.combinations(range(n_seeds), 2):
        aris.append(adjusted_rand_index(memberships[i], memberships[j]))
        nmis.append(normalized_mutual_info(memberships[i], memberships[j]))
    aris = np.array(aris); nmis = np.array(nmis)

    ncl = [len(set(m)) for m in memberships]
    print(f"\nCluster count:  min={min(ncl)}  max={max(ncl)}  range={max(ncl)-min(ncl)}")
    print(f"\nPairwise partition agreement over {len(aris)} seed-pairs:")
    print(f"  ARI  mean={aris.mean():.4f}  min={aris.min():.4f}  max={aris.max():.4f}  std={aris.std():.4f}")
    print(f"  NMI  mean={nmis.mean():.4f}  min={nmis.min():.4f}  max={nmis.max():.4f}  std={nmis.std():.4f}")

    # per-node stability: fraction of nodes whose cluster co-membership set is
    # identical across all seeds is hard to define directly; ARI summarises it.
    print("\nInterpretation guide: ARI/NMI ≈1.0 → seed irrelevant (stable);")
    print("  ~0.8–0.95 → minor boundary churn; <0.7 → partitions genuinely differ.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    run(args.seeds)


if __name__ == "__main__":
    main()
