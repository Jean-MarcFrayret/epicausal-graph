"""Table 2 of the paper: structural quality of synthesis units.

Computes, with ONE consistent metric across all four grouping methods:
  * semantic cohesion — size-weighted mean intra-group pairwise cosine
  * causal cohesion   — fraction of groups containing >= 1 internal causal edge
                        (CKU/ECKU whose anchored endpoints both fall in the group)

Methods: random partition (floor), Leiden (modularity), spherical k-means
(semantics-only), greedy set-cover (ours, read from the built index).

Usage:  .venv/bin/python compute_table2.py [--seed 8]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import benchmark_c8 as B
from control_semantic_kmeans import embed_nodes, semantic_metrics, spherical_kmeans

SETCOVER_INDEX = "Benchmark/c8_setcover_index.json"


def causal_retention(groups: list[set[str]], edges: list[tuple[str, str]]) -> float:
    """Fraction of ALL causal edges kept INTACT — both endpoints in one group.

    Replaces the earlier "fraction of groups containing >= 1 internal edge",
    which saturates as groups grow: with ~16 concepts per group and ~735 edges
    over ~716 concepts, almost any bag of concepts contains some edge by chance
    (a random partition scored 56% on it, beating Leiden — the metric, not the
    method, was at fault). Retention is size-normalised and cannot be inflated
    by making groups bigger."""
    if not edges:
        return 0.0
    kept = sum(1 for c, e in edges
               if any(c in m and e in m for m in groups))
    return kept / len(edges)


def random_baseline(groups: list[set[str]], all_labels: list[str],
                    edges: list[tuple[str, str]], trials: int = 20,
                    seed: int = 0) -> float:
    """Retention of a random grouping with the SAME size/overlap structure.

    Set-cover units overlap (a concept may appear in several units) while
    Leiden/k-means partition; overlap alone raises retention, so each method is
    compared against chance under its own structure."""
    rng = np.random.default_rng(seed)
    pool = [l.lower() for l in all_labels]
    sizes = [len(g) for g in groups]
    out = []
    for _ in range(trials):
        rand_groups = [set(rng.choice(pool, size=min(sz, len(pool)), replace=False))
                       for sz in sizes]
        out.append(causal_retention(rand_groups, edges))
    return float(np.mean(out))


def _edges_by_label(ckus, eckus, oku_id_to_label) -> list[tuple[str, str]]:
    """Causal edges as (cause_label, effect_label).

    Endpoints resolve through the anchor links written by run_anchor_pass
    (cause_oku_id / possible_cause_oku_id), matching benchmark_c8.build_graph;
    unanchored endpoints fall back to the raw noun phrase."""
    def _res(d, role):
        strong = d.get(f"{role}_oku_id")
        cand = d.get(f"possible_{role}_oku_id")
        if strong and strong in oku_id_to_label:
            return oku_id_to_label[strong]
        if cand and cand in oku_id_to_label:
            return oku_id_to_label[cand]
        return (d.get(role) or "").strip()

    out = []
    for u in list(ckus) + list(eckus):
        c, e = _res(u, "cause"), _res(u, "effect")
        if c and e:
            out.append((c.lower(), e.lower()))
    return out


def _groups_from_membership(labels: list[str], memb) -> list[set[str]]:
    g: dict[int, set[str]] = {}
    for lab, m in zip(labels, memb):
        g.setdefault(int(m), set()).add(lab.lower())
    return list(g.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=8)
    args = ap.parse_args()

    import leidenalg

    B._patch_load_merged()
    okus, ckus, eckus, lbl = B.load_all_kus()
    g, node_labels = B.build_graph(okus, ckus, eckus, lbl)
    oku_id_to_label = {}
    for o in okus:
        oid = o.get("id") or o.get("ku_id")
        lab = (o.get("label") or "").strip()
        if oid and lab:
            oku_id_to_label[oid] = lab
    edges = _edges_by_label(ckus, eckus, oku_id_to_label)
    oku_labels = {(o.get("label") or "").strip().lower() for o in okus}
    # Table 2 is defined "over the reconciled OKU concepts": restrict every
    # method to OKU nodes so Leiden/k-means/set-cover are compared like-for-like
    # (the full graph also contains unanchored cause/effect phrase nodes).
    keep = [i for i, l in enumerate(node_labels) if l.strip().lower() in oku_labels]
    g = g.subgraph(keep)
    node_labels = [node_labels[i] for i in keep]
    print(f"graph: {g.vcount()} OKU nodes, {g.ecount()} edges | causal edges: {len(edges)}")

    E = embed_nodes(node_labels)
    S = (E @ E.T).astype(np.float32)
    n = E.shape[0]
    rows = []

    part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition,
                                    n_iterations=-1, seed=args.seed)
    k = len(set(part.membership))
    _, coh = semantic_metrics(S, part.membership)
    gl = _groups_from_membership(node_labels, part.membership)
    rows.append(("Leiden (modularity)", k, coh, causal_retention(gl, edges),
                 random_baseline(gl, node_labels, edges)))

    rng = np.random.default_rng(0)
    rmemb = rng.integers(0, k, size=n)
    _, coh = semantic_metrics(S, rmemb)
    gr = _groups_from_membership(node_labels, rmemb)
    rows.append(("Random partition", k, coh, causal_retention(gr, edges),
                 random_baseline(gr, node_labels, edges)))

    memb = spherical_kmeans(E, k, restarts=5, seed=1)
    _, coh = semantic_metrics(S, memb)
    gk = _groups_from_membership(node_labels, memb)
    rows.append(("Semantic k-means", k, coh, causal_retention(gk, edges),
                 random_baseline(gk, node_labels, edges)))

    # set-cover units: read the built index; map concepts onto graph nodes
    idx = json.load(open(SETCOVER_INDEX))
    pos = {l.lower(): i for i, l in enumerate(node_labels)}
    sc_groups, sc_cohs, sizes = [], [], []
    for rep in idx["reports"]:
        members = {c.lower() for c in rep.get("concepts", [])}
        sc_groups.append(members)
        ids = [pos[m] for m in members if m in pos]
        if len(ids) >= 2:
            sub = S[np.ix_(ids, ids)]
            iu = np.triu_indices(len(ids), k=1)
            sc_cohs.append(float(sub[iu].mean()))
            sizes.append(len(ids))
    coh_sc = float(np.average(sc_cohs, weights=sizes)) if sc_cohs else 0.0
    rows.append(("EpiCausal (set-cover)", len(sc_groups), coh_sc,
                 causal_retention(sc_groups, edges),
                 random_baseline(sc_groups, node_labels, edges)))

    print(f"\n{'method':26} {'groups':>7} {'cohesion':>9} {'retention':>10} "
          f"{'chance':>8} {'lift':>6}")
    for name, kk, coh, ret, base in rows:
        lift = ret / base if base else float("inf")
        print(f"{name:26} {kk:>7} {coh:>9.3f} {ret*100:>9.1f}% {base*100:>7.1f}% "
              f"{lift:>5.1f}x")


if __name__ == "__main__":
    main()
