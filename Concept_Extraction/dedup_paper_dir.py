"""
Per-paper, all-layer, IN-PLACE, format-preserving intra-paper dedup.

Merges near-duplicate KUs WITHIN a single extraction run dir (intra-paper),
editing files in place and PRESERVING the run-dir format so the incremental
suppression base (load_kb_entries) and enrichment (append_oku_version) keep
working:
  * OKU: keep the richest survivor in VERSIONED format; fold each near-dup's
    definition in as an extra version; delete the loser files.
  * CKU/ECKU: flat files — keep the richest (longest mechanism), delete dups.
    ECKU text includes epistemic_relation so different stances on the same
    cause->effect (establishes vs contests) are NOT merged.

Called once per paper, right after extraction, before that paper's dir becomes
the suppression base for the next paper.

Usage:
  python dedup_paper_dir.py <run_dir> [--threshold 0.92]
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.recognition import _embed

THRESHOLD = 0.92


def _oku_label_def(d: dict) -> tuple[str, str]:
    label = d.get("label", "")
    if d.get("versions"):
        defn = ""
        for v in d["versions"]:
            defn = v.get("definition") or v.get("updated_definition") or defn
        return label, defn
    return label, d.get("definition", "")


def _components(texts: list[str], threshold: float) -> dict[int, list[int]]:
    n = len(texts)
    E = np.array([_embed(t) for t in texts], dtype=np.float32)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    S = E @ E.T
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in np.argwhere(np.triu(S, 1) >= threshold):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[ri] = rj
    comp = defaultdict(list)
    for i in range(n):
        comp[find(i)].append(i)
    return comp


def _dedup_oku(oku_dir: Path, threshold: float) -> int:
    files = sorted(oku_dir.glob("*.yaml"))
    if len(files) < 2:
        return 0
    docs = [yaml.safe_load(f.read_text()) or {} for f in files]
    texts = [f"{l}. {d}".strip() for (l, d) in (_oku_label_def(x) for x in docs)]
    comp = _components(texts, threshold)

    removed = 0
    for idxs in comp.values():
        if len(idxs) < 2:
            continue
        def _rich(i):
            nv = len(docs[i].get("versions") or [1])
            _, df = _oku_label_def(docs[i])
            return nv * 100000 + len(df)
        w = max(idxs, key=_rich)
        winner = docs[w]
        if "versions" not in winner:           # migrate flat -> versioned in memory
            kid = winner.get("ku_id") or files[w].stem
            lab = winner.get("label", "")
            rest = {k: v for k, v in winner.items() if k not in ("ku_id", "label")}
            winner = {"ku_id": kid, "label": lab, "versions": [{"version": 1, **rest}]}
        for i in idxs:
            if i == w:
                continue
            _, ldef = _oku_label_def(docs[i])
            if ldef:
                winner["versions"].append({
                    "version": len(winner["versions"]) + 1,
                    "definition": ldef,
                    "merged_from": docs[i].get("label", ""),
                })
            files[i].unlink(); removed += 1
        files[w].write_text(yaml.dump(winner, allow_unicode=True, sort_keys=False))
    return removed


def _dedup_edges(edge_dir: Path, with_epistemic: bool, threshold: float) -> int:
    files = sorted(edge_dir.glob("*.yaml"))
    if len(files) < 2:
        return 0
    docs = [yaml.safe_load(f.read_text()) or {} for f in files]
    def _txt(d):
        t = f"{d.get('cause','')} -> {d.get('relation_type','')} -> {d.get('effect','')}"
        if with_epistemic:
            t += f". confidence: {d.get('epistemic_relation','')}"
        if d.get("mechanism"):
            t += f". {d['mechanism']}"
        return t.strip()
    comp = _components([_txt(d) for d in docs], threshold)

    removed = 0
    for idxs in comp.values():
        if len(idxs) < 2:
            continue
        w = max(idxs, key=lambda i: len(docs[i].get("mechanism") or ""))
        for i in idxs:
            if i != w:
                files[i].unlink(); removed += 1
    return removed


def dedup_run_dir(run_dir, threshold: float = THRESHOLD) -> tuple[int, int, int]:
    run_dir = Path(run_dir)
    o = _dedup_oku(run_dir / "OKU", threshold) if (run_dir / "OKU").exists() else 0
    c = _dedup_edges(run_dir / "CKU", False, threshold) if (run_dir / "CKU").exists() else 0
    e = _dedup_edges(run_dir / "ECKU", True, threshold) if (run_dir / "ECKU").exists() else 0
    print(f"  intra-paper dedup [{run_dir.name}]: -{o} OKU, -{c} CKU, -{e} ECKU")
    return o, c, e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()
    dedup_run_dir(args.run_dir, args.threshold)
