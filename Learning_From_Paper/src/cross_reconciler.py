"""
Cross-paper OKU reconciliation (Stage 4b — DD-019 extension).

Algorithm (see Design/Design_Decisions.md → DD-031):

  1. Load OKUs from a list of archived Run directories.
  2. Embed each OKU label + definition using nomic-embed-text.
  3. Compute pairwise cosine similarity for CROSS-PAPER pairs only.
  4. Filter by raw similarity threshold (default 0.85).
  5. Compute per-paper frequency vector:
       f[i] = (# papers containing concept i) / (total papers)
     and weight each candidate pair by geometric mean of both frequencies.
  6. Sort candidates by W = S * sqrt(f_a * f_b) descending.
  7. Partition into:
       AUTO zone  : S >= 0.92  → reconcile without asking the user
       REVIEW zone: 0.85 <= S < 0.92  → ask the user (human-in-the-loop)
  8. Write cross_dedup_review_queue.yaml.
  9. Optionally render a similarity heatmap (hierarchical clustering order).

Usage from run.py:
  python run.py --cross-reconcile            # run algorithm, write queue
  python run.py --cross-reconcile --heatmap  # also save heatmap PNG
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import ollama
import yaml

EMBED_MODEL = "nomic-embed-text"

# Similarity thresholds (same convention as reconciler.py)
HIGH_THRESHOLD = 0.92   # auto-reconcile zone
MID_THRESHOLD  = 0.85   # minimum to appear in candidate queue

# Where to write the review queue (relative to the KB root, caller sets it)
CROSS_QUEUE_FILENAME = "cross_dedup_review_queue.yaml"


# ── Data helpers ───────────────────────────────────────────────────────────

def _load_okus_from_run(run_dir: Path) -> list[dict]:
    """Return all OKU dicts from a run directory, with run_dir injected."""
    oku_dir = run_dir / "OKU"
    if not oku_dir.exists():
        return []
    units = []
    for f in sorted(oku_dir.glob("OKU-*.yaml")):
        with open(f, encoding="utf-8") as fh:
            u = yaml.safe_load(fh)
        if u:
            u["_run_dir"] = str(run_dir)
            units.append(u)
    return units


def _paper_from_source(source: str) -> str:
    return source.split(",")[0].strip() if source else "unknown"


def _embed(text: str) -> np.ndarray:
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(resp["embedding"], dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ── Main algorithm ─────────────────────────────────────────────────────────

def run_cross_reconciliation(
    run_dirs: list[Path],
    queue_path: Path,
    heatmap_path: Path | None = None,
    threshold: float = MID_THRESHOLD,
) -> dict:
    """
    Execute the cross-paper OKU reconciliation algorithm.

    Parameters
    ----------
    run_dirs    : list of archived Run directories to compare
    queue_path  : where to write cross_dedup_review_queue.yaml
    heatmap_path: if provided, save a PNG heatmap here

    Returns
    -------
    dict with keys: total_okus, total_pairs, candidates, auto, review
    """

    # ── Step 1: load all OKUs ─────────────────────────────────────────────
    print(f"Loading OKUs from {len(run_dirs)} runs…")
    all_okus: list[dict] = []
    for rd in run_dirs:
        units = _load_okus_from_run(rd)
        print(f"  {rd.name}: {len(units)} OKUs")
        all_okus.extend(units)

    if len(all_okus) < 2:
        print("Not enough OKUs for cross-paper comparison.")
        return {}

    # Attach paper label to each OKU
    for u in all_okus:
        u["_paper"] = _paper_from_source(u.get("source", ""))

    # ── Filter: skip OKUs with NULL/empty definitions ─────────────────────
    # A NULL definition produces a near-zero or degenerate embedding vector
    # that yields spuriously high cosine similarity with other sparse vectors
    # (e.g. "AI Memory. NULL" matches "Latency Budgets. NULL" at 1.0).
    # Such OKUs carry no semantic signal and must be excluded. (DD-034)
    before = len(all_okus)
    all_okus = [
        u for u in all_okus
        if u.get("definition") and u["definition"].strip().upper() not in ("NULL", "")
    ]
    skipped = before - len(all_okus)
    if skipped:
        print(f"  Skipped {skipped} OKUs with NULL/empty definitions.")

    # ── Step 2: embed ─────────────────────────────────────────────────────
    print(f"\nEmbedding {len(all_okus)} OKUs…")
    embeddings: list[np.ndarray] = []
    for i, u in enumerate(all_okus):
        text = f"{u.get('label', '')}. {u.get('definition', '')}".strip()
        embeddings.append(_embed(text))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(all_okus)}")
    print(f"  {len(all_okus)}/{len(all_okus)} — done")

    # ── Step 3: frequency vector ──────────────────────────────────────────
    # f[i] = number of distinct papers in which OKU i's concept appears
    # We use the paper tag as the unit of count.
    # For a single OKU f[i] = 1 by definition; cross-paper anchoring
    # (when the same label appears in multiple papers) would raise this.
    # Here we count label occurrences across papers.
    label_papers: dict[str, set] = defaultdict(set)
    for u in all_okus:
        label_papers[u.get("label", "").lower()].add(u["_paper"])

    total_papers = len(run_dirs)

    def _freq(u: dict) -> float:
        papers = label_papers.get(u.get("label", "").lower(), set())
        return len(papers) / total_papers

    # ── Step 4: pairwise comparison (cross-paper only) ────────────────────
    n = len(all_okus)
    print(f"\nComputing pairwise similarities for {n*(n-1)//2} pairs…")

    candidates = []
    pair_count = 0
    cross_pair_count = 0

    for i in range(n):
        for j in range(i + 1, n):
            pair_count += 1
            u_a = all_okus[i]
            u_b = all_okus[j]

            # Cross-paper only
            if u_a["_paper"] == u_b["_paper"]:
                continue
            cross_pair_count += 1

            sim = _cosine(embeddings[i], embeddings[j])
            if sim < threshold:
                continue

            f_a = _freq(u_a)
            f_b = _freq(u_b)
            weight = math.sqrt(f_a * f_b)
            score = sim * weight

            candidates.append({
                "sim": round(float(sim), 4),
                "weight": round(weight, 4),
                "score": round(score, 4),
                "zone": "auto" if sim >= HIGH_THRESHOLD else "review",
                "oku_a": {
                    "id": u_a.get("id"),
                    "label": u_a.get("label"),
                    "definition": (u_a.get("definition") or "")[:120],
                    "paper": u_a["_paper"],
                    "run": Path(u_a["_run_dir"]).name,
                },
                "oku_b": {
                    "id": u_b.get("id"),
                    "label": u_b.get("label"),
                    "definition": (u_b.get("definition") or "")[:120],
                    "paper": u_b["_paper"],
                    "run": Path(u_b["_run_dir"]).name,
                },
                "decision": None,
                "canonical_label": None,
                "processed": False,
            })

    # Sort by weighted score descending
    candidates.sort(key=lambda x: x["score"], reverse=True)

    auto_count   = sum(1 for c in candidates if c["zone"] == "auto")
    review_count = sum(1 for c in candidates if c["zone"] == "review")

    print(f"\nCross-paper pairs evaluated : {cross_pair_count}")
    print(f"Candidates above threshold  : {len(candidates)}  (threshold={threshold})")
    print(f"  AUTO zone  (S ≥ {HIGH_THRESHOLD})    : {auto_count}")
    print(f"  REVIEW zone ({threshold}–{HIGH_THRESHOLD})  : {review_count}")

    # ── Step 5: write queue ───────────────────────────────────────────────
    queue = {
        "instructions": (
            f"Cross-paper OKU reconciliation queue (threshold={threshold}). "
            f"AUTO zone (sim >= {HIGH_THRESHOLD}): set decision to merge or keep_both. "
            f"REVIEW zone ({threshold}–{HIGH_THRESHOLD}): validate manually. "
            "Decisions: merge (same concept, pick canonical_label) / "
            "keep_both (distinct concepts)."
        ),
        "runs": [rd.name for rd in run_dirs],
        "threshold": threshold,
        "stats": {
            "total_okus": n,
            "cross_pairs_evaluated": cross_pair_count,
            "candidates": len(candidates),
            "auto_zone": auto_count,
            "review_zone": review_count,
        },
        "pairs": candidates,
    }
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue_path, "w", encoding="utf-8") as fh:
        yaml.dump(queue, fh, allow_unicode=True, sort_keys=False, default_flow_style=False)
    print(f"\nQueue written → {queue_path}")

    # ── Step 6: heatmap ───────────────────────────────────────────────────
    if heatmap_path is not None:
        _render_heatmap(all_okus, embeddings, heatmap_path, threshold=threshold)

    return {
        "total_okus": n,
        "total_pairs": pair_count,
        "cross_pairs": cross_pair_count,
        "candidates": len(candidates),
        "auto": auto_count,
        "review": review_count,
    }


# ── Heatmap ────────────────────────────────────────────────────────────────

def _render_heatmap(
    all_okus: list[dict],
    embeddings: list[np.ndarray],
    out_path: Path,
    threshold: float = MID_THRESHOLD,
) -> None:
    """
    Build a similarity heatmap with hierarchical clustering leaf ordering.

    Rows and columns are reordered so that similar OKUs cluster near the
    diagonal. Paper membership is shown as a colour bar on the left margin.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
    except ImportError as e:
        print(f"⚠  Heatmap skipped — missing dependency: {e}")
        print("   pip install matplotlib scipy")
        return

    n = len(all_okus)
    print(f"\nBuilding {n}×{n} similarity matrix for heatmap…")

    # Full similarity matrix (upper triangle → symmetric)
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        S[i, i] = 1.0
        for j in range(i + 1, n):
            s = _cosine(embeddings[i], embeddings[j])
            S[i, j] = s
            S[j, i] = s

    # Hierarchical clustering to reorder leaves
    # Convert similarity to distance for linkage
    dist = squareform(1.0 - np.clip(S, 0, 1))
    Z = linkage(dist, method="average")
    order = leaves_list(Z)

    S_ord = S[np.ix_(order, order)]
    labels_ord = [all_okus[i].get("label", "?")[:30] for i in order]
    papers_ord  = [all_okus[i]["_paper"] for i in order]

    # Map papers to colours
    unique_papers = sorted(set(u["_paper"] for u in all_okus))
    paper_palette = plt.cm.Set2.colors  # type: ignore[attr-defined]
    paper_color   = {p: paper_palette[i % len(paper_palette)]
                     for i, p in enumerate(unique_papers)}

    row_colors = [paper_color[p] for p in papers_ord]

    # ── Plot ──────────────────────────────────────────────────────────────
    fig_size = max(14, n // 8)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # Discrete 4-band colormap: white / yellow / orange / red
    # Bands are relative to the threshold so the heatmap reflects the chosen cutoff.
    # The range [threshold, 1.0] is split into 3 equal bands.
    from matplotlib.colors import BoundaryNorm, ListedColormap
    band = (1.0 - threshold) / 3.0
    b1 = round(threshold,         4)
    b2 = round(threshold + band,  4)
    b3 = round(threshold + 2*band,4)
    cmap_discrete = ListedColormap(["white", "#ffe066", "#ff8800", "#cc0000"])
    bounds = [0.0, b1, b2, b3, 1.001]
    norm = BoundaryNorm(bounds, cmap_discrete.N)
    im = ax.imshow(S_ord, cmap=cmap_discrete, norm=norm, aspect="auto")
    tick_pos = [b1/2, (b1+b2)/2, (b2+b3)/2, (b3+1.0)/2]
    tick_labels = [f"< {b1:.2f}", f"{b1:.2f}–{b2:.2f}", f"{b2:.2f}–{b3:.2f}", f">= {b3:.2f}"]
    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, ticks=tick_pos)
    cbar.ax.set_yticklabels(tick_labels, fontsize=8)
    cbar.set_label("Cosine similarity", fontsize=9)

    # Paper colour bar on left margin
    bar_width = max(2, n // 60)
    for idx, color in enumerate(row_colors):
        ax.add_patch(mpatches.Rectangle(
            (-bar_width - 1, idx - 0.5), bar_width, 1,
            color=color, transform=ax.transData, clip_on=False
        ))

    # Axis labels — only show if n is small enough
    if n <= 80:
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels_ord, rotation=90, fontsize=6)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels_ord, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"OKUs (n={n}, ordered by hierarchical clustering)", fontsize=10)
        ax.set_ylabel(f"OKUs (n={n})", fontsize=10)

    # Legend for paper colours
    patches = [mpatches.Patch(color=paper_color[p], label=p)
               for p in unique_papers]
    ax.legend(handles=patches, loc="upper right", fontsize=8,
              title="Paper", title_fontsize=9,
              bbox_to_anchor=(1.18, 1.0))

    # Threshold legend (text annotation instead of contour)
    ax.text(0.01, 0.99, f"■ auto zone S≥{HIGH_THRESHOLD}   ■ review zone S≥{MID_THRESHOLD}",
            transform=ax.transAxes, fontsize=8, color="white",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#2c3e50", alpha=0.7))

    ax.set_title(
        f"Cross-paper OKU similarity heatmap\n"
        f"{n} OKUs from {len(unique_papers)} papers — "
        f"clustered by average-linkage hierarchical ordering",
        fontsize=11,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Heatmap saved → {out_path}")
