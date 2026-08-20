# DECISIONS.md — Locked Design Choices (Concept_Extraction)

> This file records decisions that fork the architecture. Each entry has a date and a rationale.
> Do not change an entry retroactively — add a new one and note what superseded it.

---

## D1 — Retrieval architecture: keep C8d (set-cover syntheses + flat type-routed retrieval) (2026-06-20)

**Choice:** The official retrieval pipeline is **C8d**: the reconciled knowledge base, **set-cover synthesis units** as the prose/context pool, and **flat type-routed multi-pool retrieval** (per-pool global cosine top-k, scaled by a query-type weight vector, plus a small cross-pool consistency bonus). This is the condition reported in the paper (`Learning_From_Paper/Paper/main_v2.tex`, overall 3.27 Claude / 3.35 GPT-5.1; ranking reproduced by a second judge, Spearman ρ=1.00 across conditions, ρ=0.76 at query level).

**What was tried and rejected against it:**
- **C8e — global mean-centering** of all embeddings: −0.12 overall. Dropped (hurt WHY −0.30; helped HOW-SURE +0.20). Centering belongs to the gold/epistemic layer only, never the context layer.
- **C8f — golden retriever** (pure goal-directed graph traversal replacing flat top-k): −0.23. Dropped. Graph-locality sacrifices recall — it missed globally-relevant edges that flat top-k finds (e.g. Q27 missed CKU-0048 @0.81).
- **C8g — golden + local centering** (center only the seed/gold search): wash vs C8f (+0.00). Dropped. Centering the local query does not fix the golden retriever's recall/grounding loss.

**Rationale:** C8d is the simplest condition that wins, and it wins because it never discards a relevant unit for being graph-distant (full global recall). Every more-complex variant either lost recall (golden) or net-zero-shuffled (centering). C8d is mildly tuned to this KB (the per-type weight vectors are hand-set), but it is not heavily overfit.

**Caveat / honesty:** the only query-driven lever in C8d is the **weight vector** — the retrieval *mechanism* is identical across query types; only the pool weights change. This is a real limitation, addressed by the C9 direction (see DISCOVERIES.md, 2026-06-20).

**Superseded:** the orphan "C8 premerge" (3.38) is NOT a baseline — it came from a deleted/unreproducible index built before reconciliation. Do not cite it.

---

## D2 — Canonical clean pipeline: single-source KB, intra-paper dedup in loop, all-layer dedup before anchor (2026-06-21)

**Supersedes the implementation details of D1** (the C8d *condition* — set-cover + flat type-routed retrieval — is unchanged; this fixes how the KB is *built*).

**Choice — the reproducible extraction→benchmark pipeline is now:**
1. **Extraction at true T=0** — `src/ollama_client.py`: `temperature=0`, `seed=0`, `num_ctx=40960`, all under `options` (the earlier temp bug ran everything at qwen3 default 0.6; now fixed). Chunker: `_is_false_heading` + 30K section cap (no silent truncation).
2. **Intra-paper dedup *in the extraction loop*** — after each paper is extracted, `dedup_paper_dir.py` merges near-duplicate KUs (all layers: OKU+CKU+ECKU) *within* that paper, in place, preserving the versioned-OKU format so the suppression base + enrichment keep working. Each paper's KB is clean *before* it becomes the next paper's suppression prior. (Rationale: the suppression/enrichment design handled cross-paper dedup but never intra-paper; ~98% of residual redundancy was intra-paper, worst in paper 1 which has no base.)
3. **Post-hoc reconciliation = single source of truth** — `run_cross_reconcile.py --intra-paper --threshold 0.92` deduplicates **all three layers** (OKU + CKU + ECKU; ECKU text includes `epistemic_relation` so establishes-vs-contests on the same edge are NOT merged) and writes them to **`KnowledgeBase/C8_merged/{OKU,CKU,ECKU}`**, clearing stale files first. Dedup happens **before anchoring**, symmetric across layers.
4. **Anchor the C8_merged edges** (`run_anchor_pass.py --kb-c8-merged` now reads+writes C8_merged, not per-paper).
5. **Everything downstream reads the single source** — `benchmark_c8.py` loader reads OKU+CKU+ECKU from `C8_merged` (no per-paper edge reads, no in-loader dedup; that dead code removed).
6. set-cover syntheses → benchmark (Claude judge) → GPT-5.1 re-judge.

Master script: `run_c8d_clean.sh` (flush → extract+dedup loop → reconcile → resolve → anchor → set-cover → benchmark → both judges). ~12h, resumable per-paper, `caffeinate` + key-format preflight.

**Rationale:** one place (`C8_merged`) holds the deduped, anchored KB; all layers deduped the same way, before anchoring; reproducible and legible when revisited cold. Not needed for the *score* (post-hoc-in-loader gave the same data) — done for **maintainability/reproducibility**, an explicit PI choice accepting the refactor risk.

**Verified before launch (on existing data):** dedup_paper_dir (271→153 OKU on paper 1, format preserved, suppression reads it); reconcile all-layer (1152→572 OKU / 923→474 CKU / 596→305 ECKU → C8_merged); anchor (779 edges anchored in C8_merged); loader (reads 572/474/305 with anchors, adjacency builds).

**Bug history that motivated the extra care:** temp-never-0; stale OKU orphans (reconcile didn't clear output dir); benchmark skip on stale results; missing/typo'd keys; Mac sleep killing unattended runs. All addressed (clearing, key-format preflight, caffeinate).

**Old conditions C0/C4/C4b/C5/C6/C7 and the C8b/c/e/f/g ablations are NOT part of the canonical pipeline** — development-ladder noise. Paper keeps only C1 (Naive RAG), C2 (Parametric), C3 (GraphRAG), C8 (this pipeline).

---

## D2 — GraphRAG (C3) is evaluated in BOTH global and local search modes (2026-06-24)

**Choice:** When benchmarking GraphRAG as a baseline (condition C3), run **both** `graphrag query --method global` (→ C3) **and** `--method local` (→ C3local), as two separate scored conditions — not global alone.

**Why:** GraphRAG's search methods draw from different pools, and they map onto our pipeline's pools:
- **global** = community-reports **only** → the analog of running our pipeline with the synthesis pool alone (most abstracted; no entities, no chunks).
- **local** (`mixed_context.py`) = entities + relationships + community reports + **text-unit chunks** → the direct analog of our **C9 hybrid** (syntheses ≈ reports, KUs ≈ entities/relationships, chunks ≈ text-units).
- (basic = chunks only ≈ naive RAG.)

Running global alone is **not apples-to-apples with C9** (global has no chunks). On a factual corpus a reports-only mode is expected to lose to naive RAG, which tells us little. **Local** is the fair GraphRAG-vs-RAG / GraphRAG-vs-C9 comparison because it includes the raw chunks. Reporting both isolates "abstraction-only GraphRAG" (global) from "multi-pool GraphRAG" (local).

**Note:** our retriever weights pools **per query type** (`POOL_WEIGHTS`); GraphRAG local uses a fixed context budget. So C9 ≈ GraphRAG-local-plus-adaptive-weighting. If C9 ≈ C3local, that's two independent implementations of the same idea converging.

**Implementation:** `run_drone_graphrag.py --method {global,local,both}` (default both); results in `<corpus>_results_C3.yaml` / `<corpus>_results_C3local.yaml`; both registered in `rejudge_openai`.
