# Code Provenance vs. the Reviewed Paper Numbers

This repository holds the **committed HEAD** (`07496dc`, 2026-06-24) of the private
development archive. The reviewed paper's Study-1 numbers (C8d 3.27, benchmark run
2026-06-21→24 at true temp 0) were produced by the working tree of ~2026-06-21/22,
i.e. **before** part of what HEAD contains. Deltas that matter:

## Included at HEAD but NOT in the reviewed run
- **`07496dc` — OKU `properties` flow to the generator and to retrieval embed text**
  (`_oku_context` / `_oku_embed_text` in `benchmark_c8.py`). The reviewed run stored
  properties but never sent them. ⚠️ **Before the camera-ready Study-1 rerun, this
  must be flag-gated (default OFF for condition C8d)** so the rerun reproduces the
  reviewed condition; properties-in-context becomes an explicit ablation if reported.
- `07496dc` — C9 hybrid raw-chunk pool (`--chunks`). Post-submission; used only as
  the context-starvation ablation in the camera-ready, never as the headline system.
- `--corpus` parameterization, resumable set-cover, P#2 resilience (June 24 commits):
  additive/QoL; believed behavior-neutral for C8d — verify during the rerun.

## Deliberately EXCLUDED from this repository (post-submission, uncommitted in archive)
- **Adversarial gleaning** (replacement of `run_audit` in `src/pipeline.py` +
  `prompts/P1c_audit_*.md`). The paper describes the *non-adversarial bounded audit
  loop*, which is what `src/pipeline.py` here contains.
- Section-filter change (100-char → 150-word floor) — same uncommitted batch.
- `C9_direct_syn` / `--no-synthesis` generation path and drone judge-map updates
  (uncommitted diffs to `benchmark_c8.py`, `rejudge_openai.py`,
  `run_drone_graphrag.py`). Lives in the archive working tree; import deliberately
  if/when the ablation set needs it.

## Consequences
1. The KB and benchmark behavior reproducible from this repo ≈ HEAD, which is
   near-but-not-identical to the reviewed run (OKU-properties delta above).
2. All camera-ready numbers will come from instrumented **reruns from this repo**;
   the flag-gating item is a prerequisite tracked in
   `Learning_From_Paper/Paper/REVISION_PLAN.md` (task 4.1) and
   `BENCHMARK_CONDITIONS.md` (to be frozen).
3. The archive's uncommitted work (gleaning, C9_direct_syn) should be committed on a
   branch in the private archive so it is not lost — it is journal-extension material.

## Naming note (audited 2026-07-19)
`run_drone_baselines.py` and `run_drone_graphrag.py` are the **corpus-generic** C1/C2
and C3 runners (they take `--corpus`; "drone" is the phase in which they were
parameterized, and the default corpus tag). They are the runners for the SCM corpus
and the instrumented agent-memory reruns. Rename to `run_baselines.py` /
`run_graphrag.py` in the pre-publication polish pass (also update the reference in
`benchmark_c8.py:797`), NOT before the reruns. `GoldStandard_2602.05665v1.yaml` is the
development-stage extraction gold standard (15/15 recall milestone), read by
`run_experiment.py` — pre-paper QA material, kept deliberately.
