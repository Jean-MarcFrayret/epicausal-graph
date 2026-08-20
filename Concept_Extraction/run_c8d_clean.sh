#!/bin/bash
# ============================================================================
# C8d CLEAN FULL REBUILD — single source of truth (C8_merged), all layers
# deduped before anchoring, intra-paper dedup in the extraction loop.
#
#   flush
#   for each paper:  extract  ->  dedup_paper_dir (intra, all layers)
#   reconcile --intra-paper   (cross+residual intra, ALL layers -> C8_merged)
#   resolve parents
#   anchor --kb-c8-merged     (anchors C8_merged edges)
#   build set-cover           (reads C8_merged single source)
#   benchmark (Claude)  ->  GPT-5.1 re-judge
#
# Run:
#   export ANTHROPIC_API_KEY=sk-ant-...
#   export OPENAI_API_KEY=sk-proj-...
#   caffeinate -dis nohup ./run_c8d_clean.sh >/dev/null 2>&1 &     # lid OPEN
#   tail -f "$(ls -t logs/c8d_clean_*.log | head -1)"
# ============================================================================
set -euo pipefail
PY=.venv/bin/python
LABEL=c8b_embedding
CORPUS=Corpus
mkdir -p logs
LOG="logs/c8d_clean_$(date '+%Y%m%d_%H%M%S').log"
export TOKEN_LOG="${LOG%.log}.tokens.jsonl"    # per-call tokens in/out + seconds (cost table)
exec > >(tee -a "$LOG") 2>&1
echo "TOKEN_LOG=$TOKEN_LOG"
ts () { date '+%Y-%m-%d %H:%M:%S'; }
_T0=$SECONDS; _LAST=$SECONDS; _PREV=""
step () {
  local now=$SECONDS
  [ -n "$_PREV" ] && printf '    [elapsed] %s took %dm %ds | cumulative %dm\n' \
        "$_PREV" $(( (now-_LAST)/60 )) $(( (now-_LAST)%60 )) $(( (now-_T0)/60 ))
  _LAST=$now; _PREV="$1"
  export TOKEN_STAGE="$(printf '%s' "$1" | tr ' /' '__' | cut -c1-40)"   # per-phase cost attribution
  echo; echo "============================================================"
  echo ">>> $1   START $(ts)"; echo "============================================================"
}

step "PREFLIGHT"
: "${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
[[ "$ANTHROPIC_API_KEY" == sk-ant-* ]] || { echo "ERROR: ANTHROPIC_API_KEY should start sk-ant- (got '${ANTHROPIC_API_KEY:0:6}...')"; exit 1; }
[[ "$OPENAI_API_KEY" == sk-* ]]        || { echo "ERROR: OPENAI_API_KEY should start sk- (got '${OPENAI_API_KEY:0:6}...')"; exit 1; }
curl -sf http://localhost:11434/api/tags >/dev/null || { echo "ERROR: Ollama down"; exit 1; }
test -x "$PY" || { echo "ERROR: $PY not found — wrong directory?"; exit 1; }
for p in 2602.05665v1 Survey_of_Memory_SSRN 2505.00675v3 2512.13564v2 2602.19320v2 2603.07670v1 AI_Memory; do
  test -f "$CORPUS/$p.pdf" || { echo "ERROR: missing $CORPUS/$p.pdf"; exit 1; }
done
echo "Preflight OK. Log: $LOG"

step "FLUSH old artifacts (keeps Corpus/code/ground-truth/gastro/backups)"
if [ "${RESUME:-0}" = "1" ]; then
  echo "RESUME=1 — keeping per-paper KBs/checkpoints; extraction resumes where it stopped."
else
for d in 2602.05665v1 Survey_of_Memory_SSRN 2505.00675v3 2512.13564v2 2602.19320v2 2603.07670v1 AI_Memory; do
  rm -rf "KnowledgeBase/Papers/$d"
done
fi
rm -rf KnowledgeBase/C8_merged
rm -f Benchmark/c8_setcover_index.json Benchmark/c8_results_setcover.yaml
# rejudge_gpt-51.yaml is NOT flushed: it now accumulates C1/C2/C3 GPT scores;
# the rejudge step overwrites the C8d condition entry in place.
rm -f Benchmark/_node_embeddings_cache.pkl
echo "Flushed agent-memory KBs, C8_merged, set-cover index, live results, embedding cache."

# ── KB dir layout (must match run_cross_reconcile.py C8_KB_DIRS) ─────────────
KB1="KnowledgeBase/Papers/2602.05665v1/sections_${LABEL}"
KB2="KnowledgeBase/Papers/Survey_of_Memory_SSRN/incremental_${LABEL}"
KB3="KnowledgeBase/Papers/2505.00675v3/incremental_${LABEL}"
KB4="KnowledgeBase/Papers/2512.13564v2/incremental_${LABEL}"
KB5="KnowledgeBase/Papers/2602.19320v2/incremental_${LABEL}"
KB6="KnowledgeBase/Papers/2603.07670v1/incremental_${LABEL}"

# ── Extraction with intra-paper dedup in the loop ───────────────────────────
step "EXTRACT P1/7  2602.05665v1  (full sections)"
"$PY" run_experiment.py --paper "$CORPUS/2602.05665v1.pdf" --p1 sections --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "$KB1"

step "EXTRACT P2/7  Survey_of_Memory_SSRN"
"$PY" run_experiment.py --paper "$CORPUS/Survey_of_Memory_SSRN.pdf" --incremental --kb "$KB1" --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "$KB2"

step "EXTRACT P3/7  2505.00675v3"
"$PY" run_experiment.py --paper "$CORPUS/2505.00675v3.pdf" --incremental --kb "$KB1" "$KB2" --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "$KB3"

step "EXTRACT P4/7  2512.13564v2"
"$PY" run_experiment.py --paper "$CORPUS/2512.13564v2.pdf" --incremental --kb "$KB1" "$KB2" "$KB3" --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "$KB4"

step "EXTRACT P5/7  2602.19320v2"
"$PY" run_experiment.py --paper "$CORPUS/2602.19320v2.pdf" --incremental --kb "$KB1" "$KB2" "$KB3" "$KB4" --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "$KB5"

step "EXTRACT P6/7  2603.07670v1"
"$PY" run_experiment.py --paper "$CORPUS/2603.07670v1.pdf" --incremental --kb "$KB1" "$KB2" "$KB3" "$KB4" "$KB5" --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "$KB6"

step "EXTRACT P7/7  AI_Memory"
"$PY" run_experiment.py --paper "$CORPUS/AI_Memory.pdf" --incremental --kb "$KB1" "$KB2" "$KB3" "$KB4" "$KB5" "$KB6" --p2 embedding --label "$LABEL"
"$PY" dedup_paper_dir.py "KnowledgeBase/Papers/AI_Memory/incremental_${LABEL}"

# ── Post-hoc reconcile (cross-paper + residual intra, ALL layers) ───────────
step "RECONCILE  (intra+cross, all layers -> C8_merged single source)"
"$PY" run_cross_reconcile.py --intra-paper --threshold 0.92

step "RESOLVE OKU PARENTS"
"$PY" resolve_oku_parents.py

step "ANCHOR PASS  (anchors C8_merged edges)"
"$PY" run_anchor_pass.py --kb-c8-merged

step "BUILD SET-COVER + INDEX  (reads C8_merged single source)"
"$PY" build_setcover_reports.py

step "BENCHMARK C8d  (Claude judge)"
"$PY" benchmark_c8.py --run --use-merged --setcover

step "RE-JUDGE C8d  (GPT-5.1)"
"$PY" rejudge_openai.py --model gpt-5.1 --condition C8d

step "DONE"
printf '\n>>> GRAND TOTAL: %dm   (finished %s)\n' $(( (SECONDS-_T0)/60 )) "$(ts)"
echo "Results: Benchmark/c8_results_setcover.yaml (Claude) + rejudge_gpt-51.yaml (GPT-5.1, C8d)"
echo "Single source KB: KnowledgeBase/C8_merged/{OKU,CKU,ECKU}"
