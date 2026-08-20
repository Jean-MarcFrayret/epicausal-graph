#!/bin/bash
# run_instrumented_scm.sh — instrumented SCM-corpus baselines (Study 2).
# Phase A: C1 naive RAG  (chunk index + generation, judge deferred)
# Phase B: C2 parametric
# Phase C: C3 GraphRAG   (full index of 21 SCM papers through the logging proxy)
# Sequential on purpose: Ollama serialises inference; overlap pollutes wall-clock.
# NOTE: launch only when Ollama is otherwise idle (agent-memory jobs finished).
set -e
set -o pipefail
cd "$(dirname "$0")"

STAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR="$PWD/Concept_Extraction/logs"
export TOKEN_LOG="$LOGDIR/tokens_scm_$STAMP.jsonl"
echo "TOKEN_LOG = $TOKEN_LOG"

phase() { echo ""; echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] $1 ==="; }

phase "Phase A — C1 naive RAG (SCM)"
( cd Concept_Extraction && \
  TOKEN_STAGE=C1_scm .venv/bin/python -u run_drone_baselines.py \
      --condition C1 --corpus scm --no-judge )

phase "Phase B — C2 parametric (SCM)"
( cd Concept_Extraction && \
  TOKEN_STAGE=C2_scm .venv/bin/python -u run_drone_baselines.py \
      --condition C2 --corpus scm --no-judge )

phase "Phase C — C3 GraphRAG index (SCM, 21 papers, from scratch)"
TOKEN_STAGE=C3_index_scm python3 Learning_From_Paper/GraphRAG_scm/ollama_proxy.py \
    > "$LOGDIR/proxy_scm_$STAMP.log" 2>&1 &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
sleep 2
( cd Learning_From_Paper && \
  ./graphrag_env/bin/python -m graphrag index --root GraphRAG_scm )

phase "ALL SCM PHASES DONE"
echo "Next: SCM reference answers + batch judging; C8 extraction of SCM corpus."
