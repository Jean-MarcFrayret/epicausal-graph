#!/bin/bash
# run_instrumented_baselines.sh — camera-ready instrumented reruns, agent-memory corpus.
# Phase A: C1 naive RAG   (chunk index + generation; judging deferred to batch)
# Phase B: C2 parametric  (closed-book generation; judging deferred)
# Phase C: C3 GraphRAG    (full index from scratch through the token-logging proxy)
#
# Conditions run SEQUENTIALLY: Ollama serialises inference, so overlapping
# conditions would pollute each other's wall-clock measurements.
# Every LLM/embedding call is appended to $TOKEN_LOG (JSONL; see src/telemetry.py).
# Resumable: C1/C2 cache per-query; graphrag resumes from its cache.
set -e
set -o pipefail
cd "$(dirname "$0")"

STAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR="$PWD/Concept_Extraction/logs"
export TOKEN_LOG="$LOGDIR/tokens_c8corpus_$STAMP.jsonl"
echo "TOKEN_LOG = $TOKEN_LOG"

phase() { echo ""; echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] $1 ==="; }

phase "Phase A — C1 naive RAG (agent-memory)"
( cd Concept_Extraction && \
  TOKEN_STAGE=C1_c8 .venv/bin/python -u run_drone_baselines.py \
      --condition C1 --corpus c8 --no-judge )

phase "Phase B — C2 parametric (agent-memory)"
( cd Concept_Extraction && \
  TOKEN_STAGE=C2_c8 .venv/bin/python -u run_drone_baselines.py \
      --condition C2 --corpus c8 --no-judge )

phase "Phase C — C3 GraphRAG index (agent-memory, from scratch)"
TOKEN_STAGE=C3_index_c8 python3 Learning_From_Paper/GraphRAG/ollama_proxy.py \
    > "$LOGDIR/proxy_$STAMP.log" 2>&1 &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
sleep 2
( cd Learning_From_Paper && \
  ./graphrag_env/bin/python -m graphrag index --root GraphRAG )

phase "ALL PHASES DONE"
echo "Next: export judge keys, then batch-judge C1/C2 answers and run C3 queries."
