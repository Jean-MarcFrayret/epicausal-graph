#!/bin/bash
# THREE conditions, all fresh at n=33 and judged in ONE contemporaneous session
# (PI decision 2026-08-02), then STOP for results:
#   1. reports-off — clean "no synthesis" floor (no reports pool; not buggy).
#                    FULL fresh re-run (regenerate + re-judge all 33) so the old
#                    25 don't keep stale/old-session judge scores.
#   2. tersefix    — C8d headline with truncation bugs fixed  = the NEW C8d.
#   3. grsyn       — C8d + GraphRAG-style structured reports (bonus arm).
# Head-to-head: tersefix vs reports-off = does the synthesis add value when it
# actually works. Original buggy C8d (3.26, n=25) is NOT re-run (buggy reports);
# it stays as the as-submitted reference.
#
# Prereqs: grsyn + tersefix indexes built; Ollama free; ~/.epicausal_keys sourced.
cd /Volumes/Mac_Studio_Ext/Repos/epicausal-graph/Concept_Extraction || exit 1
source ~/.epicausal_keys 2>/dev/null
PY=.venv/bin/python
LOG=logs/sweep_n33_$(date +%Y%m%d_%H%M%S).log
echo "$LOG" > /tmp/sweep_n33_log.txt
exec > >(tee -a "$LOG") 2>&1

FAILED=()
run_step () { local name="$1"; shift
  echo ""; echo "===== [$(date +%H:%M:%S)] START $name ====="
  if "$@"; then echo "===== [$(date +%H:%M:%S)] DONE $name ====="
  else echo "===== [$(date +%H:%M:%S)] FAILED $name (rc=$?) ====="; FAILED+=("$name"); fi
}

echo "######## n=33 THREE-CONDITION RUN START $(date) ########"

# reports-off: archive the old n=25 files so this is a full fresh n=33 run
ARCH="archive/pre_n33_$(date +%Y%m%d)"; mkdir -p "$ARCH"
for f in Benchmark/scm_results_setcover_reportsoff.yaml Benchmark/scm_reportsoff_rejudge_gpt.yaml; do
  [ -f "$f" ] && cp "$f" "$ARCH/" && rm -f "$f"
done
echo "[reports-off] archived old n=25 files to $ARCH; running fresh"

# ---- Generation (Ollama serial); inline Claude judge; all 33 queries fresh ----
run_step gen_reportsoff $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --reports-off
run_step gen_tersefix   $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --setcover-tag tersefix
run_step gen_grsyn      $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --setcover-tag grsyn

# ---- GPT-5.1 second judge (API); fresh files -> judges all 33 ----
run_step judge_reportsoff $PY rejudge_gpt_file.py --answers Benchmark/scm_results_setcover_reportsoff.yaml --corpus scm --cond C8d_reportsoff --out Benchmark/scm_reportsoff_rejudge_gpt.yaml
run_step judge_tersefix   $PY rejudge_gpt_file.py --answers Benchmark/scm_results_setcover_tersefix.yaml    --corpus scm --cond C8d_tersefix   --out Benchmark/scm_tersefix_rejudge_gpt.yaml
run_step judge_grsyn      $PY rejudge_gpt_file.py --answers Benchmark/scm_results_setcover_grsyn.yaml       --corpus scm --cond C8d_grsyn      --out Benchmark/scm_grsyn_rejudge_gpt.yaml

echo ""; echo "######## RUN COMPLETE $(date) ########"
if [ ${#FAILED[@]} -eq 0 ]; then echo "ALL STEPS OK"; else echo "FAILED STEPS: ${FAILED[*]}"; fi
