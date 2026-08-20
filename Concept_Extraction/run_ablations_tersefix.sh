#!/bin/bash
# Re-run the ablations on the FIXED (tersefix) synthesis at n=33 (PI itch: the
# original ablations up-weighted a BUGGY synthesis relative to the other pools).
# Deltas are vs tersefix (3.273 @ n=33, prior session — cross-session judging,
# but ablation deltas are small/qualitative so this is fine for the check).
#   A1 ecku-off  — zeros ECKU weight -> reports relatively up
#   A2 uniform   — flat pool weights -> reports up for types that normally down-weight
#   C9 +chunks   — dilutes synthesis (redone for consistency)
# A8 (OKU-props) is NOT here — needs a full index rebuild and up-weights OKU, not
# synthesis; run separately if the PI wants it.
cd /Volumes/Mac_Studio_Ext/Repos/epicausal-graph/Concept_Extraction || exit 1
source ~/.epicausal_keys 2>/dev/null
PY=.venv/bin/python
LOG=logs/ablation_tersefix_$(date +%Y%m%d_%H%M%S).log
echo "$LOG" > /tmp/ablation_log.txt
exec > >(tee -a "$LOG") 2>&1
FAILED=()
run_step () { local name="$1"; shift
  echo ""; echo "===== [$(date +%H:%M:%S)] START $name ====="
  if "$@"; then echo "===== [$(date +%H:%M:%S)] DONE $name ====="
  else echo "===== [$(date +%H:%M:%S)] FAILED $name (rc=$?) ====="; FAILED+=("$name"); fi
}

echo "######## ABLATIONS ON FIXED (tersefix) SYNTHESIS, n=33 — START $(date) ########"

# A1 ecku-off on tersefix
run_step gen_A1 $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --setcover-tag tersefix --ecku-off --results-tag A1eckuoff
run_step judge_A1 $PY rejudge_gpt_file.py --answers Benchmark/scm_results_setcover_tersefix_A1eckuoff.yaml --corpus scm --cond tersefix_A1eckuoff --out Benchmark/scm_tersefix_A1eckuoff_rejudge_gpt.yaml

# A2 uniform weights on tersefix
run_step gen_A2 $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --setcover-tag tersefix --uniform-weights
run_step judge_A2 $PY rejudge_gpt_file.py --answers Benchmark/scm_results_setcover_tersefix_A2uniform.yaml --corpus scm --cond tersefix_A2uniform --out Benchmark/scm_tersefix_A2uniform_rejudge_gpt.yaml

# C9 (+chunks) on tersefix — --chunks hard-names the file scm_results_C9.yaml,
# so archive any old one, run, then rename to the tersefix-tagged name.
ARCH="archive/pre_n33_tersefix_$(date +%Y%m%d)"; mkdir -p "$ARCH"
for f in Benchmark/scm_results_C9.yaml Benchmark/scm_C9_rejudge_gpt.yaml; do [ -f "$f" ] && cp "$f" "$ARCH/" && rm -f "$f"; done
run_step gen_C9 $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --setcover-tag tersefix --chunks
[ -f Benchmark/scm_results_C9.yaml ] && mv Benchmark/scm_results_C9.yaml Benchmark/scm_results_setcover_tersefix_C9.yaml
run_step judge_C9 $PY rejudge_gpt_file.py --answers Benchmark/scm_results_setcover_tersefix_C9.yaml --corpus scm --cond tersefix_C9 --out Benchmark/scm_tersefix_C9_rejudge_gpt.yaml

echo ""; echo "######## ABLATIONS COMPLETE $(date) ########"
if [ ${#FAILED[@]} -eq 0 ]; then echo "ALL STEPS OK"; else echo "FAILED STEPS: ${FAILED[*]}"; fi
