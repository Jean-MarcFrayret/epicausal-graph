#!/bin/bash
# FULL A4/A5 sensitivity sweep (PI: do it properly, ~24h is fine).
# 4 brackets, each a full pipeline re-run on the FIXED (tersefix) synthesis,
# fully isolated, with per-run time + token logs (PI wants the raw data):
#   A5 reconciliation: 0.88, 0.96   (center 0.92 = existing tersefix baseline)
#   A4 anchor:         0.75, 0.85   (center 0.80 = existing tersefix baseline)
# Production scm_merged/ is never touched (tagged KB dirs). Benchmarks read pools
# from each bracket's self-contained index. Continues past a failed bracket.
cd /Volumes/Mac_Studio_Ext/Repos/epicausal-graph/Concept_Extraction || exit 1
source ~/.epicausal_keys 2>/dev/null
PY=.venv/bin/python
SWEEPLOG=logs/A4A5_sweep_$(date +%Y%m%d_%H%M%S).log
echo "$SWEEPLOG" > /tmp/a4a5_log.txt
exec > >(tee -a "$SWEEPLOG") 2>&1
FAILED=()
step () { local name="$1"; shift
  echo ""; echo "----- [$(date +%H:%M:%S)] $name -----"
  if "$@"; then echo "----- [$(date +%H:%M:%S)] OK $name -----"
  else echo "----- [$(date +%H:%M:%S)] FAIL $name (rc=$?) -----"; FAILED+=("$name"); fi
}

# $1 = tag (recon088 / anchor075)   $2 = KB dir
bench_and_judge () {
  local tag="$1" kb="$2"
  step "build_${tag}"  env TOKEN_LOG="logs/tok_${tag}_build.jsonl"  TOKEN_STAGE="build_${tag}" \
       $PY build_setcover_reports.py --corpus scm --tersefix --merged-dir "$kb" --tag "$tag"
  step "bench_${tag}"  env TOKEN_LOG="logs/tok_${tag}_bench.jsonl"  TOKEN_STAGE="bench_${tag}" \
       $PY benchmark_c8.py --run --use-merged --setcover --corpus scm --setcover-tag "$tag"
  step "judge_${tag}"  $PY rejudge_gpt_file.py --answers "Benchmark/scm_results_setcover_${tag}.yaml" \
       --corpus scm --cond "$tag" --out "Benchmark/scm_${tag}_rejudge_gpt.yaml"
}

echo "######## A4/A5 SWEEP START $(date) ########"

# ---- A5 reconciliation brackets ----
for t in 0.88 0.96; do
  tag="recon${t/./}"; kb="KnowledgeBase/scm_merged_${tag}"
  step "reconcile_${tag}"  $PY run_cross_reconcile.py --corpus scm --threshold "$t" --out "$kb"
  step "anchor_${tag}"     env ANCHOR_STRONG=0.80 $PY run_anchor_pass.py --merged-dir "$kb"
  bench_and_judge "$tag" "$kb"
done

# ---- A4 anchor brackets (copy the reconciled-at-0.92 production KB, re-anchor) ----
for a in 0.75 0.85; do
  tag="anchor${a/./}"; kb="KnowledgeBase/scm_merged_${tag}"
  step "copy_${tag}"    cp -r KnowledgeBase/scm_merged "$kb"
  step "anchor_${tag}"  env ANCHOR_STRONG="$a" $PY run_anchor_pass.py --merged-dir "$kb"
  bench_and_judge "$tag" "$kb"
done

echo ""; echo "######## A4/A5 SWEEP COMPLETE $(date) ########"
if [ ${#FAILED[@]} -eq 0 ]; then echo "ALL STEPS OK"; else echo "FAILED STEPS: ${FAILED[*]}"; fi
