#!/bin/bash
# ============================================================================
# run_c8d_clean_SCM.sh — SCM (Study 2) EpiCausal C8d full rebuild.
#
# SEPARATE, SAFE NAMESPACE. This script writes ONLY scm-tagged artifacts:
#     KnowledgeBase/Papers/<paper>/{sections,incremental}_scm   (per-paper KUs)
#     KnowledgeBase/scm_merged/{OKU,CKU,ECKU}                   (merged KB)
#     Benchmark/scm_setcover_index.json                         (set-cover index)
#     Benchmark/scm_setcover_reports.cache.json                 (synthesis cache)
#     Benchmark/scm_results_setcover.yaml                       (C8d answers, Claude)
#     Benchmark/scm_index.json                                  (retrieval index)
# It NEVER touches C8_merged, c8_* files, or the SCM baselines (scm_results_C1/C2).
# A safety assertion below hard-aborts if any target is not scm-namespaced.
#
# Chain (mirrors run_c8d_clean.sh, all paths swapped to the scm namespace):
#   flush(scm only) -> for each paper: extract -> dedup
#                   -> reconcile (--out scm_merged)
#                   -> resolve parents (--merged-dir scm_merged)   [needs the patch]
#                   -> anchor (--merged-dir scm_merged)
#                   -> build set-cover (--corpus scm)
#                   -> benchmark C8d (--corpus scm, Claude judge)
#                   -> GPT-5.1 re-judge (--corpus scm --condition C8d)
#
# LOGGING: TOKEN_LOG (per-call in/out tokens + seconds, tagged by TOKEN_STAGE)
#          + a human log with per-phase wall-clock.
#
# ---------------------------------------------------------------------------
# HOW TO RUN (guarded on purpose — will NOT run without RUN=1):
#   Preview what it will do (safe, no writes):   ./run_c8d_clean_SCM.sh
#   Smoke test on the first 5 papers:            RUN=1 SMOKE=5 ./run_c8d_clean_SCM.sh
#   Continue 6->21 after a good smoke (resume):  RUN=1 RESUME=1 caffeinate -dis ./run_c8d_clean_SCM.sh
#   Full 21-paper build from scratch:            RUN=1 caffeinate -dis ./run_c8d_clean_SCM.sh
# NOTE: extraction is incremental (papers 1..N-1 checkpoints are reused on RESUME);
#       reconcile / set-cover / benchmark are whole-corpus and re-run over all papers.
#
# ⚠️ PI ACTION REQUIRED before the full run:
#   1. CONFIRM / REORDER the PAPERS list below — incremental extraction order
#      affects reconciliation. The order here is a PROPOSAL, not validated.
#   2. Run the SMOKE test (RUN=1 SMOKE=5) and eyeball 5 papers end-to-end first.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
LABEL=scm                              # run dirs => sections_scm / incremental_scm
CORPUS=Corpus/SCM
MERGED=KnowledgeBase/scm_merged
BENCH=Benchmark

# ── PAPERS in incremental extraction order: CHRONOLOGICAL by journal ─────────
# publication year, oldest first (PI decision 2026-07-27). Year read from each
# PDF's front matter; see the session notes for the evidence line per paper.
# NOTE: Cachon/Randall/Schmidt is ordered by its journal year 2007 (M&SOM);
#       the PDF in the corpus is the April-2005 working-paper version.
PAPERS=(
  "Lee, HL, Billington, C"                        # 1992  Pitfalls & Opportunities (Sloan Mgmt Rev)
  "Lee, HL,Padmanabhan, V, Whang, S"              # 1997  The Bullwhip Effect (Sloan Mgmt Rev)
  "Lee, H, Whang, S"                              # 1999  Decentralized multi-echelon (Mgmt Sci 45)
  "de Kok, AG, Fransoo, JC"                       # 2003  SC operations planning (Handbooks OR/MS v11)
  "Fleischmann, B, Meyr"                          # 2003  Planning hierarchy / APS (Handbooks OR/MS v11)
  "Cachon, GP"                                    # 2003  SC coordination w/ contracts (Handbooks OR/MS v11)
  "Swaminathan, JM, Lee, HL"                      # 2003  Design for postponement (Handbooks OR/MS v11)
  "Christopher, M, Peck, H"                       # 2004  Building the resilient SC (Int J Logistics Mgmt 15)
  "Gunasekaran, A, Patel, C, McGaughey, RE"       # 2004  SC performance measures (Int J Prod Econ 87)
  "Cachon, GP, Randall, T, Schmidt, GM"           # 2007  In search of the bullwhip (M&SOM 9) [PDF=2005 wp]
  "Carter, CR, Rogers, DS"                        # 2008  Sustainable SCM framework (IJPDLM 38)
  "Seuring, S, & Müller, M"                       # 2008  Sustainable SCM review (J Cleaner Prod 16)
  "Peidro, D, Mula, J, Raúl Poler, R, Lario, FC"  # 2009  SC planning under uncertainty (IJAMT 43) [online 2008]
  "Bray, RL, Mendelson, H"                        # 2012  Bullwhip / info transmission (Mgmt Sci 58)
  "Wang, X, Disney, SM"                           # 2016  Bullwhip review (Eur J Oper Res 250) [online 2015]
  "Dolgui, A, Ivanov, D, Sethi, S, Sokolov, B"    # 2019  Optimal-control scheduling in SC (Int J Prod Res 57)
  "Sarkis, J, Santibanez Gonzalez, ED, Koh, SCL"  # 2019  Sustainable SC (Int J Prod Econ 217)
  "Choudhury, TT"                                 # 2020  (Prod Planning & Control 31)
  "Pournader, M, Kach, A, Talluri, S"             # 2020  SC risk review (Decision Sciences 51)
  "Gurtu, A, Johny, J"                            # 2021  SC risk review (Logistics, MDPI)
  "Younis, H, Wuni, IY"                           # 2023  Industry-4.0 in SCM (Heliyon 9)
)

# ── Safety: refuse to run unless targets are scm-namespaced ─────────────────
case "$MERGED" in *scm_merged) ;; *) echo "SAFETY ABORT: MERGED='$MERGED' is not scm-namespaced"; exit 1;; esac
if [ "${RUN:-0}" != "1" ]; then
  echo "DRY PREVIEW (set RUN=1 to execute). This build would:"
  echo "  papers   : ${#PAPERS[@]}   (SMOKE=${SMOKE:-off} would limit this)"
  echo "  extract  -> KnowledgeBase/Papers/<paper>/{sections,incremental}_$LABEL"
  echo "  merge    -> $MERGED/{OKU,CKU,ECKU}"
  echo "  setcover -> $BENCH/scm_setcover_index.json"
  echo "  answers  -> $BENCH/scm_results_setcover.yaml  (+ GPT rejudge, C8d)"
  echo "  FLUSH (scm only): $MERGED, per-paper *_$LABEL dirs, scm_setcover_*, scm_results_setcover.yaml"
  echo "  PRESERVES: C8_merged, c8_*, scm_results_C1/C2.yaml, GraphRAG_scm/output"
  echo
  echo "⚠️  Confirm the PAPERS order, then: RUN=1 SMOKE=5 ./run_c8d_clean_SCM.sh   (smoke test)"
  exit 0
fi

# Optionally limit to the first SMOKE papers for a smoke test
if [ -n "${SMOKE:-}" ]; then
  PAPERS=( "${PAPERS[@]:0:$SMOKE}" )
  echo "SMOKE MODE: only the first ${#PAPERS[@]} paper(s) will be processed."
fi

source ~/.epicausal_keys               # ANTHROPIC_API_KEY + OPENAI_API_KEY (for the judges)
mkdir -p logs
STAMP=$(date '+%Y%m%d_%H%M%S')
LOG="logs/c8d_scm_${STAMP}.log"
export TOKEN_LOG="$PWD/logs/tokens_c8d_scm_${STAMP}.jsonl"   # per-call tokens in/out + seconds
exec > >(tee -a "$LOG") 2>&1
ts () { date '+%Y-%m-%d %H:%M:%S'; }
_T0=$SECONDS; _LAST=$SECONDS; _PREV=""
step () {
  local now=$SECONDS
  [ -n "$_PREV" ] && printf '    [elapsed] %s took %dm %ds | cumulative %dm\n' \
        "$_PREV" $(((now-_LAST)/60)) $(((now-_LAST)%60)) $(((now-_T0)/60))
  _LAST=$now; _PREV="$1"
  echo; echo "============================================================"
  echo ">>> $1   START $(ts)"; echo "============================================================"
}

step "PREFLIGHT"
: "${ANTHROPIC_API_KEY:?Set via ~/.epicausal_keys}"
: "${OPENAI_API_KEY:?Set via ~/.epicausal_keys}"
[[ "$ANTHROPIC_API_KEY" == sk-ant-* ]] || { echo "ERROR: ANTHROPIC_API_KEY malformed"; exit 1; }
[[ "$OPENAI_API_KEY" == sk-* ]]        || { echo "ERROR: OPENAI_API_KEY malformed"; exit 1; }
curl -sf http://localhost:11434/api/tags >/dev/null || { echo "ERROR: Ollama down"; exit 1; }
test -x "$PY" || { echo "ERROR: $PY not found — wrong directory?"; exit 1; }
for p in "${PAPERS[@]}"; do
  test -f "$CORPUS/$p.pdf" || { echo "ERROR: missing $CORPUS/$p.pdf"; exit 1; }
done
echo "Preflight OK. ${#PAPERS[@]} papers. Log: $LOG   TOKEN_LOG: $TOKEN_LOG"

step "FLUSH (scm namespace only — Study-1 and baselines untouched)"
if [ "${RESUME:-0}" = "1" ]; then
  echo "RESUME=1 — keeping per-paper KBs; extraction resumes where it stopped."
else
  for p in "${PAPERS[@]}"; do
    pdir="${p// /_}"   # storage.py names the run dir with spaces -> underscores
    rm -rf "KnowledgeBase/Papers/$pdir/sections_$LABEL" "KnowledgeBase/Papers/$pdir/incremental_$LABEL"
  done
fi
rm -rf "$MERGED"
rm -f "$BENCH/scm_setcover_index.json" "$BENCH/scm_setcover_reports.cache.json" \
      "$BENCH/scm_results_setcover.yaml" "$BENCH/scm_index.json"
echo "Flushed scm_merged, per-paper *_$LABEL dirs, scm set-cover index/cache, scm C8d results."

# ── Extraction with intra-paper dedup, incremental KB accumulation ──────────
KBS=()
i=0
for p in "${PAPERS[@]}"; do
  n=$((i+1))
  pdir="${p// /_}"   # storage.py names the run dir with spaces -> underscores
  export TOKEN_STAGE="C8d_extract_${n}_scm"
  if [ "$i" -eq 0 ]; then
    step "EXTRACT $n/${#PAPERS[@]}  $p  (full sections)"
    "$PY" run_experiment.py --paper "$CORPUS/$p.pdf" --p1 sections --p2 embedding --label "$LABEL"
    rundir="KnowledgeBase/Papers/$pdir/sections_$LABEL"
  else
    step "EXTRACT $n/${#PAPERS[@]}  $p  (incremental)"
    "$PY" run_experiment.py --paper "$CORPUS/$p.pdf" --incremental --kb "${KBS[@]}" --p2 embedding --label "$LABEL"
    rundir="KnowledgeBase/Papers/$pdir/incremental_$LABEL"
  fi
  # Loud guard: a path mismatch must fail here, not silently no-op the dedup.
  test -d "$rundir" || { echo "ERROR: expected run dir missing after extraction: $rundir"; exit 1; }
  "$PY" dedup_paper_dir.py "$rundir"
  KBS+=( "$rundir" )
  i=$n
done

step "RECONCILE (intra+cross, all layers -> scm_merged)"
export TOKEN_STAGE="C8d_reconcile_scm"
"$PY" run_cross_reconcile.py --corpus "$LABEL" --out "$MERGED" --intra-paper --threshold 0.92

step "RESOLVE OKU PARENTS (scm_merged)"
export TOKEN_STAGE="C8d_resolve_scm"
"$PY" resolve_oku_parents.py --merged-dir "$MERGED"

step "ANCHOR PASS (scm_merged edges)"
export TOKEN_STAGE="C8d_anchor_scm"
"$PY" run_anchor_pass.py --merged-dir "$MERGED"

step "BUILD SET-COVER + INDEX (--corpus scm)"
export TOKEN_STAGE="C8d_setcover_scm"
"$PY" build_setcover_reports.py --corpus "$LABEL"

step "BENCHMARK C8d (--corpus scm, Claude judge)"
export TOKEN_STAGE="C8d_query_scm"
"$PY" benchmark_c8.py --corpus "$LABEL" --run --use-merged --setcover

step "RE-JUDGE C8d (GPT-5.1, --corpus scm)"
export TOKEN_STAGE="C8d_rejudge_scm"
"$PY" rejudge_openai.py --corpus "$LABEL" --model gpt-5.1 --condition C8d

step "DONE"
printf '\n>>> GRAND TOTAL: %dm   (finished %s)\n' $(((SECONDS-_T0)/60)) "$(ts)"
echo "Merged KB : $MERGED/{OKU,CKU,ECKU}"
echo "Answers   : $BENCH/scm_results_setcover.yaml (Claude) + GPT rejudge (C8d)"
echo "Token log : $TOKEN_LOG"
