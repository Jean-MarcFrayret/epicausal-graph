#!/usr/bin/env python3
"""Generic GPT second-judge over any results file's answers (ablation-friendly).
Reuses rejudge_openai.judge_openai. Writes a NEW file. Never edits inputs.
Usage: source ~/.epicausal_keys && .venv/bin/python rejudge_gpt_file.py \
         --answers Benchmark/scm_results_setcover_A1eckuoff.yaml \
         --cond C8d_A1eckuoff --out Benchmark/scm_A1eckuoff_rejudge_gpt.yaml
"""
import os, yaml, statistics, argparse
from pathlib import Path
from openai import OpenAI
import benchmark_c8 as B
import rejudge_openai as R

ap = argparse.ArgumentParser()
ap.add_argument("--answers", required=True)
ap.add_argument("--ref", default="Benchmark_scm/reference_answers.yaml")
ap.add_argument("--cond", default="cond")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="gpt-5.1")
ap.add_argument("--corpus", default="scm",
                help="judge under this corpus's domain (default scm; use c8 for agent-memory)")
a = ap.parse_args()

# Judge under the right domain: R.judge_openai reads B.JUDGE_SYSTEM, which
# configure_corpus() retargets. Without this the judge silently uses the c8
# ("AI agent memory") domain even for SCM/drone answers.
B.configure_corpus(a.corpus)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
refs = yaml.safe_load(Path(a.ref).read_text())
ans = yaml.safe_load(Path(a.answers).read_text())["queries"]

# Resume: keep already-judged qids (stable across judge-noise), add only new ones.
out = {}
if Path(a.out).exists():
    out = (yaml.safe_load(Path(a.out).read_text()) or {}).get("queries", {})
    print(f"  [resume] {len(out)} already judged")

def _save():
    Path(a.out).write_text(yaml.safe_dump({"model": a.model, "condition": a.cond,
                                           "queries": out}, sort_keys=False, allow_unicode=True))

for qid in sorted(ans):
    if qid in out:
        continue
    r = refs.get(qid, {})
    s, reason = R.judge_openai(client, a.model, r.get("query", qid),
                               ans[qid].get("answer", ""), r.get("reference", ""))
    out[qid] = {"quality": s, "reason": reason}
    print(f"  {qid}: {s}")
    _save()                                     # progressive save (resumable)
vals = [v["quality"] for v in out.values()]
print(f"\n{a.cond} — {a.model} mean = {statistics.mean(vals):.3f} (n={len(vals)}) -> {a.out}")
