#!/usr/bin/env python3
"""GPT-5.1 second judge over the A2 uniform-weights ablation answers.
Reuses rejudge_openai.judge_openai (same rubric/model path). Writes a NEW file.
Usage: source ~/.epicausal_keys && .venv/bin/python rejudge_a2_gpt.py
"""
import os, yaml, statistics
from pathlib import Path
from openai import OpenAI
import rejudge_openai as R

MODEL = "gpt-5.1"
A2 = "Benchmark/scm_results_setcover_A2uniform.yaml"
REF = "Benchmark_scm/reference_answers.yaml"
OUT = "Benchmark/scm_A2uniform_rejudge_gpt.yaml"

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
refs = yaml.safe_load(Path(REF).read_text())
ans = yaml.safe_load(Path(A2).read_text())["queries"]
out = {}
for qid in sorted(ans):
    r = refs.get(qid, {})
    score, reason = R.judge_openai(client, MODEL, r.get("query", qid),
                                   ans[qid].get("answer", ""), r.get("reference", ""))
    out[qid] = {"quality": score, "reason": reason}
    print(f"  {qid}: {score}")
Path(OUT).write_text(yaml.safe_dump({"model": MODEL, "condition": "C8d_A2uniform",
                                     "queries": out}, sort_keys=False, allow_unicode=True))
vals = [v["quality"] for v in out.values()]
print(f"\nA2 uniform — GPT-5.1 mean = {statistics.mean(vals):.3f} (n={len(vals)}) -> {OUT}")
