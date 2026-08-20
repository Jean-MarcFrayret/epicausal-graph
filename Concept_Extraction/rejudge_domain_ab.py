#!/usr/bin/env python3
"""A/B paired re-judge: does the judge-side domain string move SCM scores?

For every SCM answer (C1/C2/C3/C8d, 25 q each) we re-judge under TWO judge
system prompts that differ ONLY in the domain clause:
  BUGGY   : "...benchmark on AI agent memory."   (what was actually used)
  CORRECT : "...benchmark on supply chain management."
with BOTH judges (Claude sonnet-4-6 @ temp0, GPT-5.1 reasoning path).

Paired per query so treatment(correct) - control(buggy) isolates the domain
effect from judge variance (GPT-5.1 is a nondeterministic reasoning model, so
comparing against the stored scores alone would conflate the two).

Writes Benchmark/scm_domain_ab.yaml incrementally.
"""
import os, re, json, yaml, time, sys
from pathlib import Path
import anthropic
from openai import OpenAI

BUGGY_SYS = """\
You are an impartial evaluator for an AI research benchmark on AI agent memory.
Score the candidate answer against the reference on a scale of 1 to 5:
  5 — Matches or exceeds the reference: correct, complete, clearly stated
  4 — Mostly correct; minor gap or imprecision
  3 — Partially correct; misses important aspects
  2 — Weakly related; significant errors or omissions
  1 — Incorrect, off-topic, contradicts the reference, or admits ignorance
Respond with ONLY a JSON object: {"score": 4, "reason": "one sentence"}"""
CORRECT_SYS = BUGGY_SYS.replace("on AI agent memory.", "on supply chain management.")
assert CORRECT_SYS != BUGGY_SYS and "supply chain management" in CORRECT_SYS

CLAUDE_MODEL = "claude-sonnet-4-6"
GPT_MODEL = "gpt-5.1"
B = Path("Benchmark")
CONDS = {"C1": "scm_results_C1.yaml", "C2": "scm_results_C2.yaml",
         "C3": "scm_results_C3.yaml", "C8d": "scm_results_setcover.yaml"}
OUT = B / "scm_domain_ab.yaml"

acl = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
ocl = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
refs = yaml.safe_load((Path("Benchmark_scm/reference_answers.yaml")).read_text())


def _parse(raw):
    try:
        return float(json.loads(raw)["score"])
    except Exception:
        m = re.search(r'"score"\s*:\s*(\d)', raw or "")
        return float(m.group(1)) if m else None


def judge_claude(sys_prompt, query, cand, ref):
    msg = acl.messages.create(
        model=CLAUDE_MODEL, max_tokens=200, temperature=0.0, system=sys_prompt,
        messages=[{"role": "user", "content":
                   f"QUESTION: {query}\n\nREFERENCE ANSWER:\n{ref}\n\nCANDIDATE ANSWER:\n{cand}"}])
    return _parse(msg.content[0].text.strip())


def judge_gpt(sys_prompt, query, cand, ref):
    user = f"QUESTION: {query}\n\nREFERENCE ANSWER:\n{ref}\n\nCANDIDATE ANSWER:\n{cand}"
    for attempt in ("modern", "legacy"):
        try:
            kw = dict(model=GPT_MODEL, messages=[{"role": "system", "content": sys_prompt},
                                                 {"role": "user", "content": user}])
            if attempt == "modern":
                kw["max_completion_tokens"] = 2000
                kw["response_format"] = {"type": "json_object"}
            else:
                kw["max_tokens"] = 200; kw["temperature"] = 0.0
            resp = ocl.chat.completions.create(**kw)
            return _parse((resp.choices[0].message.content or "").strip())
        except Exception as e:
            if attempt == "legacy":
                print(f"      GPT error: {e.__class__.__name__}", flush=True)
                return None


out = yaml.safe_load(OUT.read_text()) if OUT.exists() else {}
for cond, fn in CONDS.items():
    ans = yaml.safe_load((B / fn).read_text())
    ans = ans.get("queries", ans)
    out.setdefault(cond, {})
    for qid in sorted(ans):
        if qid in out[cond] and all(k in out[cond][qid] for k in
                                    ("cl_buggy", "cl_correct", "gpt_buggy", "gpt_correct")):
            continue
        r = refs.get(qid, {})
        q, ref = r.get("query", qid), r.get("reference", "")
        cand = ans[qid].get("answer", "")
        rec = {
            "cl_buggy":   judge_claude(BUGGY_SYS,   q, cand, ref),
            "cl_correct": judge_claude(CORRECT_SYS, q, cand, ref),
            "gpt_buggy":  judge_gpt(BUGGY_SYS,   q, cand, ref),
            "gpt_correct":judge_gpt(CORRECT_SYS, q, cand, ref),
        }
        out[cond][qid] = rec
        OUT.write_text(yaml.safe_dump(out, sort_keys=False))
        print(f"  {cond} {qid}: cl {rec['cl_buggy']}->{rec['cl_correct']}  "
              f"gpt {rec['gpt_buggy']}->{rec['gpt_correct']}", flush=True)
print("DOMAIN_AB COMPLETE", flush=True)
