#!/usr/bin/env python3
"""Measure the REAL per-query generator context (synthesize / generate_epistemic input)
via Ollama prompt_eval_count (num_predict=1, so ~no generation). Corrects the reported
context_tokens, which counted only the final answer call and omitted synthesize().

Usage: source ~/.epicausal_keys && .venv/bin/python measure_real_context.py \
         --results Benchmark/scm_results_setcover.yaml --index Benchmark/scm_setcover_index.json \
         --label SCM
"""
import json, yaml, statistics, argparse, requests
OLLAMA = "http://localhost:11434/api/chat"; MODEL = "gemma4:31b"
REG = {"DEFINITIONAL":"Focus on definitions, IS-A relationships, distinguishing properties.","COMPARATIVE":"Focus on similarities, differences, relational contrasts.","MECHANISTIC":"Focus on causal chains, mechanisms, process steps.","ENUMERATIVE":"Produce a structured enumeration of the relevant items.","EPISTEMIC":"Focus on confidence levels and epistemic qualifications.","FIELD-LEVEL":"Synthesize the overall landscape: themes, consensus, open questions.","EXPLORATORY":"Cover the concept space broadly, highlighting key connections.","RELATIONAL":"Map the concept and its neighbors: parents, children, causes, effects."}

def real_tokens(messages):
    r = requests.post(OLLAMA, json={"model": MODEL, "messages": messages,
                      "think": False, "options": {"temperature": 0.0, "num_predict": 1}, "stream": False}, timeout=300)
    r.raise_for_status()
    return r.json().get("prompt_eval_count", 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--index", required=True)
    ap.add_argument("--label", default="corpus")
    a = ap.parse_args()
    idx = json.load(open(a.index)); res = yaml.safe_load(open(a.results))["queries"]
    CTX = {}
    for pool in ("okus","ckus","eckus"):
        for it in idx[pool]:
            CTX[("oku" if pool=="okus" else "cku" if pool=="ckus" else "ecku", it["item_id"])] = it["context"]
    for rep in idx["reports"]:
        CTX[("reports", rep["report_id"])] = rep["text"]

    reported, realv = [], []
    print(f"=== {a.label}: real generator-context tokens (Ollama prompt_eval_count) ===")
    for qid in sorted(res):
        d = res[qid]; qt = d["profile_type"]
        retr = [{"pool":r["pool"],"item_id":r["id"],"context":CTX.get((r["pool"],r["id"]),"")} for r in d["retrieved"]]
        if qt == "EPISTEMIC":
            src = "\n".join(f"[{c['pool'].upper()} — {c['item_id']}]\n{c['context']}\n" for c in retr).strip()
            system = ("You are evaluating the strength of evidence in a scientific literature KB on "
                      "supply chain management. Enumerate every confidence qualification in the sources "
                      "(relation type, epistemic confidence, basis). Then give an overall verdict on "
                      "the strength of evidence. If sources are thin, say so. Use ONLY the sources.")
            msgs = [{"role":"system","content":system}, {"role":"user","content":f"SOURCES:\n{src}\n\nQUESTION: {d['text']}"}]
        else:
            register = REG.get(qt, "")
            scope = "Write a detailed synthesis (3–5 sentences)."
            src = "\n".join(f"[Source {i} — {c['pool'].upper()}]\n{c['context']}\n" for i,c in enumerate(retr,1)).strip()
            prompt = (f"You are a research briefing assistant. Rewrite the provided sources into a "
                      f"coherent briefing answering the question. Use ONLY the sources — no outside knowledge.\n\n"
                      f"QUESTION: {d['text']}\n\nQUERY TYPE: {qt} | GRANULARITY: BROAD\n"
                      f"REGISTER: {register}\n{scope}\n\nSOURCES:\n{src}\n\n"
                      f"Write the briefing now. Address the question directly. Weave content into prose.")
            msgs = [{"role":"user","content":prompt}]
        rt = real_tokens(msgs); rep = d.get("context_tokens")
        reported.append(rep); realv.append(rt)
        print(f"  {qid} {qt:12} reported={rep:>5}  REAL={rt:>5}")
    print(f"\n{a.label} MEAN reported context_tokens = {statistics.mean(reported):.0f}")
    print(f"{a.label} MEAN REAL generator context   = {statistics.mean(realv):.0f}")
    print(f"{a.label} undercount factor = {statistics.mean(realv)/statistics.mean(reported):.1f}x")

if __name__ == "__main__":
    main()
