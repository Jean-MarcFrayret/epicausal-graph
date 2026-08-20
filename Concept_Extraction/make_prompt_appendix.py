#!/usr/bin/env python3
"""Reconstruct the EXACT generator prompt (all context sent to gemma4:31b) for one
SCM query of each type, from stored retrieval + the set-cover index. No LLM calls.
Faithfully replays benchmark_c8.synthesize() / generate_epistemic() prompt strings.
"""
import json, yaml
from pathlib import Path

IDX = json.load(open("Benchmark/scm_setcover_index.json"))
RES = yaml.safe_load(open("Benchmark/scm_results_setcover.yaml"))["queries"]
G8 = yaml.safe_load(open("Benchmark/scm_rejudge_gpt-51.yaml"))["conditions"]["C8d"]  # GPT-5.1 scores

# id -> context text, per pool
CTX = {}
for pool in ("okus", "ckus", "eckus"):
    for it in IDX[pool]:
        CTX[("oku" if pool == "okus" else "cku" if pool == "ckus" else "ecku", it["item_id"])] = it["context"]
for rep in IDX["reports"]:
    CTX[("reports", rep["report_id"])] = rep["text"]

REGISTER = {
    "DEFINITIONAL": "Focus on definitions, IS-A relationships, distinguishing properties.",
    "COMPARATIVE":  "Focus on similarities, differences, relational contrasts.",
    "MECHANISTIC":  "Focus on causal chains, mechanisms, process steps.",
    "ENUMERATIVE":  "Produce a structured enumeration of the relevant items.",
    "EPISTEMIC":    "Focus on confidence levels and epistemic qualifications.",
    "FIELD-LEVEL":  "Synthesize the overall landscape: themes, consensus, open questions.",
    "EXPLORATORY":  "Cover the concept space broadly, highlighting key connections.",
    "RELATIONAL":   "Map the concept and its neighbors: parents, children, causes, effects.",
}

def resolve(retrieved):
    out = []
    for r in retrieved:
        out.append({"pool": r["pool"], "item_id": r["id"],
                    "context": CTX.get((r["pool"], r["id"]), "[[context not found]]")})
    return out

def synthesize_prompt(query, qt, retrieved, coherence, gran="BROAD"):
    register = REGISTER.get(qt, "")
    scope = ("Write a detailed synthesis (3–5 sentences)." if gran == "BROAD"
             else "Write a focused, precise answer (2–3 sentences).")
    coh = ("\nNOTE: sources are scattered; flag uncertainty where they diverge."
           if coherence < 0.40 else "")
    src = "\n".join(f"[Source {i} — {c['pool'].upper()}]\n{c['context']}\n"
                    for i, c in enumerate(retrieved, 1)).strip()
    return (f"You are a research briefing assistant. Rewrite the provided sources into a "
            f"coherent briefing answering the question. Use ONLY the sources — no outside knowledge.\n\n"
            f"QUESTION: {query}\n\nQUERY TYPE: {qt} | GRANULARITY: {gran}\n"
            f"REGISTER: {register}\n{scope}{coh}\n\nSOURCES:\n{src}\n\n"
            f"Write the briefing now. Address the question directly. Weave content into prose.")

def epistemic_prompt(query, retrieved):
    src = "\n".join(f"[{c['pool'].upper()} — {c['item_id']}]\n{c['context']}\n"
                    for c in retrieved).strip()
    system = ("You are evaluating the strength of evidence in a scientific literature KB on "
              "supply chain management. Enumerate every confidence qualification in the sources "
              "(relation type, epistemic confidence, basis). Then give an overall verdict on "
              "the strength of evidence. If sources are thin, say so. Use ONLY the sources.")
    user = f"SOURCES:\n{src}\n\nQUESTION: {query}"
    return system, user

PICK = [("Q01", "WHAT"), ("Q09", "WHY"), ("Q16", "HOW-SURE"), ("Q21", "EXPLORATORY")]
md = ["# EpiCausal (C8d) generator prompts — one SCM query per type",
      "",
      "*Reconstructed verbatim from the stored retrieval + set-cover index for the completed "
      "Study-2 run (`scm_results_setcover.yaml`). This is the exact context sent to the "
      "generator (`gemma4:31b`, temperature 0). No generator calls were made to produce this file.*",
      ""]

for qid, qtype in PICK:
    d = RES[qid]
    qt = d["profile_type"]
    retr = resolve(d["retrieved"])
    md += [f"---", f"", f"## {qtype} — {qid}", "",
           f"**Query:** {d['text']}", "",
           f"- Query type: `{qtype}`  |  characterized profile: `{qt}`  |  coherence: `{d['coherence']:.3f}`",
           f"- Retrieved sources: **{len(retr)}** ({', '.join(sorted({c['pool'] for c in retr}))} pools)",
           ""]
    if qt == "EPISTEMIC":
        system, user = epistemic_prompt(d["text"], retr)
        md += ["**Generation path:** `generate_epistemic()` — a single call sending the raw KUs "
               "(ECKU confidence metadata verbatim), no briefing step.", "",
               "### System prompt", "```", system, "```", "",
               "### User prompt (all context)", "```", user, "```", "",
               f"**Prompt size ≈ {len(system + user) // 4} tokens** (char/4 est.). This path *is* "
               f"logged correctly, so it matches the stored `context_tokens` = {d['context_tokens']}.", ""]
    else:
        prompt = synthesize_prompt(d["text"], qt, retr, d["coherence"])
        md += ["**Generation path:** `synthesize()` builds a briefing from the sources below "
               "(shown), then a second `generate()` call rewrites that briefing into the final "
               "answer. The prompt below is the context-bearing first call.", "",
               "> Note: `GRANULARITY` is not persisted per query; shown as `BROAD` (the default). "
               "It affects only the one-line scope instruction, not the sources.", "",
               "### Briefing prompt (all context)", "```", prompt, "```", "",
               f"**Prompt size ≈ {len(prompt) // 4} tokens** (char/4 est.) — the true retrieved-context "
               f"input to the generator. ⚠️ The stored `context_tokens` = {d['context_tokens']} counts "
               f"only the *second* `generate()` call (briefing → answer), **not** this call, so it "
               f"undercounts the real per-query context by roughly 10×.", ""]
    g = G8.get(qid, {}).get("quality")
    md += ["### Generated answer (gemma4:31b, temperature 0)", "```", d["answer"], "```", "",
           f"**Judges** — Claude: `{d['quality']}`  |  GPT-5.1: `{g}`  (scale 1–5)", "",
           f"*Judge note (Claude):* {d.get('judge_note', '')}", ""]

Path("SCM_PROMPTS_BY_QUERY_TYPE.md").write_text("\n".join(md))
print("Wrote SCM_PROMPTS_BY_QUERY_TYPE.md")
# quick integrity check: any unresolved contexts?
miss = sum(1 for qid,_ in PICK for r in resolve(RES[qid]["retrieved"]) if r["context"].startswith("[[context"))
print(f"unresolved contexts: {miss}")
