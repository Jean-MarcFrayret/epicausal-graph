"""
Second-judge re-scoring of every benchmark answer with an OpenAI model.

Purpose: test whether the C-condition ranking is robust to the judge, or an
artifact of the original Claude judge. To keep it an apples-to-apples judge
*swap*, this reuses the EXACT same rubric (JUDGE_SYSTEM) and the same
reference_answers.yaml as benchmark_c8.py — only the model changes.

Answer sources (two storage formats):
  * Old nested file  Learning_From_Paper/Benchmark/results.yaml
      queries[Q].results[C].answer   for C0,C1,C2,C3,C4,C4b
  * Flat per-condition files in Concept_Extraction/Benchmark/
      c5,c5b,c6,c6b,c7 → those conditions
      c8_results_premerge.yaml → C8
      c8_results.yaml          → C8b   (reconciled)
      c8_results_graph.yaml    → C8c   (graph-expand, may be partial)

Only the 26 official queries are judged (matches the Excel scorecard).

Output: Benchmark/rejudge_<model>.yaml
  {model, judge_system, conditions: {C: {qid: {quality, reason}}}}
Idempotent — re-running resumes and skips already-judged (condition, qid) pairs.

Usage:
  export OPENAI_API_KEY=sk-...
  python rejudge_openai.py --model gpt-5.1
  python rejudge_openai.py --model gpt-5.1 --condition C8b   # one condition
  python rejudge_openai.py --model gpt-5.1 --summary         # print table only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import yaml

import benchmark_c8 as B
from benchmark_c8 import load_official_ids
# Read B.JUDGE_SYSTEM / B.QUERIES_PATH / B.REFERENCE_PATH dynamically (after
# configure_corpus), not as import-bound names, so --corpus retargeting works.

PROJECT = Path(__file__).parent
BENCH   = PROJECT / "Benchmark"
LFP_RESULTS = (Path(__file__).resolve().parent.parent / "Learning_From_Paper"
               / "Benchmark" / "results.yaml")

# Conditions taken from the OLD nested file (queries[Q].results[C].answer)
NESTED_CONDITIONS = ["C0", "C1", "C2", "C3", "C4", "C4b"]

# Agent-memory (c8) flat per-condition files: label → filename
C8_FLAT_FILES = {
    "C1":  "c8_results_C1.yaml",        # naive RAG, strict prompt (2026-07 rerun)
    "C2":  "c8_results_C2.yaml",        # parametric, strict prompt (2026-07 rerun)
    "C3":  "c8_results_C3.yaml",        # GraphRAG local (2026-07 fresh index)
    "C3global": "c8_results_C3global.yaml",
    "C5":  "c5_results.yaml",
    "C5b": "c5b_results.yaml",
    "C6":  "c6_results.yaml",
    "C6b": "c6b_results.yaml",
    "C7":  "c7_results.yaml",
    "C8":  "c8_results_premerge.yaml",
    "C8b": "c8_results.yaml",
    "C8c": "c8_results_graph.yaml",
    "C8d": "c8_results_setcover.yaml",
    "C9":  "c8_results_C9.yaml",        # hybrid: C8d + raw-chunk pool
}


def _nested_conditions():
    # The old nested LFP file only exists for the agent-memory benchmark.
    return NESTED_CONDITIONS if B.CORPUS_TAG == "c8" else []


def _flat_files():
    """Per-condition result files for the active corpus."""
    if B.CORPUS_TAG == "c8":
        return C8_FLAT_FILES
    # Other corpora (e.g. drone): baselines + the C8d set-cover pipeline.
    # Missing files are skipped with a warning, so listing all is safe.
    t = B.CORPUS_TAG
    return {
        "C2":  f"{t}_results_C2.yaml",        # generator only (closed-book)
        "C1":  f"{t}_results_C1.yaml",        # naive RAG
        "C3":  f"{t}_results_C3.yaml",        # GraphRAG (external codebase)
        "C8d": f"{t}_results_setcover.yaml",  # KU + synthesis pipeline
        "C9":  f"{t}_results_C9.yaml",        # hybrid: C8d + raw-chunk pool
    }


def _condition_order():
    return _nested_conditions() + list(_flat_files())


def collect_answers(official) -> dict[str, dict[str, str]]:
    """Return {condition: {qid: answer_text}}. official=None → no query filter
    (score every query); a set → only those qids."""
    answers: dict[str, dict[str, str]] = {}

    def _keep(qid):
        return official is None or qid in official

    # Old nested file (agent-memory only)
    if _nested_conditions():
        if LFP_RESULTS.exists():
            old = yaml.safe_load(LFP_RESULTS.read_text()) or {}
            for qid, qd in (old.get("queries") or {}).items():
                if not _keep(qid):
                    continue
                for cond, cd in (qd.get("results") or {}).items():
                    if cond not in NESTED_CONDITIONS:
                        continue
                    ans = (cd or {}).get("answer", "")
                    if ans:
                        answers.setdefault(cond, {})[qid] = ans
        else:
            print(f"  WARNING: {LFP_RESULTS} not found — skipping nested conditions")

    # Flat per-condition files
    for cond, fname in _flat_files().items():
        p = BENCH / fname
        if not p.exists():
            print(f"  WARNING: {fname} not found — skipping {cond}")
            continue
        d = yaml.safe_load(p.read_text()) or {}
        for qid, qd in (d.get("queries") or {}).items():
            if not _keep(qid):
                continue
            ans = (qd or {}).get("answer", "")
            if ans:
                answers.setdefault(cond, {})[qid] = ans

    return answers


def _make_client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("ERROR: set OPENAI_API_KEY in your environment first.")
    return OpenAI(api_key=key)


def judge_openai(client, model: str, query: str, candidate: str, reference: str):
    """Score one answer. Returns (score float, reason str)."""
    user = (f"QUESTION: {query}\n\nREFERENCE ANSWER:\n{reference}\n\n"
            f"CANDIDATE ANSWER:\n{candidate}")
    # gpt-5.x reasoning models reject temperature / use max_completion_tokens;
    # try the modern call first, fall back if the SDK/model complains.
    for attempt in ("modern", "legacy"):
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "system", "content": B.JUDGE_SYSTEM},
                          {"role": "user", "content": user}],
            )
            if attempt == "modern":
                # Reasoning models spend hidden tokens against this budget, so
                # keep it generous even though the visible output is tiny JSON.
                kwargs["max_completion_tokens"] = 2000
                kwargs["response_format"] = {"type": "json_object"}
            else:
                kwargs["max_tokens"] = 200
                kwargs["temperature"] = 0.0
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            break
        except Exception as e:
            if attempt == "legacy":
                return 1.0, f"[judge error: {e.__class__.__name__}]"
    try:
        p = json.loads(raw)
        return float(p["score"]), p.get("reason", "")
    except Exception:
        m = re.search(r'"score"\s*:\s*([1-5])', raw)
        return (float(m.group(1)) if m else 1.0), raw[:120]


def out_path(model: str) -> Path:
    safe = model.replace("/", "_").replace(".", "")
    tag = "" if B.CORPUS_TAG == "c8" else f"{B.CORPUS_TAG}_"
    return BENCH / f"{tag}rejudge_{safe}.yaml"


def run(model: str, only_condition: str | None = None):
    official = load_official_ids()          # None → score every query (e.g. drone)
    references = yaml.safe_load(B.REFERENCE_PATH.read_text()) or {}
    qtext = {q["id"]: q["text"] for q in yaml.safe_load(B.QUERIES_PATH.read_text())["queries"]}
    answers = collect_answers(official)

    op = out_path(model)
    store = yaml.safe_load(op.read_text()) if op.exists() else {}
    store.setdefault("model", model)
    store.setdefault("judge_system", B.JUDGE_SYSTEM)
    store.setdefault("conditions", {})

    client = _make_client()

    conds = [only_condition] if only_condition else _condition_order()
    total_done = 0
    for cond in conds:
        if cond not in answers:
            continue
        store["conditions"].setdefault(cond, {})
        qmap = answers[cond]
        print(f"\n{cond}: {len(qmap)} answers")
        for qid in sorted(qmap):
            if qid in store["conditions"][cond]:
                print(f"  {qid} [skip — done, {store['conditions'][cond][qid]['quality']}]")
                continue
            ref = references.get(qid, {}).get("reference", "")
            if not ref:
                print(f"  {qid} [skip — no reference]")
                continue
            score, reason = judge_openai(client, model, qtext.get(qid, qid), qmap[qid], ref)
            store["conditions"][cond][qid] = {"quality": score, "reason": reason}
            total_done += 1
            print(f"  {qid} → {score}  {reason[:60]}")
            op.write_text(yaml.dump(store, allow_unicode=True, sort_keys=False))
            time.sleep(0.2)

    print(f"\nDone. {total_done} new judgements → {op}")
    summary(model)


def summary(model: str):
    op = out_path(model)
    if not op.exists():
        print("No re-judge file yet."); return
    store = yaml.safe_load(op.read_text())
    queries = yaml.safe_load(B.QUERIES_PATH.read_text())["queries"]
    qtype = {q["id"]: q.get("type", "?") for q in queries}
    print(f"\n── Re-judge summary ({store['model']}) ──")
    print(f"  {'cond':5} {'n':>3} {'overall':>8}")
    for cond in _condition_order():
        cm = store["conditions"].get(cond)
        if not cm:
            continue
        vals = [v["quality"] for v in cm.values()]
        print(f"  {cond:5} {len(vals):>3} {sum(vals)/len(vals):>8.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="c8", help="'c8' (agent-memory) or 'drone'")
    ap.add_argument("--model", default="gpt-5.1")
    ap.add_argument("--condition", default=None, help="Re-judge a single condition")
    ap.add_argument("--summary", action="store_true", help="Print summary table only")
    args = ap.parse_args()
    B.configure_corpus(args.corpus)
    if args.summary:
        summary(args.model)
    else:
        run(args.model, only_condition=args.condition)


if __name__ == "__main__":
    main()
