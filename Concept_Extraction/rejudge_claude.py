#!/usr/bin/env python3
"""Fresh Claude (claude-sonnet-4-6) re-judge of existing answers, for a clean
same-run comparison — mirrors benchmark_c8.judge() exactly (same model, temp 0,
same reference field). Writes a NEW file; never touches the source result yamls.

Usage:  source ~/.epicausal_keys && .venv/bin/python rejudge_claude.py --corpus scm
"""
from __future__ import annotations
import argparse, yaml, statistics
from pathlib import Path
import benchmark_c8 as B

# condition -> result yaml that holds its per-query 'answer'
COND_FILES = {
    "C3":  "Benchmark/scm_results_C3.yaml",
    "C8d": "Benchmark/scm_results_setcover.yaml",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="scm")
    ap.add_argument("--ref", default="Benchmark_scm/reference_answers.yaml",
                    help="corpus reference-answers file (NOT B.REFERENCE_PATH, which defaults to agent-memory)")
    ap.add_argument("--out", default="Benchmark/scm_rejudge_claude.yaml")
    args = ap.parse_args()

    refs = yaml.safe_load(Path(args.ref).read_text())
    print(f"References: {args.ref}  (n={len(refs)})")
    out = {"model": B.JUDGE_MODEL, "conditions": {}}
    print(f"Judge model: {B.JUDGE_MODEL}")

    for cond, fp in COND_FILES.items():
        answers = yaml.safe_load(Path(fp).read_text())["queries"]
        scores = {}
        vals = []
        print(f"\n── {cond}  ({fp}) ──")
        for qid in sorted(answers):
            cand = answers[qid].get("answer", "")
            r = refs.get(qid, {})
            query, ref = r.get("query", qid), r.get("reference", "")
            score, reason, _ = B.judge(query, cand, ref)
            scores[qid] = {"quality": score, "reason": reason}
            vals.append(score)
            print(f"  {qid}: {score}")
        out["conditions"][cond] = scores
        print(f"  {cond} mean = {statistics.mean(vals):.3f} (n={len(vals)})")

    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    print(f"\nWrote {args.out}")
    for cond, sc in out["conditions"].items():
        vals = [v["quality"] for v in sc.values()]
        print(f"  {cond}: fresh-Claude mean = {statistics.mean(vals):.3f} (n={len(vals)})")

if __name__ == "__main__":
    main()
