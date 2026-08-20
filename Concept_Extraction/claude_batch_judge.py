"""Batch Claude judge for baseline answers generated with --no-judge.

run_drone_baselines.py judges inline with Claude, but on re-run it skips cached
queries — so answers stored with `quality: null` (generated before references
existed) never get a Claude score, and there is no Claude analogue of
rejudge_openai.py. This fills that gap: for each condition file it Claude-judges
every query that has an answer AND a reference AND no score yet.

Idempotent + progressive-save: already-scored queries are skipped, so it is safe
to re-run after new answers (e.g. Q21-25) are generated — it will only judge the
newcomers. Cloud-only (Anthropic); does NOT touch Ollama.

Usage:
  python claude_batch_judge.py --corpus scm --conditions C1 C2
  python claude_batch_judge.py --corpus scm --conditions C1 C2 --dry-run   # plumbing check, no API calls
"""
from __future__ import annotations

import argparse
import yaml

import benchmark_c8 as B


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="scm")
    ap.add_argument("--conditions", nargs="+", default=["C1", "C2"])
    ap.add_argument("--dry-run", action="store_true",
                    help="List what would be judged; make no API calls.")
    args = ap.parse_args()

    B.configure_corpus(args.corpus)
    queries = {q["id"]: q["text"]
               for q in yaml.safe_load(B.QUERIES_PATH.read_text())["queries"]}
    references = (yaml.safe_load(B.REFERENCE_PATH.read_text())
                  if B.REFERENCE_PATH.exists() else {})
    if not references:
        raise SystemExit(f"ERROR: no reference answers at {B.REFERENCE_PATH}")

    for cond in args.conditions:
        path = B.BENCH_DIR / f"{B.CORPUS_TAG}_results_{cond}.yaml"
        if not path.exists():
            print(f"[{cond}] {path.name} missing — skip")
            continue
        store = yaml.safe_load(path.read_text()) or {"queries": {}}
        qs = store.get("queries") or {}
        judged = skipped_scored = skipped_incomplete = 0
        for qid, rec in qs.items():
            if rec.get("quality") is not None:
                skipped_scored += 1
                continue
            answer = rec.get("answer") or ""
            ref = (references.get(qid) or {}).get("reference", "")
            text = queries.get(qid, "")
            if not answer or not ref:
                print(f"  {cond} {qid}: missing answer/reference — skip")
                skipped_incomplete += 1
                continue
            if args.dry_run:
                print(f"  {cond} {qid}: WOULD judge (answer {len(answer)} chars, ref present)")
                judged += 1
                continue
            score, reason, _ = B.judge(text, answer, ref)
            rec["quality"] = score
            rec["judge_note"] = reason
            judged += 1
            print(f"  {cond} {qid} → Claude {score}  {reason[:55]}")
            path.write_text(yaml.dump(store, allow_unicode=True, sort_keys=False))  # progressive save
        scored = [v["quality"] for v in qs.values() if isinstance(v.get("quality"), (int, float))]
        mean = round(sum(scored) / len(scored), 2) if scored else None
        verb = "would judge" if args.dry_run else "judged"
        print(f"[{cond}] {verb} {judged}, already-scored {skipped_scored}, "
              f"incomplete {skipped_incomplete}; Claude mean now {mean} (n={len(scored)})")


if __name__ == "__main__":
    main()
