"""C2-generous: closed-book (NO retrieval) under GraphRAG's generous prompt.
Tests whether the generator has parametric knowledge of the SCM domain --
i.e. whether C2's 1.00 reflects absence of knowledge or obedience to the
strict refusal instruction."""
import yaml, os
import benchmark_c8 as B

B.configure_corpus("scm")
queries = yaml.safe_load(open(B.QUERIES_PATH))["queries"]
refs = yaml.safe_load(open(B.REFERENCE_PATH))
out = {}
for q in queries:
    qid, text = q["id"], q["text"]
    # generous prompt, EMPTY data tables -> pure parametric
    ans, secs, tok = B.generate_graphrag_style(text, [])
    ref = refs.get(qid, {}).get("reference", "")
    score, reason, _ = B.judge(text, ans, ref)
    out[qid] = {"text": text, "type": q.get("type"), "answer": ans,
                "quality": score, "judge_note": reason}
    print(f"  {qid} [{q.get('type')}]: {score}  ({len(ans)} chars)", flush=True)
    yaml.safe_dump({"condition": "C2_generous", "queries": out},
                   open("Benchmark/scm_results_C2generous.yaml", "w"),
                   allow_unicode=True, sort_keys=False)
qs = [v["quality"] for v in out.values()]
print(f"\nC2-generous mean = {sum(qs)/len(qs):.2f} (n={len(qs)})")
