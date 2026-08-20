"""
Build a complete benchmark index whose PROSE pool is set-cover syntheses
instead of Leiden community reports. Everything else (OKU/CKU/ECKU pools,
adjacency) is identical to the C8c index, so swapping this in isolates the
effect of the synthesis units while retrieval is held constant.

Pipeline (all Ollama / embeddings — no OpenAI key needed):
  1. merged KB → causal graph → cached node embeddings
  2. greedy max-coverage set-cover over OKU concepts (synthesis_setcover)
  3. one synthesis per set, generated from the set's concept DEFINITIONS plus
     its causal/epistemic relations selected by ANCHORED OKU id (typed triples)
  4. embed syntheses; build OKU/CKU/ECKU pools + adjacency
  5. write Benchmark/c8_setcover_index.json   (does NOT touch c8_index.json)

Run:
  export does-not-need-any-key
  .venv/bin/python build_setcover_reports.py --max-set 15 --hops 3 --tau 0.45 --coverage 0.95

Then benchmark (needs OPENAI/ANTHROPIC key for the judge):
  .venv/bin/python benchmark_c8.py --run --use-merged --setcover
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import requests

import benchmark_c8 as B
from src import telemetry
from leiden_semantic_consistency import embed_nodes
from synthesis_setcover import build_setcover, _oku_node_mask

OUT = B.BENCH_DIR / "c8_setcover_index.json"


def _resolve(d, role, oku_id_to_label):
    """Resolve a CKU/ECKU cause/effect to an OKU label via anchor ids."""
    strong = d.get(f"{role}_oku_id")
    cand = d.get(f"possible_{role}_oku_id")
    if strong and strong in oku_id_to_label:
        return oku_id_to_label[strong]
    if cand and cand in oku_id_to_label:
        return oku_id_to_label[cand]
    return (d.get(role) or "").strip()


def _chat_ollama(prompt, num_predict=2048, num_ctx=None, timeout=180):
    """POST one /api/chat call with retry. Returns (text, prompt_eval_count).

    num_ctx: Ollama's context window. When UNSET, Ollama silently defaults to a
    small window (~2–4k tokens) and truncates a long prompt at that boundary —
    this is the disease the grsyn arm fixes. The terse/production path passes
    num_ctx=None to preserve its exact historical behavior.
    """
    import time
    options = {"temperature": 0.0, "num_predict": num_predict}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    # A healthy synthesis takes ~7s; cap at 180s so a stuck request fails fast
    # (the previous 300s read-timeout never fired when Ollama held the socket,
    # hanging the whole run for 32 min). Retry transient stalls / empty replies.
    last = None
    for attempt in range(1, 4):
        t0 = time.time()
        try:
            r = requests.post(f"{B.OLLAMA_HOST}/api/chat", json={
                "model": B.REPORT_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "think": False, "options": options, "stream": False,
            }, timeout=timeout)
            r.raise_for_status()
            j = r.json()
            text = j["message"]["content"].strip()
            if text:
                # token/time telemetry (writes only if TOKEN_LOG env is set)
                telemetry.log_call("synthesis", B.REPORT_MODEL,
                                   j.get("prompt_eval_count", 0), j.get("eval_count", 0),
                                   time.time() - t0)
                return text, j.get("prompt_eval_count")
            last = "empty response"
        except requests.exceptions.RequestException as e:
            last = e
        if attempt < 3:
            time.sleep(5 * attempt)
    raise RuntimeError(f"synthesis failed after 3 attempts ({last})")


def _rank_relations(rels, member_set, oku_id_to_label, label_centrality, cap):
    """Rank member-touching relations by (# set-members touched, endpoint
    centrality) — NOT file-load order. Returns [(cause, effect, d), ...]."""
    scored = []
    for d in rels:
        c = _resolve(d, "cause", oku_id_to_label)
        e = _resolve(d, "effect", oku_id_to_label)
        touch = (c in member_set) + (e in member_set)
        if touch == 0:
            continue
        cent = label_centrality.get(c, 0.0) + label_centrality.get(e, 0.0)
        scored.append((touch, cent, c, e, d))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [(c, e, d) for _, _, c, e, d in scored[:cap]]


def _build_grsyn_prompt(set_id, member_labels, oku_map, ckus, eckus,
                        oku_id_to_label, label_centrality):
    """Build the EXACT grsyn synthesis prompt (no Ollama call).

    Split out from _generate_synthesis_grsyn so the prompt can be inspected
    without generating. Differences from the terse production path:
      * OKU definitions, CKU mechanisms, and ECKU basis/mechanism sent IN FULL
        (no [:200]/[:140] slicing; ECKU mechanism was previously dropped entirely)
      * relations RANKED by member-touch + centrality, not first-15 in file order
      * structured THEME/SUMMARY/KEY-FINDINGS output with per-claim epistemic
        register and a grounding + directionality guard
    (num_ctx=16384 is applied at the _chat_ollama call, not here.)
    """
    member_set = set(member_labels)

    # OKU definitions — FULL, no truncation (max_set is small so all members fit).
    oku_snip = []
    for lbl in member_labels:
        d = oku_map.get(lbl)
        if not d:
            continue
        versions = d.get("versions", [d])
        defn = versions[0].get("definition", "") if versions else d.get("definition", "")
        if defn:
            oku_snip.append(f"- {lbl}: {defn}")

    # CKU established relations — FULL mechanism/conditions, ranked, cap 30.
    cku_snip = []
    for c, e, d in _rank_relations(ckus, member_set, oku_id_to_label, label_centrality, 30):
        parts = [f"- {c} —[{d.get('relation_type','causes')}]→ {e}"]
        if d.get("mechanism"):          parts.append(f"mechanism: {d['mechanism']}")
        if d.get("conditions"):         parts.append(f"conditions: {d['conditions']}")
        if d.get("direction_confidence"):parts.append(f"direction confidence: {d['direction_confidence']}")
        cku_snip.append(" | ".join(parts))

    # ECKU epistemic relations — FULL basis/mechanism (previously omitted), ranked.
    ecku_snip = []
    for c, e, d in _rank_relations(eckus, member_set, oku_id_to_label, label_centrality, 30):
        parts = [f"- {c} —[{d.get('relation_type','causes')}]→ {e}",
                 f"confidence: {d.get('epistemic_relation','')}"]
        if d.get("mechanism"):  parts.append(f"basis/mechanism: {d['mechanism']}")
        if d.get("conditions"): parts.append(f"conditions: {d['conditions']}")
        ecku_snip.append(" | ".join(parts))

    domain = B.CORPUS_DOMAIN.get(B.CORPUS_TAG, B.CORPUS_DOMAIN["c8"])
    prompt = f"""You are writing a structured community report for a knowledge cluster from a scientific literature knowledge base on {domain}.

CLUSTER id={set_id} — {len(member_labels)} concepts:
{", ".join(member_labels)}

CONCEPT DEFINITIONS:
{chr(10).join(oku_snip) or "(none)"}

ESTABLISHED CAUSAL RELATIONS (high confidence — state as established):
{chr(10).join(cku_snip) or "(none)"}

EPISTEMIC CAUSAL RELATIONS (hedged — calibrate language to the stated confidence):
{chr(10).join(ecku_snip) or "(none)"}

Write the report in EXACTLY this structure:

THEME: <one line naming what unifies this cluster>
SUMMARY: <2-3 sentences naming the cluster and its central causal story>
KEY FINDINGS (ranked, most central first):
  - <cause> —[relation]→ <effect>: <1-2 sentence grounded mechanism>. Confidence: <label>.
  - ... (one line per important relation; cover the established relations first, then the epistemic ones)

Rules:
- EPISTEMIC REGISTER per finding. Established (CKU) relations: confident language ("it is established that…"). Epistemic (ECKU) relations: calibrate to their level — establishes > supports > suggests > speculates — never overstate a hedged claim.
- GROUNDING: use ONLY the sources above. Do not invent or merge concepts, and do not add relations that are not listed.
- DIRECTION & POLARITY: preserve each relation's exact cause→effect direction and its polarity (e.g. enables vs prevents, increases vs reduces) exactly as given.
- CONFLICTS: if two sources conflict, surface the conflict explicitly rather than silently choosing one.
- Target ~250-500 words. No preamble before THEME and no text after the findings."""

    return prompt


def _generate_synthesis_grsyn(set_id, member_labels, oku_map, ckus, eckus,
                              oku_id_to_label, label_centrality):
    """GraphRAG-style structured synthesis (grsyn ablation). See _build_grsyn_prompt."""
    prompt = _build_grsyn_prompt(set_id, member_labels, oku_map, ckus, eckus,
                                 oku_id_to_label, label_centrality)
    # grsyn prompts are large (~8-10k tokens); under sustained load Ollama can
    # take >180s of prompt-eval dead air before the first response byte. The
    # terse path's 180s read-timeout killed ~18% of these as false stalls, so
    # give the structured path generous headroom (retry cap still bounds it).
    return _chat_ollama(prompt, num_predict=2048, num_ctx=16384, timeout=600)


def _build_tersefix_prompt(set_id, member_labels, oku_map, ckus, eckus, oku_id_to_label):
    """Terse production synthesis with ONLY the input bugs fixed — same short
    output and same first-15 relation selection as the submitted C8d pipeline.

    Fixes vs the production terse path (isolates the bug-fix effect from any
    redesign — the grsyn arm additionally changes selection + output format):
      * OKU definitions FULL (no [:200]); CKU mechanisms FULL (no [:140])
      * ECKU basis/mechanism RESTORED (production dropped it, showing only
        the confidence word)
      * domain line corpus-correct (production hardcoded 'AI agent memory')
      * num_ctx=16384 applied at the call (production left it unset -> ~4096
        default -> silent truncation of the prompt)
    KEPT identical to production: first-15 relation selection (file order, NOT
    ranked) and the '3-5 sentences' terse output.
    """
    member_set = set(member_labels)

    oku_snip = []
    for lbl in member_labels:
        d = oku_map.get(lbl)
        if not d:
            continue
        versions = d.get("versions", [d])
        defn = versions[0].get("definition", "") if versions else d.get("definition", "")
        if defn:
            oku_snip.append(f"- {lbl}: {defn}")                 # FULL, no [:200]

    cku_snip = []
    for d in ckus:                                              # first-15, file order (kept)
        c = _resolve(d, "cause", oku_id_to_label)
        e = _resolve(d, "effect", oku_id_to_label)
        if c in member_set or e in member_set:
            line = f"- {c} → [{d.get('relation_type','')}] → {e}"
            if d.get("mechanism"):
                line += f" (mechanism: {d['mechanism']})"       # FULL, no [:140]
            cku_snip.append(line)
            if len(cku_snip) >= 15:
                break

    ecku_snip = []
    for d in eckus:                                             # first-15, file order (kept)
        c = _resolve(d, "cause", oku_id_to_label)
        e = _resolve(d, "effect", oku_id_to_label)
        if c in member_set or e in member_set:
            line = (f"- {c} → [{d.get('relation_type','')}] → {e}"
                    f"  (confidence: {d.get('epistemic_relation','')}")
            if d.get("mechanism"):
                line += f"; basis: {d['mechanism']}"            # RESTORED (was dropped)
            line += ")"
            ecku_snip.append(line)
            if len(ecku_snip) >= 15:
                break

    domain = B.CORPUS_DOMAIN.get(B.CORPUS_TAG, B.CORPUS_DOMAIN["c8"])
    return f"""You are summarizing a knowledge cluster from a scientific literature KB on {domain}.

CLUSTER (set, id={set_id}) — {len(member_labels)} concepts:
Concepts: {", ".join(member_labels[:20])}{"..." if len(member_labels) > 20 else ""}

CONCEPT DEFINITIONS:
{chr(10).join(oku_snip) or "(none)"}

ESTABLISHED CAUSAL RELATIONS:
{chr(10).join(cku_snip) or "(none)"}

EPISTEMIC CAUSAL RELATIONS (hedged — respect the stated confidence level):
{chr(10).join(ecku_snip) or "(none)"}

Write a concise community report (3–5 sentences) that:
1. Names the central theme of this cluster.
2. Describes the key structural and causal relationships.
3. Reflects the EPISTEMIC REGISTER of the evidence: use confident language
   ("it is established that…") for established relations, and calibrated language
   ("evidence suggests…", "it is proposed that…") for epistemic relations
   according to their confidence level (establishes > supports > suggests >
   speculates). Do NOT overstate hedged claims.

Write in clear prose. No bullet points. No headings."""


def _generate_synthesis_tersefix(set_id, member_labels, oku_map, ckus, eckus, oku_id_to_label):
    """Terse synthesis with input bugs fixed. See _build_tersefix_prompt."""
    prompt = _build_tersefix_prompt(set_id, member_labels, oku_map, ckus, eckus, oku_id_to_label)
    return _chat_ollama(prompt, num_predict=2048, num_ctx=16384, timeout=600)


def generate_synthesis(set_id, member_labels, oku_map, ckus, eckus, oku_id_to_label,
                       structured=False, tersefix=False, label_centrality=None):
    """Returns (text, prompt_eval_count).

    structured -> grsyn arm (redesigned synthesis); tersefix -> production terse
    synthesis with only the input bugs fixed; neither -> byte-identical
    production/c8 terse path.
    """
    if structured:
        return _generate_synthesis_grsyn(set_id, member_labels, oku_map, ckus, eckus,
                                         oku_id_to_label, label_centrality or {})
    if tersefix:
        return _generate_synthesis_tersefix(set_id, member_labels, oku_map, ckus, eckus,
                                            oku_id_to_label)

    # --- terse/production path (byte-identical to the c8 headline synthesis) ---
    member_set = set(member_labels)

    oku_snip = []
    for lbl in member_labels[:30]:
        d = oku_map.get(lbl)
        if not d:
            continue
        versions = d.get("versions", [d])
        defn = versions[0].get("definition", "") if versions else d.get("definition", "")
        if defn:
            oku_snip.append(f"- {lbl}: {defn[:200]}")

    cku_snip = []
    for d in ckus:
        c = _resolve(d, "cause", oku_id_to_label)
        e = _resolve(d, "effect", oku_id_to_label)
        if c in member_set or e in member_set:
            line = f"- {c} → [{d.get('relation_type','')}] → {e}"
            if d.get("mechanism"):
                line += f" (mechanism: {str(d['mechanism'])[:140]})"
            cku_snip.append(line)
            if len(cku_snip) >= 15:
                break

    ecku_snip = []
    for d in eckus:
        c = _resolve(d, "cause", oku_id_to_label)
        e = _resolve(d, "effect", oku_id_to_label)
        if c in member_set or e in member_set:
            ecku_snip.append(f"- {c} → [{d.get('relation_type','')}] → {e}"
                             f"  (confidence: {d.get('epistemic_relation','')})")
            if len(ecku_snip) >= 15:
                break

    prompt = f"""You are summarizing a knowledge cluster from a scientific literature KB on AI agent memory.

CLUSTER (set, id={set_id}) — {len(member_labels)} concepts:
Concepts: {", ".join(member_labels[:20])}{"..." if len(member_labels) > 20 else ""}

CONCEPT DEFINITIONS:
{chr(10).join(oku_snip) or "(none)"}

ESTABLISHED CAUSAL RELATIONS:
{chr(10).join(cku_snip) or "(none)"}

EPISTEMIC CAUSAL RELATIONS (hedged — respect the stated confidence level):
{chr(10).join(ecku_snip) or "(none)"}

Write a concise community report (3–5 sentences) that:
1. Names the central theme of this cluster.
2. Describes the key structural and causal relationships.
3. Reflects the EPISTEMIC REGISTER of the evidence: use confident language
   ("it is established that…") for established relations, and calibrated language
   ("evidence suggests…", "it is proposed that…") for epistemic relations
   according to their confidence level (establishes > supports > suggests >
   speculates). Do NOT overstate hedged claims.

Write in clear prose. No bullet points. No headings."""

    return _chat_ollama(prompt, num_predict=2048)


def _pool(items, prefix, embed_fn, ctx_fn):
    out = []
    for i, d in enumerate(items):
        out.append({
            "item_id": d.get("_global_id") or d.get("ku_id") or d.get("_oku_id") or f"{prefix}-{i}",
            "context": ctx_fn(d),
            "embedding": B._embed(embed_fn(d)),
        })
    return out


def run(args):
    B.configure_corpus(getattr(args, "corpus", "c8"))
    if getattr(args, "merged_dir", None):
        B.MERGED_DIR = Path(args.merged_dir)      # A4/A5 sweep: build from a tagged KB
        print(f"  [merged-dir override] {B.MERGED_DIR}")
    tag = f"_{args.tag}" if getattr(args, "tag", "") else ""
    out_path = B.BENCH_DIR / f"{B.CORPUS_TAG}_setcover_index{tag}.json"
    B._check_ollama()
    B._patch_load_merged()
    okus, ckus, eckus, oku_id_to_label = B.load_all_kus()
    g, node_labels = B.build_graph(okus, ckus, eckus, oku_id_to_label)
    E = embed_nodes(node_labels)
    oku_idx = np.where(_oku_node_mask(node_labels, okus))[0]
    centrality = np.array(g.pagerank())
    structured = getattr(args, "grsyn", False)
    tersefix = getattr(args, "tersefix", False)
    label_centrality = {node_labels[i]: float(centrality[i]) for i in range(len(node_labels))}
    if structured:
        print("  [grsyn] structured GraphRAG-style synthesis: num_ctx=16384, "
              "no OKU/CKU/ECKU truncation, ranked relations\n")
    if tersefix:
        print("  [tersefix] production terse synthesis, input bugs fixed: num_ctx=16384, "
              "full defs/mechanisms, ECKU basis restored, corpus domain; first-15 kept\n")

    sets, cov = build_setcover(g, E, oku_idx, centrality,
                               hops=args.hops, tau=args.tau,
                               max_set=args.max_set, coverage_target=args.coverage)
    print(f"{len(sets)} set-cover syntheses to generate (coverage {cov:.1%})\n")

    # Per-synthesis checkpoint: persist each completed report so a hang/kill is
    # resumable (the synthesis loop is hours of gemma calls). Keyed by set id and
    # validated against the concept list, so a param/KB change invalidates stale
    # entries automatically.
    cache_path = B.BENCH_DIR / f"{B.CORPUS_TAG}_setcover_reports{tag}.cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache:
        print(f"  [resume] {len(cache)} cached syntheses found\n")

    import time
    from datetime import datetime
    oku_map = {B._oku_label(d): d for d in okus if B._oku_label(d)}
    reports = []
    t0 = time.time()
    n_gen = 0
    print(f"  [start {datetime.now():%H:%M:%S}]  {len(sets)} sets "
          f"({len(cache)} already cached)\n")
    for i, members in enumerate(sets):
        labels = [node_labels[m] for m in members]
        prev = cache.get(str(i))
        if prev and prev.get("concepts") == labels and not prev["text"].startswith("[report"):
            print(f"  SET-{i} [cached]")
            reports.append(prev)
            continue
        print(f"  [{datetime.now():%H:%M:%S}] SET-{i} ({len(labels)}) ...", end=" ", flush=True)
        ts = time.time()
        try:
            syn_eckus = [] if getattr(args, "ecku_off", False) else eckus
            text, peval = generate_synthesis(i, labels, oku_map, ckus, syn_eckus,
                                             oku_id_to_label, structured=structured,
                                             tersefix=tersefix, label_centrality=label_centrality)
            n_gen += 1
            avg = (time.time() - t0) / n_gen
            eta = avg * (len(sets) - (i + 1)) / 60
            # prompt_eval_count is the num_ctx verification signal: for grsyn it
            # must exceed the ~4096 default window, else num_ctx was ignored.
            pe = f" ctx_in={peval}" if peval is not None else ""
            print(f"done ({time.time()-ts:.1f}s){pe}  [{i+1}/{len(sets)}, ETA ~{eta:.0f}m]")
        except Exception as e:
            text = f"[report generation failed: {e}]"; print(f"ERROR ({time.time()-ts:.1f}s) {e}")
        rep = {"report_id": f"SET-{i}", "level": 1,
               "n_concepts": len(labels), "concepts": labels, "text": text}
        reports.append(rep)
        cache[str(i)] = rep
        cache_path.write_text(json.dumps(cache))   # progressive save after every synthesis

    print(f"\n  Syntheses done: {n_gen} generated this run, {len(sets)} total, "
          f"elapsed {(time.time()-t0)/60:.1f}m  ({datetime.now():%H:%M:%S})")

    n_failed = sum(1 for r in reports if r["text"].startswith("[report"))
    if n_failed > 0.1 * len(reports):
        raise SystemExit(f"\nERROR: {n_failed}/{len(reports)} syntheses failed. Aborting.\n")

    print("\nEmbedding syntheses ...")
    for rep in reports:
        rep["embedding"] = B._embed(rep["text"]) if not rep["text"].startswith("[report") else []

    print("Building OKU/CKU/ECKU pools ...")
    okus_pool  = _pool(okus,  "OKU",  B._oku_embed_text,  B._oku_context)
    ckus_pool  = _pool(ckus,  "CKU",  B._cku_embed_text,  B._cku_context)
    eckus_pool = _pool(eckus, "ECKU", B._ecku_embed_text, B._ecku_context)
    adjacency  = B._build_graph_adjacency(okus, ckus, eckus)

    out_path.write_text(json.dumps({
        "reports": reports,
        "okus": okus_pool, "ckus": ckus_pool, "eckus": eckus_pool,
        "adjacency": adjacency,
        "graph": {"nodes": g.vcount(), "edges": g.ecount()},
        "counts": {"oku": len(okus), "cku": len(ckus), "ecku": len(eckus),
                   "syntheses": len(reports)},
        "setcover_params": vars(args),
    }))
    print(f"\nSaved set-cover index → {out_path}")
    print("Now run:  .venv/bin/python benchmark_c8.py --run --use-merged --setcover")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="c8", help="'c8' (agent-memory) or 'drone'")
    ap.add_argument("--max-set", type=int, default=15)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.45)
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--tag", default="", help="output-file suffix for ablations (isolates from the main index)")
    ap.add_argument("--ecku-off", action="store_true", help="A1 ablation: build syntheses without epistemic (ECKU) content")
    ap.add_argument("--grsyn", action="store_true",
                    help="GraphRAG-style structured synthesis ablation (num_ctx=16384, "
                         "no truncation, ranked relations). Implies --tag grsyn if no tag given.")
    ap.add_argument("--tersefix", action="store_true",
                    help="Production terse synthesis with ONLY the input bugs fixed "
                         "(num_ctx, no truncation, ECKU basis, domain; first-15 + short output "
                         "kept). Implies --tag tersefix if no tag given.")
    ap.add_argument("--merged-dir", default=None,
                    help="Build from a tagged merged KB instead of the corpus default "
                         "(A4/A5 sensitivity sweep). Requires --tag for output isolation.")
    args = ap.parse_args()
    if args.grsyn and args.tersefix:
        ap.error("--grsyn and --tersefix are mutually exclusive")
    if args.grsyn and not args.tag:
        args.tag = "grsyn"        # never write structured reports to the production index
    if args.tersefix and not args.tag:
        args.tag = "tersefix"     # never write bug-fixed reports to the production index
    run(args)


if __name__ == "__main__":
    main()
