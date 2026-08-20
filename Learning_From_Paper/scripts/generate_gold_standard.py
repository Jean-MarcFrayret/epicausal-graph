"""
generate_gold_standard.py

Inverts the gold-standard workflow: instead of the human selecting KUs and
Claude validating them, Claude reads every candidate KU (with its source page
text) and proposes the gold set.  The human then reviews the proposals in the
Inspector and approves or edits.

Process per query
─────────────────
1. Load the `candidates` list already in queries.yaml (from suggest_gold_candidates.py).
   If candidates are absent for a query, skip and warn.
2. For each candidate KU, load the full YAML and retrieve the source page text
   from the corpus PDF (same as validate_gold_standard.py).
3. Send everything to Claude in one prompt:
     - Query text + type
     - For every candidate: KU ID, label, full definition/cause/claim, source excerpt
4. Claude returns a JSON list of KU IDs it judges to correctly answer the query,
   plus a one-line rationale for each selection.
5. Write the proposed IDs into the appropriate gold_* field in queries.yaml and
   store Claude's rationales in a companion file
   Benchmark/gold_generation_report.yaml.

Incremental: already-generated queries are skipped unless --force is passed.

Usage
─────
  python scripts/generate_gold_standard.py
  python scripts/generate_gold_standard.py --model claude-haiku-4-5
  python scripts/generate_gold_standard.py --query Q01 Q04
  python scripts/generate_gold_standard.py --force
  python scripts/generate_gold_standard.py --runs Run_004 Run_007 Run_008 Run_009 Run_010
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
QUERIES_FILE  = ROOT / "Benchmark" / "queries.yaml"
REPORT_FILE   = ROOT / "Benchmark" / "gold_generation_report.yaml"
CORPUS_DIR    = ROOT / "Corpus"
KB_RUNS_DIR   = ROOT / "KnowledgeBase" / "Runs"

DEFAULT_RUNS  = ["Run_004", "Run_007", "Run_008", "Run_009", "Run_010"]
DEFAULT_MODEL = "claude-sonnet-4-6"

_gold_field = {"WHAT": "gold_okus", "WHY": "gold_ckus", "HOW-SURE": "gold_pkus"}
_ku_layer   = {"gold_okus": "OKU", "gold_ckus": "CKU", "gold_pkus": "PKU"}


# ── Source text ───────────────────────────────────────────────────────────────

def _parse_source(source_str: str):
    """'paper.pdf, Section, page N'  →  (pdf_name, page_num)  or  None"""
    try:
        parts = [p.strip() for p in source_str.split(",")]
        pdf_name = parts[0]
        page_part = next((p for p in parts if p.lower().startswith("page")), None)
        if not page_part:
            return None
        page_num = int("".join(c for c in page_part if c.isdigit()))
        return pdf_name, page_num
    except Exception:
        return None


def _get_page_text(pdf_name: str, page_num: int) -> str:
    pdf_path = CORPUS_DIR / pdf_name
    if not pdf_path.exists():
        for p in CORPUS_DIR.rglob(pdf_name):
            pdf_path = p
            break
    if not pdf_path.exists():
        return ""
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        if page_num < 1 or page_num > len(doc):
            return ""
        return doc[page_num - 1].get_text().strip()
    except Exception:
        return ""


# ── KU loader ─────────────────────────────────────────────────────────────────

def _load_ku(ku_id: str, run_dirs: list[Path]) -> dict | None:
    layer = ku_id.split("-")[0]
    for run_dir in run_dirs:
        path = run_dir / layer / f"{ku_id}.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text())
    return None


def _ku_text(ku: dict, layer: str) -> str:
    if layer == "OKU":
        return (
            f"Label: {ku.get('label','?')}\n"
            f"Definition: {ku.get('definition','—')}"
        )
    elif layer == "CKU":
        return (
            f"Cause: {ku.get('cause','?')} "
            f"→ {ku.get('relation_type','?')} → "
            f"Effect: {ku.get('effect','?')}\n"
            f"Mechanism: {ku.get('mechanism','—')}"
        )
    else:
        return (
            f"Claim: {ku.get('claim','?')}\n"
            f"Confidence: {ku.get('confidence_level','?')}"
        )


def _source_list(ku: dict, layer: str) -> list[str]:
    if layer == "OKU":
        s = ku.get("source")
        return [s] if s else []
    return ku.get("sources") or []


# ── Claude call ───────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a benchmark gold-standard curator for an AI research project on memory
in LLM-based agents.

You will receive:
1. A benchmark query with its type (WHAT / WHY / HOW-SURE).
2. A numbered list of Knowledge Units (KUs) extracted from research papers,
   each with: ID, label, definition/cause-effect/claim, and optionally a source
   excerpt from the original paper.

Your task: decide which KUs correctly and directly answer the query.  Use the
source excerpt when available; otherwise judge from the KU's own definition /
cause-effect / claim text.

Rules:
- WHAT queries: select OKUs that define or describe the concept asked about.
  The KU's *label* is a strong signal — if the label exactly names the queried
  concept, treat that KU as a likely candidate and check the source text for
  supporting content. Definitions extracted from PDFs are often incomplete; a
  weak definition does NOT disqualify a KU whose label and source text align
  with the query.
- WHY queries: select CKUs whose *cause→effect mechanism* directly explains why.
- HOW-SURE queries: select PKUs whose *claim* directly states the degree of
  confidence in the phenomenon.
- Prefer over-including to under-including: when in doubt, select the KU. The
  human reviewer will make the final call.
- It is fine to select multiple KUs (e.g. when different papers define the same
  concept, or the query asks about a taxonomy with multiple parts).
- Only reject a KU if it is clearly off-topic even accounting for the label.

Respond with ONLY this JSON (no markdown, no extra text):
{
  "selected": [
    {"id": "OKU-XXXX", "rationale": "one sentence"},
    ...
  ]
}
"""


def _call_claude(query: dict, candidates_text: str, model: str) -> dict:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        env_file = ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set.")

    client = anthropic.Anthropic(api_key=api_key)

    user_msg = (
        f"Query type: {query['type']}\n"
        f"Query: {query['text']}\n\n"
        f"Candidate Knowledge Units:\n{candidates_text}\n\n"
        "Which of these KUs correctly and directly answer the query?\n\n"
        "IMPORTANT: Your response must be ONLY the raw JSON object. "
        "Do not write any explanation, preamble, or markdown. "
        'Start your response directly with the `{` character.'
    )

    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )

    raw = msg.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw.strip())
    except Exception:
        return {"selected": [], "_parse_error": raw[:200]}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",  nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--query", nargs="+", default=None,
                        help="Process only these query IDs (e.g. Q01 Q04)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--force", action="store_true",
                        help="Re-generate even if gold already exists")
    args = parser.parse_args()

    run_dirs = [KB_RUNS_DIR / n for n in args.runs if (KB_RUNS_DIR / n).exists()]
    if not run_dirs:
        print("ERROR: no valid run directories found.")
        sys.exit(1)

    raw = yaml.safe_load(QUERIES_FILE.read_text())
    queries = raw.get("queries", [])

    if args.query:
        queries = [q for q in queries if q["id"] in args.query]
        if not queries:
            print(f"No queries found for: {args.query}")
            sys.exit(1)

    # Load existing report for incremental runs
    if REPORT_FILE.exists():
        report = yaml.safe_load(REPORT_FILE.read_text()) or {}
    else:
        report = {}
    results_by_query = report.get("results", {})

    total_calls = 0

    for q in queries:
        qid   = q["id"]
        qtype = q.get("type", "WHAT")
        field = _gold_field.get(qtype, "gold_okus")
        layer = _ku_layer[field]

        # Skip off-corpus queries
        if not q.get("corpus_relevant", True):
            print(f"  {qid} — skipped (off-corpus)")
            continue

        # Skip if already generated (unless --force)
        existing_gold = q.get(field) or []
        if existing_gold and not args.force:
            print(f"  {qid} — skipped (gold already set; use --force to redo)")
            continue

        candidates = q.get("candidates") or []
        if not candidates:
            print(f"  {qid} — skipped (no candidates; run suggest_gold_candidates.py first)")
            continue

        print(f"\n── {qid} ({qtype}): {q['text'][:70]}")

        # Build candidate block
        blocks = []
        for cand in candidates:
            cid = cand.get("id", "")
            ku = _load_ku(cid, run_dirs)
            if not ku:
                continue

            ku_summary = _ku_text(ku, layer)

            # Fetch first available source page
            sources  = _source_list(ku, layer)
            src_text = ""
            src_used = ""
            for src in sources:
                parsed = _parse_source(src)
                if parsed:
                    text = _get_page_text(*parsed)
                    if text:
                        src_text = text[:800]   # cap per KU to control tokens
                        src_used = src
                        break

            block = (
                f"[{cid}]\n"
                f"{ku_summary}\n"
            )
            if src_text:
                block += f"Source excerpt ({src_used}):\n\"\"\"\n{src_text}\n\"\"\"\n"
            blocks.append(block)

        if not blocks:
            print(f"  {qid} — no loadable candidates, skipping")
            continue

        candidates_text = "\n---\n".join(blocks)

        result = _call_claude(q, candidates_text, args.model)
        total_calls += 1

        selected = result.get("selected", [])
        selected_ids = [s["id"] for s in selected if "id" in s]

        if result.get("_parse_error"):
            print(f"  ⚠  parse error: {result['_parse_error'][:80]}")

        if selected_ids:
            print(f"  ✅ Selected {len(selected_ids)} KUs: {', '.join(selected_ids)}")
            for s in selected:
                print(f"     {s.get('id','?')}  — {s.get('rationale','')[:80]}")
        else:
            print(f"  ○  No KUs selected")

        # Write gold IDs back into the query
        q[field] = selected_ids

        # Store rationales in report
        results_by_query[qid] = {
            "model":    args.model,
            "field":    field,
            "selected": selected,
        }

        time.sleep(0.3)

    # Write queries.yaml back
    QUERIES_FILE.write_text(
        yaml.dump(raw, allow_unicode=True, sort_keys=False, default_flow_style=False)
    )

    # Write report
    report_out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model":        args.model,
        "runs":         args.runs,
        "results":      results_by_query,
    }
    REPORT_FILE.write_text(
        yaml.dump(report_out, allow_unicode=True, sort_keys=False, default_flow_style=False)
    )

    print(f"\n── Done ──────────────────────────────────────────────────")
    print(f"  API calls made : {total_calls}")
    print(f"  queries.yaml   → {QUERIES_FILE}")
    print(f"  report         → {REPORT_FILE}")


if __name__ == "__main__":
    main()
