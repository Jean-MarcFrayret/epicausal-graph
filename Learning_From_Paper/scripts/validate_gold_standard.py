"""
validate_gold_standard.py

For each query with gold KU selections, retrieve the source text from the
corpus PDF and ask Claude to verify whether the KU is a correct answer.

Flags questionable selections for human review. Writes a YAML report to
Benchmark/gold_validation_report.yaml.

Usage:
  python scripts/validate_gold_standard.py
  python scripts/validate_gold_standard.py --runs Run_004 Run_007 Run_008 Run_009 Run_010
  python scripts/validate_gold_standard.py --query Q04   # single query
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUERIES_FILE  = ROOT / "Benchmark" / "queries.yaml"
REPORT_FILE   = ROOT / "Benchmark" / "gold_validation_report.yaml"
CORPUS_DIR    = ROOT / "Corpus"
KB_RUNS_DIR   = ROOT / "KnowledgeBase" / "Runs"
DEFAULT_RUNS  = ["Run_004", "Run_007", "Run_008", "Run_009", "Run_010"]
MODEL         = "claude-opus-4-5"

_gold_field = {"WHAT": "gold_okus", "WHY": "gold_ckus", "HOW-SURE": "gold_pkus"}
_ku_dir     = {"gold_okus": "OKU", "gold_ckus": "CKU", "gold_pkus": "PKU"}


# ── Source text retrieval ──────────────────────────────────────────────────

def _parse_source(source_str: str) -> tuple[str, int] | None:
    """Parse 'paper.pdf, Section, page N' → (pdf_name, page_number)."""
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


def _get_page_text(pdf_name: str, page_num: int) -> str | None:
    """Extract raw text from a specific page of a corpus PDF."""
    pdf_path = CORPUS_DIR / pdf_name
    if not pdf_path.exists():
        # Try subdirectory
        for p in CORPUS_DIR.rglob(pdf_name):
            pdf_path = p
            break
    if not pdf_path.exists():
        return None
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        if page_num < 1 or page_num > len(doc):
            return None
        page = doc[page_num - 1]
        return page.get_text().strip()
    except Exception as e:
        return None


# ── KU loader ──────────────────────────────────────────────────────────────

def _load_ku(ku_id: str, run_dirs: list[Path]) -> dict | None:
    """Find and load a KU yaml from any of the run directories."""
    layer = ku_id.split("-")[0]  # OKU, CKU, or PKU
    for run_dir in run_dirs:
        path = run_dir / layer / f"{ku_id}.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text())
    return None


def _ku_text(ku: dict, layer: str) -> str:
    """Build a human-readable summary of a KU for the prompt."""
    if layer == "OKU":
        return (f"Label: {ku.get('label','?')}\n"
                f"Definition: {ku.get('definition','—')}\n"
                f"Source: {ku.get('source','—')}")
    elif layer == "CKU":
        return (f"Cause: {ku.get('cause','?')} → {ku.get('relation_type','?')} → Effect: {ku.get('effect','?')}\n"
                f"Mechanism: {ku.get('mechanism','—')}\n"
                f"Sources: {'; '.join(ku.get('sources',[]))}")
    else:  # PKU
        return (f"Claim: {ku.get('claim','?')}\n"
                f"Confidence: {ku.get('confidence_level','?')}\n"
                f"Basis: {ku.get('confidence_basis','—')}\n"
                f"Sources: {'; '.join(ku.get('sources',[]))}")


def _source_list(ku: dict, layer: str) -> list[str]:
    """Return all source strings for a KU."""
    if layer == "OKU":
        s = ku.get("source")
        return [s] if s else []
    else:
        return ku.get("sources") or []


# ── Claude validation ──────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a benchmark quality reviewer for an AI research project.
You will be given:
1. A benchmark query
2. A Knowledge Unit (KU) that was selected as a gold-standard answer
3. The source text from the paper where the KU was extracted

Your job: decide whether the KU is a valid answer to the query BASED ON the source text.

Respond with exactly this JSON structure (no markdown, no extra text):
{
  "verdict": "valid" | "questionable" | "invalid",
  "confidence": "high" | "medium" | "low",
  "reasoning": "<one or two sentences explaining why>"
}

Guidelines:
- "valid": the source text clearly supports the KU as an answer to the query
- "questionable": the KU is related but not a direct or complete answer, or the source text is ambiguous
- "invalid": the KU does not answer the query, or the source text does not support the KU's definition
- Be strict: topical adjacency is not enough — the KU must actually answer the query
"""

def _call_claude(query_text: str, ku_text: str, source_text: str) -> dict:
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
        raise RuntimeError("ANTHROPIC_API_KEY not set. Add it to .env or export it.")

    client = anthropic.Anthropic(api_key=api_key)

    user_msg = f"""Query: {query_text}

Knowledge Unit:
{ku_text}

Source text (from paper):
\"\"\"
{source_text[:2000]}
\"\"\"

Is this KU a valid answer to the query?"""

    msg = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    import json, re
    raw = msg.content[0].text.strip()
    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw.strip())
    except Exception:
        return {"verdict": "questionable", "confidence": "low",
                "reasoning": f"Could not parse Claude response: {raw[:100]}"}


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--query", type=str, default=None,
                        help="Validate only this query ID (e.g. Q04)")
    args = parser.parse_args()

    run_dirs = [KB_RUNS_DIR / name for name in args.runs if (KB_RUNS_DIR / name).exists()]

    raw = yaml.safe_load(QUERIES_FILE.read_text())
    queries = raw.get("queries", [])

    if args.query:
        queries = [q for q in queries if q["id"] == args.query]
        if not queries:
            print(f"Query {args.query} not found.")
            sys.exit(1)

    # Load existing report to allow incremental runs
    if REPORT_FILE.exists():
        report = yaml.safe_load(REPORT_FILE.read_text()) or {}
    else:
        report = {}

    results_by_query = report.get("results", {})
    total_calls = 0
    flagged = []

    for q in queries:
        qid   = q["id"]
        qtype = q.get("type", "WHAT")
        field = _gold_field.get(qtype, "gold_okus")
        layer = _ku_dir[field]
        gold_ids = q.get(field) or []

        if not gold_ids:
            continue

        if not q.get("corpus_relevant", True):
            print(f"  {qid} — skipped (off-corpus)")
            continue

        print(f"\n── {qid} ({qtype}): {q['text'][:65]}")
        qid_results = results_by_query.get(qid, {})

        for ku_id in gold_ids:
            if ku_id in qid_results:
                v = qid_results[ku_id]["verdict"]
                print(f"   {ku_id}  (cached: {v})")
                if v != "valid":
                    flagged.append({"query": qid, "ku_id": ku_id, **qid_results[ku_id]})
                continue

            ku = _load_ku(ku_id, run_dirs)
            if not ku:
                print(f"   {ku_id}  ⚠ not found in any run dir — skipping")
                continue

            # Get source text
            sources = _source_list(ku, layer)
            source_text = ""
            source_used = ""
            for src in sources:
                parsed = _parse_source(src)
                if parsed:
                    text = _get_page_text(*parsed)
                    if text:
                        source_text = text
                        source_used = src
                        break

            if not source_text:
                source_text = "(source text unavailable)"
                source_used = sources[0] if sources else "unknown"

            ku_summary = _ku_text(ku, layer)

            print(f"   {ku_id}  [{ku.get('label', ku_id)[:50]}]  source: {source_used[:60]}")
            result = _call_claude(q["text"], ku_summary, source_text)
            total_calls += 1

            verdict   = result.get("verdict", "questionable")
            icon = "✅" if verdict == "valid" else "❌" if verdict == "invalid" else "⚠️"
            print(f"          {icon} {verdict.upper()}  ({result.get('confidence','?')})  {result.get('reasoning','')[:80]}")

            qid_results[ku_id] = {
                "verdict":    verdict,
                "confidence": result.get("confidence", "?"),
                "reasoning":  result.get("reasoning", ""),
                "ku_label":   ku.get("label", ""),
                "source_used": source_used,
            }
            if verdict != "valid":
                flagged.append({"query": qid, "ku_id": ku_id, **qid_results[ku_id]})

            time.sleep(0.3)  # gentle rate limit

        results_by_query[qid] = qid_results

    # Write report
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": MODEL,
        "runs_searched": args.runs,
        "summary": {
            "total_ku_validated": sum(len(v) for v in results_by_query.values()),
            "flagged_count": len(flagged),
            "flagged": flagged,
        },
        "results": results_by_query,
    }
    REPORT_FILE.write_text(
        yaml.dump(report, allow_unicode=True, sort_keys=False, default_flow_style=False)
    )

    print(f"\n── Summary ──────────────────────────────────────────")
    total = sum(len(v) for v in results_by_query.values())
    print(f"  KUs validated : {total}")
    print(f"  API calls made: {total_calls}")
    print(f"  Flagged       : {len(flagged)}")
    for f in flagged:
        print(f"    {f['query']}  {f['ku_id']}  [{f['ku_label'][:40]}]  → {f['verdict'].upper()}")
    print(f"\n  Report → {REPORT_FILE}")


if __name__ == "__main__":
    main()
