"""
generate_reference_answers.py

For each benchmark query, synthesises a concise reference answer from the
gold KUs. The reference is used by the LLM judge to score condition answers
against a known-correct baseline, rather than judging from nothing.

Process per query
─────────────────
1. Load the gold KU IDs from queries.yaml.
2. Load the full YAML for each gold KU (definition / cause-effect / claim).
3. Optionally retrieve the source page text from the corpus PDF.
4. Ask Claude to write a 2–4 sentence reference answer grounded in that
   gold content.
5. Save all reference answers to Benchmark/reference_answers.yaml.

Incremental: already-generated queries are skipped unless --force.

Usage
─────
  python scripts/generate_reference_answers.py
  python scripts/generate_reference_answers.py --force
  python scripts/generate_reference_answers.py --query Q01 Q04
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import yaml

ROOT           = Path(__file__).resolve().parent.parent
QUERIES_FILE   = ROOT / "Benchmark" / "queries.yaml"
REFERENCE_FILE = ROOT / "Benchmark" / "reference_answers.yaml"
CORPUS_DIR     = ROOT / "Corpus"
KB_RUNS_DIR    = ROOT / "KnowledgeBase" / "Runs"

DEFAULT_RUNS  = ["Run_004", "Run_007", "Run_008", "Run_009", "Run_010"]
DEFAULT_MODEL = "claude-sonnet-4-6"

_gold_field = {"WHAT": "gold_okus", "WHY": "gold_ckus", "HOW-SURE": "gold_pkus"}
_layer_key  = {"WHAT": "OKU",       "WHY": "CKU",       "HOW-SURE": "PKU"}


# ── KU helpers (mirrors generate_gold_standard.py) ────────────────────────────

def _load_ku(ku_id: str, run_dirs: list[Path]) -> dict | None:
    layer = ku_id.split("-")[0]
    for run_dir in run_dirs:
        path = run_dir / layer / f"{ku_id}.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text())
    return None


def _ku_content(ku: dict, layer: str) -> str:
    """Return the full structured content of a KU as readable text."""
    if layer == "OKU":
        lines = [
            f"Label: {ku.get('label', '')}",
            f"Definition: {ku.get('definition', '')}",
        ]
        if ku.get("aliases"):
            lines.append(f"Also known as: {', '.join(ku['aliases'])}")
        if ku.get("properties"):
            lines.append(f"Properties: {ku['properties']}")
        if ku.get("parts"):
            lines.append(f"Parts: {ku['parts']}")
    elif layer == "CKU":
        lines = [
            f"Cause: {ku.get('cause', '')}",
            f"Relation: {ku.get('relation_type', '')}",
            f"Effect: {ku.get('effect', '')}",
            f"Mechanism: {ku.get('mechanism', '')}",
        ]
        if ku.get("conditions"):
            lines.append(f"Conditions: {ku['conditions']}")
        if ku.get("direction_confidence"):
            lines.append(f"Confidence: {ku['direction_confidence']}")
    else:  # PKU
        lines = [
            f"Claim: {ku.get('claim', '')}",
            f"Confidence level: {ku.get('confidence_level', '')}",
            f"Confidence basis: {ku.get('confidence_basis', '')}",
        ]
        if ku.get("magnitude_or_comparison"):
            lines.append(f"Magnitude: {ku['magnitude_or_comparison']}")
        if ku.get("conditions"):
            lines.append(f"Conditions: {ku['conditions']}")
    return "\n".join(lines)


def _get_source_text(ku: dict, layer: str) -> str:
    """Try to retrieve the first available source page text from corpus PDFs."""
    raw_sources: list[str] = []
    if layer == "OKU":
        s = ku.get("source")
        if s:
            raw_sources = [s]
    else:
        raw_sources = ku.get("sources") or []

    for src in raw_sources:
        try:
            parts = [p.strip() for p in src.split(",")]
            pdf_name = parts[0]
            page_part = next(
                (p for p in parts if p.lower().startswith("page")), None)
            if not page_part:
                continue
            page_num = int("".join(c for c in page_part if c.isdigit()))
            pdf_path = CORPUS_DIR / pdf_name
            if not pdf_path.exists():
                continue
            import fitz
            doc  = fitz.open(str(pdf_path))
            if 1 <= page_num <= len(doc):
                text = doc[page_num - 1].get_text().strip()
                if text:
                    return text[:1200]
        except Exception:
            pass
    return ""


# ── Claude call ───────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a research assistant writing reference answers for an AI benchmark.

You will receive:
1. A benchmark query (type: WHAT, WHY, or HOW-SURE).
2. One or more gold Knowledge Units (KUs) that are the correct answer to the query.
   Each KU comes with its structured content and optionally the verbatim source
   text from the paper it was extracted from.

Your task: write a concise, accurate reference answer (2–4 sentences) that:
- Directly and completely answers the query.
- Is grounded exclusively in the provided KU content and source text.
- Uses clear, plain English — no bullet points, no headers.
- Does NOT add information not present in the KUs or source text.

WHAT queries expect a definition or description.
WHY queries expect a causal explanation (X causes Y because Z).
HOW-SURE queries expect a statement of evidence strength and basis.

Respond with ONLY the reference answer text. No preamble, no labels."""


def _call_claude(query: dict, gold_block: str, model: str) -> str:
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
        f"Gold Knowledge Units:\n{gold_block}\n\n"
        "Write the reference answer now."
    )
    msg = client.messages.create(
        model=model,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    return msg.content[0].text.strip()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",  nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--query", nargs="+", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--force", action="store_true",
                        help="Regenerate even if reference already exists")
    args = parser.parse_args()

    run_dirs = [KB_RUNS_DIR / r for r in args.runs if (KB_RUNS_DIR / r).exists()]

    raw     = yaml.safe_load(QUERIES_FILE.read_text())
    queries = raw.get("queries", [])
    if args.query:
        queries = [q for q in queries if q["id"] in args.query]

    # Load existing references for incremental runs
    if REFERENCE_FILE.exists():
        refs = yaml.safe_load(REFERENCE_FILE.read_text()) or {}
    else:
        refs = {}

    total_calls = 0

    for q in queries:
        qid   = q["id"]
        qtype = q.get("type", "WHAT")
        field = _gold_field.get(qtype, "gold_okus")
        layer = _layer_key.get(qtype, "OKU")
        gold  = q.get(field) or []

        if not q.get("corpus_relevant", True):
            print(f"  {qid} — skip (off-corpus)")
            continue
        if not gold:
            print(f"  {qid} — skip (no gold KUs)")
            continue
        if qid in refs and not args.force:
            print(f"  {qid} — skip (already generated)")
            continue

        print(f"\n── {qid} ({qtype}): {q['text'][:65]}")
        print(f"   gold: {gold}")

        # Build the gold KU block
        blocks = []
        for ku_id in gold:
            ku = _load_ku(ku_id, run_dirs)
            if not ku:
                print(f"   ⚠ {ku_id} not found — skipped")
                continue
            content     = _ku_content(ku, layer)
            source_text = _get_source_text(ku, layer)
            block = f"[{ku_id}]\n{content}"
            if source_text:
                block += f"\nSource excerpt:\n\"\"\"\n{source_text}\n\"\"\""
            blocks.append(block)

        if not blocks:
            print(f"   ⚠ no loadable gold KUs — skip")
            continue

        gold_block = "\n\n---\n\n".join(blocks)
        reference  = _call_claude(q, gold_block, args.model)
        total_calls += 1

        print(f"   ✅ {reference[:120]} …" if len(reference) > 120 else f"   ✅ {reference}")

        refs[qid] = {
            "query":      q["text"],
            "type":       qtype,
            "gold_ids":   gold,
            "reference":  reference,
            "model":      args.model,
        }
        time.sleep(0.3)

    REFERENCE_FILE.write_text(
        yaml.dump(refs, allow_unicode=True, sort_keys=False,
                  default_flow_style=False))

    print(f"\n── Done ───────────────────────────────────────────────────")
    print(f"  API calls : {total_calls}")
    print(f"  References: {len(refs)} queries")
    print(f"  Saved → {REFERENCE_FILE}")


if __name__ == "__main__":
    main()
