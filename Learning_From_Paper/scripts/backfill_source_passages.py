"""
backfill_source_passages.py — Enrich ku_index.json with source passage text.

For every KU in the index:
  1. Collect ALL source (pdf, page) coordinates — including from dedup losers
     (other run YAMLs that share the same KU ID).
  2. For each unique (pdf, page) pair, extract that page's text from the PDF.
  3. Concatenate them (deduped) and store as `source_passages` on the KU entry.

The enriched index is saved back to Benchmark/ku_index.json and the binary
/tmp/benchmark_cache/ files are regenerated so run_benchmark.py picks them up.

Usage:
    python scripts/backfill_source_passages.py
    python scripts/backfill_source_passages.py --dry-run   # stats only, no write
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

ROOT         = Path(__file__).resolve().parent.parent
KU_INDEX     = ROOT / "Benchmark" / "ku_index.json"
KB_RUNS_DIR  = ROOT / "KnowledgeBase" / "Runs"
CORPUS_DIR   = ROOT / "Corpus"
_CACHE       = Path("/tmp/benchmark_cache")

# All run directories to scan for loser copies of each KU
ALL_RUNS = ["Run_001", "Run_002", "Run_004", "Run_005",
            "Run_006", "Run_007", "Run_008", "Run_009", "Run_010", "Run_011", "Run_012"]


# ── PDF page text extraction ──────────────────────────────────────────────────

_pdf_page_cache: dict[tuple[str, int], str] = {}   # (pdf_name, page_0based) → text

def _find_pdf(name: str) -> Optional[Path]:
    """Locate a PDF in Corpus/ or Corpus/More _papers/."""
    for candidate in [CORPUS_DIR / name,
                      CORPUS_DIR / "More _papers" / name]:
        if candidate.exists():
            return candidate
    return None


def extract_page_text(pdf_name: str, page_1based: int) -> str:
    """Return text of one PDF page (1-based index). Returns '' on any error."""
    key = (pdf_name, page_1based)
    if key in _pdf_page_cache:
        return _pdf_page_cache[key]

    pdf_path = _find_pdf(pdf_name)
    if pdf_path is None:
        _pdf_page_cache[key] = ""
        return ""

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        idx = page_1based - 1
        if idx < 0 or idx >= len(doc):
            _pdf_page_cache[key] = ""
            return ""
        text = doc[idx].get_text() or ""
        # Normalise whitespace a little
        text = re.sub(r"\s+", " ", text).strip()
        _pdf_page_cache[key] = text
        return text
    except Exception:
        _pdf_page_cache[key] = ""
        return ""


# ── Source-page parsing (mirrors run_benchmark.py) ───────────────────────────

def _parse_source_pages(ku: dict, layer: str) -> list[tuple[str, int]]:
    raw: list[str] = []
    if layer == "OKU":
        s = ku.get("source")
        if s:
            raw = [s]
    else:
        raw = ku.get("sources") or []

    pages = []
    for src in raw:
        try:
            parts = [p.strip() for p in src.split(",")]
            pdf_name = parts[0]
            page_part = next((p for p in parts if p.lower().startswith("page")), None)
            if page_part:
                page_num = int("".join(c for c in page_part if c.isdigit()))
                pages.append((pdf_name, page_num))
        except Exception:
            pass
    return pages


def _collect_all_source_pages(ku_id: str, layer: str) -> list[tuple[str, int]]:
    """
    Scan all run directories for this KU ID and collect the union of all
    (pdf, page) references — including from 'loser' copies after dedup.
    """
    seen: set[tuple[str, int]] = set()
    pages: list[tuple[str, int]] = []

    for run_name in ALL_RUNS:
        ku_path = KB_RUNS_DIR / run_name / layer / f"{ku_id}.yaml"
        if not ku_path.exists():
            continue
        try:
            ku = yaml.safe_load(ku_path.read_text())
            for page in _parse_source_pages(ku, layer):
                if page not in seen:
                    seen.add(page)
                    pages.append(page)
        except Exception:
            pass

    return pages


# ── Main backfill logic ───────────────────────────────────────────────────────

def backfill(dry_run: bool = False) -> None:
    print(f"\n── Backfill source passages ({'DRY RUN' if dry_run else 'LIVE'}) ──")

    if not KU_INDEX.exists():
        print(f"  ✗ KU index not found at {KU_INDEX}")
        return

    data = json.loads(KU_INDEX.read_text())
    entries = data["entries"]
    print(f"  KUs to enrich: {len(entries)}")

    t0 = time.time()
    missing_pdf = 0
    total_passages = 0
    multi_source = 0

    for i, entry in enumerate(entries):
        ku_id = entry["id"]
        layer = entry["layer"]

        # Collect all source pages (winners + losers across all runs)
        all_pages = _collect_all_source_pages(ku_id, layer)

        # Also include whatever was already in source_pages (belt+suspenders)
        existing = [tuple(p) for p in entry.get("source_pages", [])]
        for p in existing:
            if p not in all_pages:
                all_pages.append(p)

        # Update source_pages with the enriched set
        entry["source_pages"] = [list(p) for p in all_pages]

        # Extract passage text for each unique page
        passages: list[str] = []
        for pdf_name, page_num in all_pages:
            text = extract_page_text(pdf_name, page_num)
            if text:
                passages.append(f"[{pdf_name} p.{page_num}]\n{text}")
            else:
                missing_pdf += 1

        if len(all_pages) > 1:
            multi_source += 1

        passage_text = "\n\n---\n\n".join(passages) if passages else ""
        entry["source_passages"] = passage_text
        total_passages += len(passages)

        if (i + 1) % 100 == 0:
            print(f"  … {i+1}/{len(entries)} ({time.time()-t0:.0f}s)")

    print(f"\n  Done in {time.time()-t0:.1f}s")
    print(f"  Total passage blocks retrieved : {total_passages}")
    print(f"  KUs with multiple sources      : {multi_source}")
    print(f"  Pages with no extractable text : {missing_pdf}")

    if dry_run:
        # Show a sample
        sample = next((e for e in entries if e.get("source_passages")), None)
        if sample:
            print(f"\n  Sample ({sample['id']}):")
            print(f"  source_pages: {sample['source_pages']}")
            print(f"  passage snippet: {sample['source_passages'][:300]!r}")
        return

    # Write enriched index back
    KU_INDEX.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"\n  Saved enriched index → {KU_INDEX}")

    # Regenerate binary cache
    _CACHE.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in data.items() if k != "vectors"}
    (_CACHE / "ku_meta.json").write_text(json.dumps(meta, ensure_ascii=False))

    vectors = np.array(data["vectors"], dtype=np.float32)
    np.save(str(_CACHE / "ku_vectors.npy"), vectors)
    print(f"  Binary cache regenerated → {_CACHE}/")
    print(f"  ku_meta.json size: {(_CACHE / 'ku_meta.json').stat().st_size // 1024}KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Show stats and a sample without writing files")
    args = parser.parse_args()
    backfill(dry_run=args.dry_run)
