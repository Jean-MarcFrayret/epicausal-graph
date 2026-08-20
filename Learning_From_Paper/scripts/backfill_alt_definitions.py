"""
Backfill alt_definitions on OKU winner nodes from archived dedup queues.

Background
----------
Before the alt_definitions feature was added, _apply_dedup() only flagged
the loser — it never transferred the loser's definition/source to the winner.
This script replays every decided dedup pair from a queue file and enriches
each winner OKU with an alt_definitions entry carrying the loser's label,
definition, and source.  The loser files themselves are not modified.

Usage
-----
  python scripts/backfill_alt_definitions.py \
      --queue  KnowledgeBase/Active/dedup_review_queue.yaml \
      --oku-dir KnowledgeBase/Runs/Run_010/OKU

  # Dry-run (show what would change without writing):
  python scripts/backfill_alt_definitions.py ... --dry-run
"""

from __future__ import annotations
import argparse
import yaml
from pathlib import Path


def load_oku(oku_dir: Path, uid: str) -> dict | None:
    p = oku_dir / f"{uid}.yaml"
    if not p.exists():
        return None
    return yaml.safe_load(p.read_text()) or {}


def save_oku(oku_dir: Path, data: dict) -> None:
    uid = data["id"]
    p = oku_dir / f"{uid}.yaml"
    p.write_text(yaml.dump(data, allow_unicode=True, sort_keys=False,
                            default_flow_style=False))


def backfill(queue_path: Path, oku_dir: Path, dry_run: bool = False) -> None:
    queue = yaml.safe_load(queue_path.read_text()) or {}
    pairs = queue.get("pairs", [])

    decided = [
        p for p in pairs
        if p.get("decision") in ("keep_a", "keep_b")
    ]
    print(f"Queue   : {queue_path}")
    print(f"OKU dir : {oku_dir}")
    print(f"Pairs with keep decision : {len(decided)} / {len(pairs)}")
    print()

    enriched = 0
    skipped_no_file = 0
    skipped_already = 0
    skipped_non_oku = 0

    for item in decided:
        decision    = item["decision"]
        keep_side   = item["concept_a"] if decision == "keep_a" else item["concept_b"]
        loser_side  = item["concept_b"] if decision == "keep_a" else item["concept_a"]

        # Only OKU layer carries alt_definitions
        if keep_side["layer"] != "OKU" or loser_side["layer"] != "OKU":
            skipped_non_oku += 1
            continue

        winner_id = keep_side["unit_id"]
        loser_id  = loser_side["unit_id"]

        winner = load_oku(oku_dir, winner_id)
        loser  = load_oku(oku_dir, loser_id)

        if winner is None or loser is None:
            skipped_no_file += 1
            print(f"  [SKIP] {winner_id} or {loser_id} not found in OKU dir")
            continue

        existing_ids = {a.get("source_oku_id") for a in winner.get("alt_definitions", [])}
        if loser_id in existing_ids:
            skipped_already += 1
            continue

        alt = {
            "source_oku_id": loser_id,
            "label":         loser.get("label", ""),
            "definition":    loser.get("definition", ""),
            "source":        loser.get("source", ""),
        }

        if dry_run:
            print(f"  [DRY] {winner_id} ← absorb {loser_id}  ({loser.get('label','')})")
        else:
            winner.setdefault("alt_definitions", []).append(alt)
            save_oku(oku_dir, winner)
            print(f"  [OK]  {winner_id} ← absorbed {loser_id}  ({loser.get('label','')})")

        enriched += 1

    print()
    print(f"{'Would enrich' if dry_run else 'Enriched'} : {enriched} winner OKUs")
    print(f"Already had entry  : {skipped_already}")
    print(f"File not found     : {skipped_no_file}")
    print(f"Non-OKU pairs      : {skipped_non_oku}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill alt_definitions on OKU winners")
    parser.add_argument("--queue",   required=True, help="Path to dedup_review_queue.yaml")
    parser.add_argument("--oku-dir", required=True, help="Path to the OKU/ directory to enrich")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would change without writing")
    args = parser.parse_args()

    backfill(
        queue_path=Path(args.queue),
        oku_dir=Path(args.oku_dir),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
