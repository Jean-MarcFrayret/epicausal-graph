"""
Pipeline runner — entry point for the knowledge extraction system.

Per-paper workflow:
  1. Extract:          python run.py --paper Corpus/paper.pdf --chunk paragraph
  2. Reconcile:        python run.py --reconcile
  3. Review queues:    edit KnowledgeBase/Active/dedup_review_queue.yaml
                            KnowledgeBase/Active/anchor_review_queue.yaml
  4. Apply decisions:  python run.py --reconcile-apply
  5. Link OKUs:        python run.py --link-okus
  6. Archive:          python run.py --archive "notes"
  7. Check runs:       python run.py --list-runs

Cross-paper reconciliation (after ≥2 runs archived):
  python run.py --cross-reconcile                              # default threshold 0.85
  python run.py --cross-reconcile --heatmap                   # also save heatmap PNG
  python run.py --cross-reconcile --threshold 0.80 --heatmap  # lower threshold, separate files
  python run.py --cross-reconcile Run_004 Run_007 Run_008     # specific runs only

Other:
  python run.py --all --chunk paragraph     # extract all PDFs in Corpus/
  python run.py --stats                     # print counts per layer
"""

import argparse
import time
from pathlib import Path

from src.chunker import chunk_pdf, CHUNK_STRATEGIES
from src.extractor import extract_okus, extract_ckus, extract_pkus
from src.validator import validate
from src.storage import save, register_concept, list_layer, list_flagged, archive_active, KB_ROOT
from src.reconciler import run_reconciliation, apply_reconciliation
from src.linker import run_linking
from src.cross_reconciler import run_cross_reconciliation
from src.ai_reconciler import run_ai_reconciliation, AI_MODEL_DEFAULT


# ── Stats ──────────────────────────────────────────────────────────────────

def _reconciliation_done() -> bool:
    """Check whether reconciliation has been run and applied on the Active run."""
    from src.storage import BASE
    dedup  = BASE / "dedup_review_queue.yaml"
    anchor = BASE / "anchor_review_queue.yaml"
    # Reconciliation is considered done if at least one queue file exists
    # (even if empty — meaning no pairs were found above threshold)
    return dedup.exists() or anchor.exists()


def do_cross_reconcile(run_names: list, heatmap: bool = False, threshold: float = 0.85) -> None:
    """Run cross-paper OKU reconciliation across archived runs."""
    runs_dir = KB_ROOT / "Runs"
    if not runs_dir.exists():
        print("No archived runs found.")
        return

    # Resolve which runs to compare
    if run_names:
        run_dirs = []
        for name in run_names:
            rd = runs_dir / name
            if not rd.exists():
                print(f"  ⚠️  Run not found: {rd}")
            else:
                run_dirs.append(rd)
    else:
        run_dirs = sorted(runs_dir.glob("Run_*"))

    if len(run_dirs) < 2:
        print(f"Need at least 2 runs for cross-paper reconciliation. Found: {len(run_dirs)}")
        return

    print(f"\n── Cross-paper OKU reconciliation ──────────────────")
    print(f"  Runs      : {', '.join(rd.name for rd in run_dirs)}")
    print(f"  Threshold : {threshold}")

    # Threshold-stamped filenames so multiple thresholds coexist
    thr_str = f"{threshold:.2f}"
    queue_path   = runs_dir.parent / f"cross_dedup_review_queue_{thr_str}.yaml"
    heatmap_path = (runs_dir.parent / f"cross_similarity_heatmap_{thr_str}.png") if heatmap else None

    stats = run_cross_reconciliation(
        run_dirs=run_dirs,
        queue_path=queue_path,
        heatmap_path=heatmap_path,
        threshold=threshold,
    )

    if stats:
        print(f"\n── Summary ──────────────────────────────────────────")
        print(f"  OKUs compared      : {stats['total_okus']}")
        print(f"  Cross-paper pairs  : {stats['cross_pairs']}")
        print(f"  Candidates         : {stats['candidates']}")
        print(f"  AUTO zone (≥0.92)  : {stats['auto']}")
        print(f"  REVIEW zone        : {stats['review']}")
        print(f"  Queue              : {queue_path}")
        if heatmap_path:
            print(f"  Heatmap            : {heatmap_path}")


def do_archive(notes: str) -> None:
    import yaml
    from datetime import datetime

    if not _reconciliation_done():
        print("\n  ⚠️  WARNING: Reconciliation has not been run on this Active set.")
        print("  Duplicates will be archived without deduplication.")
        print("  Run: python run.py --reconcile  then  python run.py --reconcile-apply")
        answer = input("  Archive anyway? (yes/no): ").strip().lower()
        if answer != "yes":
            print("  Archive cancelled.")
            return

    # Read last experiment log entry for metadata
    log_path = Path("experiment_log.yaml")
    last_run = {}
    if log_path.exists():
        with open(log_path) as f:
            entries = yaml.safe_load(f) or []
        if entries:
            last_run = entries[-1]

    metadata = {
        "archived_at": datetime.now().isoformat(timespec="seconds"),
        "notes": notes,
        "paper": last_run.get("paper", "unknown"),
        "chunk_strategy": last_run.get("strategy", "unknown"),
        "elapsed_seconds": last_run.get("elapsed_seconds"),
        "code_version": "post-DD-021-022-023" if "fix" in notes.lower()
                        else "pre-fix",
    }

    run_dir = archive_active(metadata)
    print(f"\n── Archive complete ─────────────────────────────────")
    print(f"  Saved to: {run_dir}")
    print(f"  Stats snapshot written to: {run_dir}/run_metadata.yaml")
    print(f"  Active KnowledgeBase has been reset and is ready for the next run.")


def list_runs() -> None:
    runs_dir = KB_ROOT / "Runs"
    if not runs_dir.exists() or not list(runs_dir.glob("Run_*")):
        print("No archived runs yet.")
        return
    import yaml
    print("\n── Archived runs ────────────────────────────────────")
    for run_dir in sorted(runs_dir.glob("Run_*")):
        meta_path = run_dir / "run_metadata.yaml"
        if meta_path.exists():
            with open(meta_path) as f:
                m = yaml.safe_load(f) or {}
            stats = m.get("stats", {})
            oku = stats.get("OKU", {}).get("total", "?")
            cku = stats.get("CKU", {}).get("total", "?")
            pku = stats.get("PKU", {}).get("total", "?")
            flags = sum(stats.get(l, {}).get("flagged", 0)
                        for l in ("OKU", "CKU", "PKU"))
            print(f"  {run_dir.name}  |  {m.get('paper','?')}  "
                  f"|  {m.get('chunk_strategy','?')}  "
                  f"|  OKU:{oku} CKU:{cku} PKU:{pku} flags:{flags}  "
                  f"|  {m.get('notes','')}")
        else:
            print(f"  {run_dir.name}  (no metadata)")
    print()


def print_stats() -> None:
    print("\n── Knowledge Base statistics ────────────────────────")
    for layer in ("OKU", "CKU", "PKU", "ANC"):
        units = list_layer(layer)
        flagged = [u for u in units if getattr(u, "validation_status", None) == "FLAGGED"]
        print(f"  {layer}: {len(units)} total  |  {len(flagged)} flagged")
    print()


# ── Extraction pipeline ────────────────────────────────────────────────────

def run_extraction(pdf_path: Path, strategy: str, start_chunk: int = 1) -> None:
    print(f"\n── Extraction: {pdf_path.name}  [{strategy} chunks] ──────")
    t_start = time.time()

    # Stage 1 — chunk
    print("  Stage 1: chunking...")
    chunks = chunk_pdf(pdf_path, strategy)
    print(f"    {len(chunks)} chunks produced.")

    if start_chunk > 1:
        print(f"  Resuming from chunk {start_chunk} (skipping {start_chunk - 1} already processed).")

    counts = {"OKU": 0, "CKU": 0, "PKU": 0,
              "OKU_flagged": 0, "CKU_flagged": 0, "PKU_flagged": 0}

    # Stage 2+3 — extract + validate + save
    print("  Stage 2+3: extraction and validation...")
    for i, chunk in enumerate(chunks):
        if i + 1 < start_chunk:
            continue
        print(f"  [{i+1}/{len(chunks)}] {chunk.section[:40]} p.{chunk.page}")

        # Pass A — OKU
        for unit in extract_okus(chunk):
            unit = validate(unit)
            save(unit)
            register_concept(unit.label, "OKU", unit.id)
            counts["OKU"] += 1
            if unit.validation_status == "FLAGGED":
                counts["OKU_flagged"] += 1

        # Pass B — CKU
        for unit in extract_ckus(chunk):
            unit = validate(unit)
            save(unit)
            register_concept(unit.cause, "CKU", unit.id, role="CAUSE")
            register_concept(unit.effect, "CKU", unit.id, role="EFFECT")
            counts["CKU"] += 1
            if unit.validation_status == "FLAGGED":
                counts["CKU_flagged"] += 1

        # Pass C — PKU
        for unit in extract_pkus(chunk):
            unit = validate(unit)
            save(unit)
            register_concept(unit.subject, "PKU", unit.id)
            counts["PKU"] += 1
            if unit.validation_status == "FLAGGED":
                counts["PKU_flagged"] += 1

    elapsed = time.time() - t_start

    print(f"\n  ── Results ──────────────────────────────")
    print(f"  Strategy : {strategy}")
    print(f"  Chunks   : {len(chunks)}")
    print(f"  Elapsed  : {elapsed:.1f}s")
    print(f"  OKU      : {counts['OKU']} extracted  |  {counts['OKU_flagged']} flagged")
    print(f"  CKU      : {counts['CKU']} extracted  |  {counts['CKU_flagged']} flagged")
    print(f"  PKU      : {counts['PKU']} extracted  |  {counts['PKU_flagged']} flagged")

    # Write experiment log entry
    _log_experiment(pdf_path.name, strategy, len(chunks), counts, elapsed)


def _log_experiment(paper: str, strategy: str, n_chunks: int,
                    counts: dict, elapsed: float) -> None:
    log_path = Path("experiment_log.yaml")
    import yaml

    entry = {
        "paper": paper,
        "strategy": strategy,
        "chunks": n_chunks,
        "elapsed_seconds": round(elapsed, 1),
        "OKU_total": counts["OKU"],
        "OKU_flagged": counts["OKU_flagged"],
        "CKU_total": counts["CKU"],
        "CKU_flagged": counts["CKU_flagged"],
        "PKU_total": counts["PKU"],
        "PKU_flagged": counts["PKU_flagged"],
    }

    existing = []
    if log_path.exists():
        with open(log_path) as f:
            existing = yaml.safe_load(f) or []

    existing.append(entry)
    with open(log_path, "w") as f:
        yaml.dump(existing, f, allow_unicode=True,
                  sort_keys=False, default_flow_style=False)

    print(f"\n  Experiment logged → {log_path}")


# ── CLI ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Knowledge extraction pipeline"
    )
    parser.add_argument("--paper", type=Path,
                        help="Path to a single PDF paper to extract from")
    parser.add_argument("--all", action="store_true",
                        help="Extract all PDF files found in the Corpus/ folder")
    parser.add_argument("--chunk", choices=CHUNK_STRATEGIES,
                        default="paragraph",
                        help="Chunking strategy (default: paragraph)")
    parser.add_argument("--archive", metavar="NOTES",
                        help="Archive Active run → Runs/Run_NNN and reset Active")
    parser.add_argument("--list-runs", action="store_true",
                        help="List all archived runs with their stats")
    parser.add_argument("--reconcile", action="store_true",
                        help="Run Stage 4: embed concepts and flag similar pairs")
    parser.add_argument("--reconcile-apply", action="store_true",
                        help="Apply human decisions from review queue → anchor nodes")
    parser.add_argument("--link-okus", action="store_true",
                        help="Stage 5: resolve OKU label text to OKU IDs for graph edges")
    parser.add_argument("--stats", action="store_true",
                        help="Print Knowledge Base statistics")
    parser.add_argument("--cross-reconcile", action="store_true",
                        help="Run cross-paper OKU reconciliation across archived runs")
    parser.add_argument("--heatmap", action="store_true",
                        help="With --cross-reconcile: also save a similarity heatmap PNG")
    parser.add_argument("--threshold", type=float, default=0.85, metavar="T",
                        help="With --cross-reconcile: minimum cosine similarity (default: 0.85)")
    parser.add_argument("--reconcile-ai", action="store_true",
                        help="AI synthesis pass: call Claude to propose canonical definitions for duplicate groups")
    parser.add_argument("--cross-reconcile-ai", action="store_true",
                        help="AI synthesis pass on cross-paper queue: annotate cross_dedup_review_queue_{threshold}.yaml")
    parser.add_argument("--ai-model", default=AI_MODEL_DEFAULT,
                        help=f"Anthropic model to use (default: {AI_MODEL_DEFAULT})")
    parser.add_argument("--api-key", default=None,
                        help="Anthropic API key (default: ANTHROPIC_API_KEY env var)")
    parser.add_argument("--start-chunk", type=int, default=1, metavar="N",
                        help="Resume extraction from chunk N (1-based, default: 1)")
    parser.add_argument("runs", nargs="*", metavar="RUN",
                        help="Optional: specific Run_NNN names to include (default: all runs)")
    args = parser.parse_args()

    if args.reconcile_ai:
        from src.storage import BASE
        print(f"\n── AI reconciliation pass ───────────────────────────")
        print(f"  Model : {args.ai_model}")
        stats = run_ai_reconciliation(
            kb_active_path=BASE,
            model=args.ai_model,
            api_key=args.api_key,
        )
        if stats:
            print(f"\n── Summary ──────────────────────────────────────────")
            print(f"  Tokens used      : {stats['total_input_tokens']} in / {stats['total_output_tokens']} out")
            print(f"  Estimated cost   : ${stats['estimated_cost_usd']}")
            print(f"\n  Reload the Inspector → 🔀 Reconciliation Review to see proposals.")
    elif args.cross_reconcile_ai:
        from src.ai_reconciler import run_cross_ai_reconciliation
        from src.storage import BASE
        print(f"\n── Cross-paper AI reconciliation pass ───────────────")
        print(f"  Model     : {args.ai_model}")
        print(f"  Threshold : {args.threshold}")
        run_cross_ai_reconciliation(
            kb_path=BASE.parent,
            threshold=args.threshold,
            model=args.ai_model,
            api_key=args.api_key,
        )
    elif args.cross_reconcile:
        do_cross_reconcile(args.runs or [], heatmap=args.heatmap, threshold=args.threshold)
    elif args.archive:
        do_archive(args.archive)
    elif args.link_okus:
        run_linking()
    elif args.list_runs:
        list_runs()
    elif args.stats:
        print_stats()
    elif args.reconcile:
        run_reconciliation()
    elif args.reconcile_apply:
        apply_reconciliation()
    elif args.all:
        corpus = sorted(Path("Corpus").glob("*.pdf"))
        if not corpus:
            print("No PDF files found in Corpus/")
            raise SystemExit(1)
        print(f"Found {len(corpus)} papers in Corpus/")
        for i, pdf in enumerate(corpus):
            print(f"\n[{i+1}/{len(corpus)}] {pdf.name}")
            run_extraction(pdf, args.chunk)
        print("\nAll papers processed. Run --stats to see totals.")
    elif args.paper:
        if not args.paper.exists():
            print(f"Error: file not found: {args.paper}")
            raise SystemExit(1)
        run_extraction(args.paper, args.chunk, start_chunk=args.start_chunk)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
