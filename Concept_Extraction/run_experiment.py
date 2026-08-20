"""
Entry point for the extraction experiment.
Usage:
    # Paper 1 (full discovery):
    python run_experiment.py --paper Corpus/2602.05665v1.pdf --p1 sections --p2 embedding

    # Papers 2+ (incremental — recognition + selective discovery):
    python run_experiment.py --paper Corpus/Survey_of_Memory_SSRN.pdf --incremental \\
        --kb KnowledgeBase/Papers/2602.05665v1/sections_embedding --p2 embedding

    # Run all 6 strategy combinations (P1 × P2) for paper 1:
    python run_experiment.py --all
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

from src.chunker import load_paper
from src.pipeline import run_pipeline, run_pipeline_incremental
from src.search import search_keyword, search_embedding, search_llm
from src.storage import save_result
from src.evaluator import evaluate, print_report

GOLD_STANDARD = "GoldStandard_2602.05665v1.yaml"

SEARCH_FNS = {
    "keyword":   search_keyword,
    "embedding": search_embedding,
    "llm":       search_llm,
}


def run_one(pdf_path: str, p1_scope: str, p2_strategy: str, run_label=None) -> None:
    label = run_label or p2_strategy
    print(f"\nRunning: P1={p1_scope}  P2={p2_strategy}  label={label}  paper={Path(pdf_path).name}")
    paper = load_paper(pdf_path)
    search_fn = SEARCH_FNS[p2_strategy]

    result = run_pipeline(
        paper=paper,
        p1_scope=p1_scope,
        search_fn=search_fn,
        p2_strategy_name=label,
    )

    written = save_result(result)
    print(f"Saved: {sum(len(v) for v in written.values())} KU files")
    print(f"  OKU: {len(result.oku_list)}  CKU: {len(result.cku_list)}  ECKU: {len(result.ecku_list)}  PKU: {len(result.pku_list)}")
    print(f"  Candidates: {result.candidate_count}  Audit iterations: {result.audit_iterations}")

    if Path(GOLD_STANDARD).exists():
        eval_result = evaluate(result, GOLD_STANDARD)
        print_report(eval_result)
    else:
        print(f"(Gold standard not found at {GOLD_STANDARD} — skipping evaluation)")


def run_all(pdf_path: str) -> None:
    from src.evaluator import EvalResult
    results: list[EvalResult] = []

    for p1 in ["full", "sections"]:
        for p2 in ["keyword", "embedding", "llm"]:
            print(f"\n{'='*60}")
            paper = load_paper(pdf_path)
            search_fn = SEARCH_FNS[p2]
            result = run_pipeline(
                paper=paper,
                p1_scope=p1,
                search_fn=search_fn,
                p2_strategy_name=p2,
            )
            save_result(result)
            if Path(GOLD_STANDARD).exists():
                er = evaluate(result, GOLD_STANDARD)
                results.append(er)

    if results:
        print(f"\n{'='*60}")
        print("COMPARISON TABLE")
        print(f"{'='*60}")
        print(f"{'Config':<25} {'Recall':>8} {'Completeness':>14} {'Flagged':>10}")
        print("-" * 60)
        for er in sorted(results, key=lambda x: x.recall, reverse=True):
            config = f"P1={er.p1_scope} P2={er.p2_strategy}"
            print(f"{config:<25} {er.recall:>7.1%}  {er.mean_completeness:>13.1%}  {er.flagged_rate:>9.1%}")


def run_incremental(pdf_path: str, kb_dirs: list[str], p2_strategy: str, run_label=None) -> None:
    """
    Incremental extraction for papers 2+.
    kb_dirs: one or more existing KB run directories (all used for guidance).
    New KUs are saved into a separate directory for this paper.
    run_label: override the run directory label (default: same as p2_strategy).
    """
    from src.storage import save_result, migrate_kb_run_to_versioned
    label = run_label or p2_strategy

    kb_paths = []
    for kb_dir in kb_dirs:
        p = Path(kb_dir)
        if not p.exists():
            print(f"ERROR: KB directory not found: {p}")
            sys.exit(1)
        # Ensure OKU files are in versioned format before incremental run
        result = migrate_kb_run_to_versioned(p)
        if result["migrated"] > 0:
            print(f"  [MIGRATE] {p.name}: {result['migrated']} OKU files migrated to versioned format")
        kb_paths.append(p)

    t0 = datetime.now()
    print(f"\nRunning incremental: paper={Path(pdf_path).name}  "
          f"kb={[p.name for p in kb_paths]}  P2={p2_strategy}  started={t0.strftime('%H:%M:%S')}")
    paper = load_paper(pdf_path)
    search_fn = SEARCH_FNS[p2_strategy]

    result = run_pipeline_incremental(
        paper=paper,
        kb_run_dirs=kb_paths,
        search_fn=search_fn,
        p2_strategy_name=label,
    )

    if result.candidate_count > 0:
        # New KUs go into their own directory for this paper
        written = save_result(result)
        print(f"Saved: {sum(len(v) for v in written.values())} new KU files")
    elapsed = datetime.now() - t0
    h, m = divmod(int(elapsed.total_seconds()), 3600)
    m, s = divmod(m, 60)
    print(f"  New OKU: {len(result.oku_list)}  CKU: {len(result.cku_list)}  ECKU: {len(result.ecku_list)}  PKU: {len(result.pku_list)}")
    print(f"  Finished: {datetime.now().strftime('%H:%M:%S')}  elapsed: {h}h{m:02d}m{s:02d}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="Corpus/2602.05665v1.pdf")
    ap.add_argument("--p1", choices=["sections"])
    ap.add_argument("--p2", choices=["keyword", "embedding", "llm"])
    ap.add_argument("--label", default=None,
                    help="Override run directory label (default: same as --p2). "
                         "Use to run C8 side-by-side without overwriting an existing run.")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--incremental", action="store_true",
                    help="Recognition+extend mode for papers 2+")
    ap.add_argument("--kb", nargs="+", default=None,
                    help="One or more KB run dirs to use as guidance (required with --incremental)")
    args = ap.parse_args()

    if args.incremental:
        if not args.kb or not args.p2:
            print("--incremental requires --kb <path> [<path> ...] and --p2 <strategy>")
            ap.print_help()
            sys.exit(1)
        run_incremental(args.paper, args.kb, args.p2, run_label=args.label)
    elif args.all:
        run_all(args.paper)
    elif args.p1 and args.p2:
        run_one(args.paper, args.p1, args.p2, run_label=args.label)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
