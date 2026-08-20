"""
export_results_xlsx.py — Export all raw experimental data to an Excel workbook.

Sheets produced
───────────────
  1. benchmark_queries   — one row per (query × condition), all raw metrics
  2. benchmark_summary   — one row per condition, aggregate stats
  3. extraction_runs     — one row per extraction run from experiment_log.yaml
  4. ku_inventory        — one row per KU in the active benchmark index

Run any time to refresh the file:
    python scripts/export_results_xlsx.py

Output: Benchmark/results_raw.xlsx
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT         = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "Benchmark" / "results.yaml"
QUERIES_FILE = ROOT / "Benchmark" / "queries.yaml"
EXPLOG_FILE  = ROOT / "experiment_log.yaml"
KU_META_FILE = ROOT / "Benchmark" / "ku_index.json"
OUT_FILE     = ROOT / "Benchmark" / "results_raw.xlsx"

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
except ImportError:
    print("openpyxl not found — installing …")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl", "-q"])
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter


# ── Style helpers ─────────────────────────────────────────────────────────────

HEADER_FILL   = PatternFill("solid", fgColor="1F3864")   # dark navy
SUBHDR_FILL   = PatternFill("solid", fgColor="2F5496")   # medium blue
ALT_FILL      = PatternFill("solid", fgColor="DCE6F1")   # light blue
C1_FILL       = PatternFill("solid", fgColor="FCE4D6")   # salmon for C1
C4_FILL       = PatternFill("solid", fgColor="E2EFDA")   # green for C4
WHITE_FILL    = PatternFill("solid", fgColor="FFFFFF")
HEADER_FONT   = Font(bold=True, color="FFFFFF", size=11)
SUBHDR_FONT   = Font(bold=True, color="FFFFFF", size=10)
BODY_FONT     = Font(size=10)
BOLD_FONT     = Font(bold=True, size=10)
THIN          = Side(style="thin", color="BFBFBF")
THIN_BORDER   = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

CONDITION_FILLS = {"C1": C1_FILL, "C4": C4_FILL}


def _style_header_row(ws, row: int, ncols: int, fill=None) -> None:
    fill = fill or HEADER_FILL
    for col in range(1, ncols + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = fill
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER


def _style_data_row(ws, row: int, ncols: int, fill=None) -> None:
    for col in range(1, ncols + 1):
        cell = ws.cell(row=row, column=col)
        if fill:
            cell.fill = fill
        cell.font = BODY_FONT
        cell.border = THIN_BORDER
        cell.alignment = Alignment(vertical="top", wrap_text=False)


def _auto_width(ws, min_w=8, max_w=60) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                max_len = max(max_len, len(str(cell.value or "")))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max_w, max(min_w, max_len + 2))


def _freeze(ws, cell="A2") -> None:
    ws.freeze_panes = cell


# ── Sheet 1: benchmark_queries ────────────────────────────────────────────────

def write_benchmark_queries(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("benchmark_queries")
    ws.sheet_properties.tabColor = "2F5496"

    headers = [
        "query_id", "query_type", "query_text",
        "gold_ku_ids", "gold_count",
        "condition",
        "mrr", "hit_rank1",
        "retrieval_s", "generation_s", "latency_s",
        "context_tokens",
        "quality_score",
        "answer_status",       # OK / TIMEOUT / ERROR / NO_CONTEXT
        "judge_note",
        "retrieved_ku_1", "retrieved_ku_2", "retrieved_ku_3",
        "retrieved_ku_4", "retrieved_ku_5",
        "answer_text",
    ]

    ws.append(headers)
    _style_header_row(ws, 1, len(headers))
    ws.row_dimensions[1].height = 32

    if not RESULTS_FILE.exists():
        print("  ⚠ results.yaml not found — benchmark_queries sheet will be empty")
        _auto_width(ws)
        _freeze(ws)
        return

    data = yaml.safe_load(RESULTS_FILE.read_text())
    queries_data = data.get("queries", {})

    row_num = 2
    for qid in sorted(queries_data.keys()):
        q = queries_data[qid]
        q_text  = q.get("text", "")
        q_type  = q.get("type", "")
        gold    = q.get("gold", []) or []
        results = q.get("results", {})

        for cond in sorted(results.keys()):
            r = results[cond]
            answer  = r.get("answer", "") or ""
            retrieved = r.get("retrieved", []) or []

            # Classify answer status
            if "[TIMEOUT" in answer:
                status = "TIMEOUT"
            elif "[ERROR" in answer:
                status = "ERROR"
            elif "does not contain" in answer.lower() or "cannot answer" in answer.lower():
                status = "NO_CONTEXT"
            else:
                status = "OK"

            row = [
                qid,
                q_type,
                q_text,
                "; ".join(gold),
                len(gold),
                cond,
                r.get("mrr", ""),
                1 if r.get("mrr", 0) >= 1.0 else 0,
                round(r.get("retrieval_s", 0), 3),
                round(r.get("generation_s", 0), 1),
                round(r.get("latency_s", 0), 1),
                r.get("context_tokens", ""),
                r.get("quality", ""),
                status,
                (r.get("judge_note", "") or "")[:200],
                retrieved[0] if len(retrieved) > 0 else "",
                retrieved[1] if len(retrieved) > 1 else "",
                retrieved[2] if len(retrieved) > 2 else "",
                retrieved[3] if len(retrieved) > 3 else "",
                retrieved[4] if len(retrieved) > 4 else "",
                answer[:500],
            ]
            ws.append(row)
            fill = CONDITION_FILLS.get(cond, WHITE_FILL)
            _style_data_row(ws, row_num, len(headers), fill=fill if row_num % 2 == 0 else None)
            # Always tint by condition for readability
            for col in range(1, len(headers) + 1):
                ws.cell(row=row_num, column=col).fill = fill
                ws.cell(row=row_num, column=col).border = THIN_BORDER
                ws.cell(row=row_num, column=col).font = BODY_FONT
            row_num += 1

    _auto_width(ws)
    _freeze(ws, "A2")
    ws.auto_filter.ref = ws.dimensions
    print(f"  benchmark_queries: {row_num - 2} rows")


# ── Sheet 2: benchmark_summary ────────────────────────────────────────────────

def write_benchmark_summary(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("benchmark_summary")
    ws.sheet_properties.tabColor = "1F3864"

    headers = [
        "condition", "run_date",
        "n_queries", "n_hits",
        "mrr_mean", "mrr_median",
        "quality_mean", "quality_median",
        "retrieval_s_mean", "latency_s_mean",
        "context_tokens_mean",
        "timeout_count", "no_context_count", "ok_count",
        "mrr_what", "mrr_why", "mrr_howsure",
        "quality_what", "quality_why", "quality_howsure",
    ]

    ws.append(headers)
    _style_header_row(ws, 1, len(headers))
    ws.row_dimensions[1].height = 32

    if not RESULTS_FILE.exists():
        _auto_width(ws)
        return

    data     = yaml.safe_load(RESULTS_FILE.read_text())
    run_date = data.get("run_at", "")
    queries  = data.get("queries", {})

    from collections import defaultdict
    import statistics

    cond_data: dict[str, list] = defaultdict(list)

    for qid, q in queries.items():
        q_type  = q.get("type", "")
        for cond, r in q.get("results", {}).items():
            answer = r.get("answer", "") or ""
            if "[TIMEOUT" in answer:
                status = "TIMEOUT"
            elif "does not contain" in answer.lower() or "cannot answer" in answer.lower():
                status = "NO_CONTEXT"
            else:
                status = "OK"
            cond_data[cond].append({
                "mrr":      r.get("mrr", 0),
                "quality":  r.get("quality", 0) or 0,
                "retr_s":   r.get("retrieval_s", 0),
                "lat_s":    r.get("latency_s", 0),
                "tok":      r.get("context_tokens", 0) or 0,
                "status":   status,
                "type":     q_type,
            })

    row_num = 2
    for cond in sorted(cond_data.keys()):
        rows  = cond_data[cond]
        mrrs  = [r["mrr"]     for r in rows]
        quals = [r["quality"] for r in rows if r["quality"] > 0]
        lats  = [r["lat_s"]   for r in rows]
        retrs = [r["retr_s"]  for r in rows]
        toks  = [r["tok"]     for r in rows]

        def by_type(field, t):
            vals = [r[field] for r in rows if r["type"] == t]
            return round(statistics.mean(vals), 4) if vals else ""

        row = [
            cond, run_date,
            len(rows),
            sum(1 for r in rows if r["mrr"] >= 1.0),
            round(statistics.mean(mrrs), 4),
            round(statistics.median(mrrs), 4),
            round(statistics.mean(quals), 4) if quals else "",
            round(statistics.median(quals), 4) if quals else "",
            round(statistics.mean(retrs), 4),
            round(statistics.mean(lats), 2),
            round(statistics.mean(toks), 0),
            sum(1 for r in rows if r["status"] == "TIMEOUT"),
            sum(1 for r in rows if r["status"] == "NO_CONTEXT"),
            sum(1 for r in rows if r["status"] == "OK"),
            by_type("mrr", "WHAT"),
            by_type("mrr", "WHY"),
            by_type("mrr", "HOW-SURE"),
            by_type("quality", "WHAT"),
            by_type("quality", "WHY"),
            by_type("quality", "HOW-SURE"),
        ]
        ws.append(row)
        fill = CONDITION_FILLS.get(cond, WHITE_FILL)
        for col in range(1, len(headers) + 1):
            ws.cell(row=row_num, column=col).fill = fill
            ws.cell(row=row_num, column=col).border = THIN_BORDER
            ws.cell(row=row_num, column=col).font = BODY_FONT
        row_num += 1

    _auto_width(ws)
    _freeze(ws, "A2")
    print(f"  benchmark_summary: {row_num - 2} conditions")


# ── Sheet 3: extraction_runs ──────────────────────────────────────────────────

def write_extraction_runs(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("extraction_runs")
    ws.sheet_properties.tabColor = "375623"

    headers = [
        "run_index", "paper", "strategy", "n_chunks",
        "elapsed_seconds", "elapsed_hours",
        "OKU_total", "OKU_flagged", "OKU_flag_rate_pct",
        "CKU_total", "CKU_flagged", "CKU_flag_rate_pct",
        "PKU_total", "PKU_flagged", "PKU_flag_rate_pct",
        "total_ku",
    ]

    ws.append(headers)
    _style_header_row(ws, 1, len(headers), fill=PatternFill("solid", fgColor="375623"))
    ws.row_dimensions[1].height = 32

    if not EXPLOG_FILE.exists():
        print("  ⚠ experiment_log.yaml not found")
        _auto_width(ws)
        return

    log = yaml.safe_load(EXPLOG_FILE.read_text()) or []
    if isinstance(log, dict):
        log = [log]

    row_num = 2
    for i, entry in enumerate(log, 1):
        oku_total   = entry.get("OKU_total", 0) or 0
        oku_flagged = entry.get("OKU_flagged", 0) or 0
        cku_total   = entry.get("CKU_total", 0) or 0
        cku_flagged = entry.get("CKU_flagged", 0) or 0
        pku_total   = entry.get("PKU_total", 0) or 0
        pku_flagged = entry.get("PKU_flagged", 0) or 0
        elapsed     = entry.get("elapsed_seconds", 0) or 0

        row = [
            i,
            entry.get("paper", ""),
            entry.get("strategy", ""),
            entry.get("chunks", ""),
            round(elapsed, 1),
            round(elapsed / 3600, 2),
            oku_total, oku_flagged,
            round(100 * oku_flagged / oku_total, 1) if oku_total else "",
            cku_total, cku_flagged,
            round(100 * cku_flagged / cku_total, 1) if cku_total else "",
            pku_total, pku_flagged,
            round(100 * pku_flagged / pku_total, 1) if pku_total else "",
            oku_total + cku_total + pku_total,
        ]
        ws.append(row)
        fill = ALT_FILL if row_num % 2 == 0 else WHITE_FILL
        for col in range(1, len(headers) + 1):
            ws.cell(row=row_num, column=col).fill = fill
            ws.cell(row=row_num, column=col).border = THIN_BORDER
            ws.cell(row=row_num, column=col).font = BODY_FONT
        row_num += 1

    _auto_width(ws)
    _freeze(ws, "A2")
    ws.auto_filter.ref = ws.dimensions
    print(f"  extraction_runs: {row_num - 2} rows")


# ── Sheet 4: ku_inventory ─────────────────────────────────────────────────────

def write_ku_inventory(wb: openpyxl.Workbook) -> None:
    ws = wb.create_sheet("ku_inventory")
    ws.sheet_properties.tabColor = "7030A0"

    headers = [
        "ku_id", "layer", "label",
        "definition_text",
        "n_source_pages", "source_pages",
        "has_source_passage",
        "passage_chars",
    ]

    ws.append(headers)
    _style_header_row(ws, 1, len(headers), fill=PatternFill("solid", fgColor="7030A0"))
    ws.row_dimensions[1].height = 32

    if not KU_META_FILE.exists():
        # Fall back to ku_index.json in Benchmark/
        ku_index = ROOT / "Benchmark" / "ku_index.json"
        if not ku_index.exists():
            print("  ⚠ KU index not found — ku_inventory sheet will be empty")
            _auto_width(ws)
            return
        data = json.loads(ku_index.read_text())
    else:
        data = json.loads(KU_META_FILE.read_text())

    entries = data.get("entries", [])

    row_num = 2
    layer_fills = {
        "OKU": PatternFill("solid", fgColor="E2EFDA"),   # green
        "CKU": PatternFill("solid", fgColor="FCE4D6"),   # salmon
        "PKU": PatternFill("solid", fgColor="FFF2CC"),   # yellow
    }

    for entry in entries:
        source_pages = entry.get("source_pages", []) or []
        passage      = entry.get("source_passages", "") or ""
        pages_str    = "; ".join(f"{p[0]} p.{p[1]}" for p in source_pages if len(p) >= 2)

        row = [
            entry.get("id", ""),
            entry.get("layer", ""),
            entry.get("label", ""),
            (entry.get("text", "") or "")[:300],
            len(source_pages),
            pages_str[:200],
            "yes" if passage.strip() else "no",
            len(passage),
        ]
        ws.append(row)
        layer = entry.get("layer", "")
        fill = layer_fills.get(layer, WHITE_FILL)
        for col in range(1, len(headers) + 1):
            ws.cell(row=row_num, column=col).fill = fill
            ws.cell(row=row_num, column=col).border = THIN_BORDER
            ws.cell(row=row_num, column=col).font = BODY_FONT
        row_num += 1

    _auto_width(ws)
    _freeze(ws, "A2")
    ws.auto_filter.ref = ws.dimensions
    print(f"  ku_inventory: {row_num - 2} KUs")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"\n── Exporting results to Excel ──────────────────────────────")

    wb = openpyxl.Workbook()
    # Remove default empty sheet
    wb.remove(wb.active)

    write_benchmark_queries(wb)
    write_benchmark_summary(wb)
    write_extraction_runs(wb)
    write_ku_inventory(wb)

    wb.save(str(OUT_FILE))
    size_kb = OUT_FILE.stat().st_size // 1024
    print(f"\n  ✓ Saved → {OUT_FILE}  ({size_kb} KB)")
    print(f"  Sheets: {[s.title for s in wb.worksheets]}")
    print(f"\n  Re-run any time after new benchmark results to refresh:")
    print(f"  python scripts/export_results_xlsx.py")


if __name__ == "__main__":
    main()
