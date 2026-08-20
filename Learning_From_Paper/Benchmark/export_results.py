"""
Export benchmark results to Excel for quick cross-condition comparison.

Reads:
  - results.yaml (C0–C6b, Learning_From_Paper runs)
  - Concept_Extraction/Benchmark/c7_results.yaml (C7, if present)
  - Concept_Extraction/Benchmark/c8_results.yaml (C8, if present)

To add a future run (C9, ...), just append it to EXTERNAL_RUNS below.

Output: benchmark_results.xlsx  (same folder as this script)
"""
from pathlib import Path
import yaml

try:
    import openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
except ImportError:
    print("openpyxl not installed — run: pip install openpyxl")
    raise

HERE     = Path(__file__).parent
ROOT     = HERE.parent.parent  # Claude dev/
CE_BENCH = ROOT / "Concept_Extraction" / "Benchmark"
OFFICIAL_MANIFEST = ROOT / "Shared" / "official_benchmark_queries.yaml"


def load_official_ids():
    """Return the set of official query IDs from the Shared manifest.
    If the manifest is missing, return None (no filtering — include everything)."""
    if not OFFICIAL_MANIFEST.exists():
        print(f"  (warning: {OFFICIAL_MANIFEST.name} not found — including all queries)")
        return None
    m = yaml.safe_load(OFFICIAL_MANIFEST.read_text()).get("official_queries", {})
    ids = set()
    for group in m.values():
        ids.update(group)
    return ids

RESULTS_YAML = HERE / "results.yaml"
OUT_PATH     = HERE / "benchmark_results.xlsx"

# External per-condition result files (one query→quality map each).
# Append future runs here — they appear as extra columns automatically.
EXTERNAL_RUNS = [
    ("C7", CE_BENCH / "c7_results.yaml"),
    ("C8", CE_BENCH / "c8_results.yaml"),
]

# Colour scale: 1=red, 3=yellow, 5=green (hex fills)
def score_fill(score):
    if score is None:
        return None
    if score >= 4.5:
        return PatternFill("solid", fgColor="2ECC71")   # green
    if score >= 3.5:
        return PatternFill("solid", fgColor="A9DFBF")   # light green
    if score >= 2.5:
        return PatternFill("solid", fgColor="F9E79F")   # yellow
    if score >= 1.5:
        return PatternFill("solid", fgColor="F0B27A")   # orange
    return PatternFill("solid", fgColor="EC7063")       # red


def main():
    # ── Load main results ──────────────────────────────────────────────────
    data = yaml.safe_load(RESULTS_YAML.read_text())
    conditions_main = data.get("conditions", [])
    queries_data    = data.get("queries", {})

    # Ordered query list — restricted to the official manifest (excludes Q17 etc.)
    official_ids = load_official_ids()
    keys = queries_data.keys() if official_ids is None else (queries_data.keys() & official_ids)
    query_ids = sorted(keys, key=lambda q: int(q[1:]) if q[1:].isdigit() else 999)

    # ── Load external runs (C7, C8, ...) ───────────────────────────────────
    external_scores: dict[str, dict[str, float]] = {}
    external_conditions: list[str] = []
    for cond, path in EXTERNAL_RUNS:
        if not path.exists():
            print(f"  (skip {cond}: {path.name} not found)")
            continue
        cdata = yaml.safe_load(path.read_text()) or {}
        external_scores[cond] = {
            qid: qr.get("quality")
            for qid, qr in (cdata.get("queries") or {}).items()
        }
        external_conditions.append(cond)

    conditions = conditions_main + external_conditions

    def get_score(cond, qid):
        """Score for (condition, query), whether main or external."""
        if cond in external_scores:
            return external_scores[cond].get(qid)
        return (queries_data.get(qid, {})
                .get("results", {})
                .get(cond, {})
                .get("quality"))

    # ── Build workbook ─────────────────────────────────────────────────────
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Results"

    header_fill   = PatternFill("solid", fgColor="2C3E50")
    header_font   = Font(color="FFFFFF", bold=True)
    subhdr_fill   = PatternFill("solid", fgColor="566573")
    subhdr_font   = Font(color="FFFFFF", bold=True)
    center        = Alignment(horizontal="center", vertical="center")
    thin          = Side(style="thin", color="AAAAAA")
    thin_border   = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Row 1: header
    ws.cell(1, 1, "Query").fill  = header_fill
    ws.cell(1, 1).font           = header_font
    ws.cell(1, 1).alignment      = center
    ws.cell(1, 2, "Type").fill   = header_fill
    ws.cell(1, 2).font           = header_font
    ws.cell(1, 2).alignment      = center

    col = 3
    for cond in conditions:
        ws.cell(1, col, cond).fill      = header_fill
        ws.cell(1, col).font            = header_font
        ws.cell(1, col).alignment       = center
        col += 1

    # Column widths
    ws.column_dimensions["A"].width = 7
    ws.column_dimensions["B"].width = 12
    for i in range(len(conditions)):
        ws.column_dimensions[get_column_letter(3 + i)].width = 8

    # Rows: one per query
    for row_idx, qid in enumerate(query_ids, start=2):
        qdata = queries_data[qid]
        qtype = qdata.get("type", "")

        ws.cell(row_idx, 1, qid).alignment  = center
        ws.cell(row_idx, 2, qtype).alignment = center

        col = 3
        for cond in conditions:
            score = get_score(cond, qid)
            cell = ws.cell(row_idx, col)
            if score is not None:
                cell.value     = score
                cell.fill      = score_fill(score)
            else:
                cell.value     = "—"
            cell.alignment     = center
            cell.border        = thin_border
            col += 1

    # Summary row: averages per condition
    sum_row = len(query_ids) + 2
    ws.cell(sum_row, 1, "AVG").fill      = subhdr_fill
    ws.cell(sum_row, 1).font             = subhdr_font
    ws.cell(sum_row, 1).alignment        = center
    ws.cell(sum_row, 2, "").fill         = subhdr_fill

    col = 3
    for cond in conditions:
        scores = [get_score(cond, qid) for qid in query_ids]
        scores = [s for s in scores if s is not None]
        avg = sum(scores) / len(scores) if scores else None
        cell = ws.cell(sum_row, col)
        if avg is not None:
            cell.value     = round(avg, 2)
            cell.fill      = score_fill(avg)
        cell.font          = subhdr_font
        cell.alignment     = center
        cell.border        = thin_border
        col += 1

    # By-type summary rows
    types = sorted(set(queries_data[q].get("type", "") for q in query_ids))
    type_row = sum_row + 1
    for t in types:
        ws.cell(type_row, 1, t).fill      = subhdr_fill
        ws.cell(type_row, 1).font         = subhdr_font
        ws.cell(type_row, 1).alignment    = center
        ws.cell(type_row, 2, "").fill     = subhdr_fill

        col = 3
        for cond in conditions:
            scores = [get_score(cond, qid) for qid in query_ids
                      if queries_data.get(qid, {}).get("type") == t]
            scores = [s for s in scores if s is not None]
            avg = sum(scores) / len(scores) if scores else None
            cell = ws.cell(type_row, col)
            if avg is not None:
                cell.value  = round(avg, 2)
                cell.fill   = score_fill(avg)
            else:
                cell.value  = "—"
            cell.font       = subhdr_font
            cell.alignment  = center
            cell.border     = thin_border
            col += 1

        type_row += 1

    wb.save(OUT_PATH)
    print(f"Saved → {OUT_PATH}")
    print(f"Conditions: {conditions}")
    print(f"Queries: {len(query_ids)}")


if __name__ == "__main__":
    main()
