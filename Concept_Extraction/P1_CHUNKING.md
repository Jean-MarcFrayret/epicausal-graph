# P#1 Chunking — How EpiCausal splits a paper for discovery

**Scope:** the unit of text that P#1 (candidate discovery) reads at a time, how it is
produced from a PDF, and the parameters that govern it. Code lives in
`src/chunker.py` (PDF → sections) and `src/pipeline.py::run_p1_sections` (sections → LLM calls).

---

## TL;DR

The P#1 "chunk" is a **section**, not a fixed-size window. EpiCausal splits each paper on
**heading boundaries** (semantic chunking), then feeds each whole section to the LLM. There is
**no sliding window and no token overlap** — the deliberate opposite of naive-RAG chunking. A
30,000-character cap is only a safety net for pathologically large monolithic sections.

Pipeline: `load_paper()` → PDF text → strip noise → truncate at References → split into
sections by heading → cap oversized sections → each section is read by P#1 in **two LLM passes**
(OKU, then CKU/ECKU).

---

## Step by step

### 1. PDF → text  (`chunker.py::_extract_full_text`, `load_paper`)
- Text is extracted page-by-page with PyMuPDF (`fitz`).
- Per-page **noise stripping** (`_NOISE_RE`): bare page numbers, `arXiv:` ids, `doi:` lines,
  `© YEAR` copyright lines.
- Pages are joined into one `full_text`, and a `page_spans` table records each page's character
  span — so every section can later be mapped back to the **PDF page range** it came from
  (provenance).

### 2. Drop the bibliography  (`_split_sections`)
- `_REFERENCES_RE` finds `References` / `Bibliography`; everything from the **last** such line
  onward is discarded before splitting. (Last, not first, because a table of contents often
  lists "References" near the front — truncating there would drop the whole paper.)

### 3. Split into sections  (`_split_sections`, `_split_by_pattern`)
Three-tier heuristic, each tier a fallback for the previous:

1. **Primary — numbered headings** (`_HEADING_RE`): Roman-numeral (`IV.`), capital-letter
   (`A.`), or digit (`3`, `3.1.2`) prefixes followed by a capital letter.
2. **Fallback — bare title-case headings** (`_HEADING_BARE_RE`): used only if the primary pass
   finds ≤ 1 usable section. Matches short standalone Title Case lines (5–60 chars); explicitly
   excludes `Figure` / `Table` / `Fig.` / `Author` / `Abstract` / `Keyword` lines.
3. **Last resort — one section**: if both fail, the whole paper becomes a single `Full Paper`
   section.

Guards that keep the splitter honest:
- **`_is_false_heading`** rejects structural matches that aren't real headings: lines > 80 chars
  (sentences), lines containing a month name (running-footer dates like "23 June 2025."), and
  page-number running heads (`^\d{3,}\s`, e.g. "1036 Bressler and Marshall et al").
- Text before the first detected heading is titled **`Introduction`**.
- Sections with ≤ 100 characters of body text are dropped.

### 4. Cap oversized sections  (`_cap_section_sizes`, `_MAX_SECTION_CHARS = 30_000`)
Because each section is sent to the LLM **whole in one call**, an oversized section would
silently overflow the context window and be truncated. So any section longer than 30,000 chars
is split into `… (part i/N)` sub-chunks by `_split_text_budget`:
- greedily **pack paragraphs** (`\n\n` boundaries) into ≤ 30k chunks so sentences aren't cut;
- a single paragraph that itself exceeds 30k is hard-sliced as a last resort.

Normal journal/arXiv sections are well under 30k, so this cap is a **no-op** for them; it exists
for the monolithic sections seen in e.g. clinical-guideline PDFs.

### 5. P#1 reads each section — twice  (`pipeline.py::run_p1_sections`)
- Sections are filtered again to those with ≥ 100 chars of text.
- For **each section**, P#1 makes **two LLM calls**:
  - **Pass A — OKU** (`prompts/P1a_oku.md`)
  - **Pass B — CKU + ECKU** (`prompts/P1b_cku_ecku.md`) — *(PKU is deprecated, superseded by
    ECKU)*
- The section text is wrapped as `Section: {title}\n\n<PAPER_TEXT>…</PAPER_TEXT>`.
- Emitted candidates are **deduplicated by lowercased label** across the whole paper, and each is
  stamped with its section's `page_start`/`page_end` for downstream provenance.
- A checkpoint is written after every section, so extraction is resumable.

---

## Parameters at a glance

| Parameter | Value | Where | Effect |
|---|---|---|---|
| Chunk unit | one **section** | `chunker.py` | semantic, heading-delimited |
| Min section body | **100 chars** | `_split_by_pattern`, `run_p1_sections` | tiny fragments dropped |
| Max section size | **30,000 chars** | `_MAX_SECTION_CHARS` | safety split into `part i/N` |
| Overlap | **none** | — | no sliding window / no token overlap |
| LLM calls per section | **2** | `run_p1_sections` | OKU pass + CKU/ECKU pass |
| Dedup key | lowercased **label** | `run_p1_sections` | paper-wide candidate dedup |

---

## Why sections, not windows (design note)

Fixed-size overlapping chunks (the RAG default) cut across argument boundaries and force the
model to reason about half a claim. Heading-delimited sections keep each causal/ontological
argument intact in one prompt, which is what P#1's discovery pass needs. The trade-off is a
dependence on **heading detection**: papers with irregular or absent headings fall back to the
bare-title pass, and ultimately to a single-section read — correct but coarser. The 30k cap is
the only place raw size (rather than structure) drives a split, and only as a context-overflow
guard.

*Related: `DESIGN.md` (architecture), `prompts/P1a_oku.md` & `prompts/P1b_cku_ecku.md` (what each
pass extracts), P#2 evidence gathering and P#3 synthesis consume these candidates downstream.*
