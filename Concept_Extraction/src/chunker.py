"""PDF → text extraction. Supports full-paper and section-by-section modes."""
from __future__ import annotations
from dataclasses import dataclass
import re
import fitz  # PyMuPDF


@dataclass
class Section:
    title: str
    text: str
    page_start: int
    page_end: int


@dataclass
class Paper:
    filename: str
    full_text: str
    sections: list[Section]


# Primary: numbered headings (Roman numerals, capital letters, digits)
_HEADING_RE = re.compile(
    r"^(?:[IVXLC]+\.|[A-Z]\.|§?\s*\d+(?:\.\d+)*\.?)\s+[A-Z]",
    re.MULTILINE,
)
# Fallback: bare title-case headings used when primary finds < 3 sections.
# Matches short standalone lines (5–60 chars) that start with a capital letter,
# contain only word characters and spaces, and don't end with sentence punctuation.
# Avoids figure captions (start with "Figure"/"Table"/"Fig.") and author lines.
_HEADING_BARE_RE = re.compile(
    r"^(?!(?:Figure|Table|Fig\.|Author|Abstract|Keyword)\b)"
    r"[A-Z][A-Za-z ]{4,58}[A-Za-z]$",
    re.MULTILINE,
)
# Noise lines to strip (page numbers, affiliation lines, arxiv ids)
_NOISE_RE = re.compile(
    r"^\s*(\d+\s*$|arXiv:\S+|©\s*\d{4}|doi:\S+)",
    re.MULTILINE,
)

# A line may match _HEADING_RE structurally yet clearly not be a section
# heading. This is domain-general: on clinical-guideline PDFs the numbered
# heading pattern was firing on running-footer dates ("23 June 2025."),
# numbered recommendation sentences, and page-number+author running heads
# ("1036 Bressler and Marshall et al"). None of these are headings in any field.
_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\b"
)


def _is_false_heading(line: str) -> bool:
    """True if a heading-regex match is spurious (not a real section heading)."""
    if len(line) > 80:
        return True                      # real headings are short, not sentences
    if _MONTH_RE.search(line):
        return True                      # running-footer date line
    if re.match(r"^\d{3,}\s", line):
        return True                      # page-number running head ("1036 ...")
    return False


def _strip_noise(text: str) -> str:
    return _NOISE_RE.sub("", text)


def _extract_full_text(
    doc: fitz.Document,
) -> tuple[str, list[tuple[int, str]], list[tuple[int, int, int]]]:
    """Return (full_text, [(page_number, page_text), ...], page_spans).

    page_spans is [(start_offset, end_offset, page_number), ...] giving each
    page's character span within full_text, so a section can be mapped back to
    the PDF page(s) it came from. Noise is stripped per page so the spans stay
    aligned with full_text (the noise regex is line-anchored, so per-page and
    whole-text stripping are equivalent)."""
    pages = []
    for i, page in enumerate(doc):
        pages.append((i + 1, page.get_text()))
    parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    offset = 0
    for pageno, raw in pages:
        clean = _strip_noise(raw)
        parts.append(clean)
        page_spans.append((offset, offset + len(clean), pageno))
        offset += len(clean) + 1   # +1 for the "\n" join separator
    full_text = "\n".join(parts)
    return full_text, pages, page_spans


def _pages_for_span(start: int, end: int,
                    page_spans: list[tuple[int, int, int]]) -> tuple[int, int]:
    """Map a [start, end) char span in full_text to (page_start, page_end)."""
    p_start = p_end = None
    for s, e, pno in page_spans:
        if start < e and end > s:           # spans overlap
            if p_start is None:
                p_start = pno
            p_end = pno
    if p_start is None:
        return (1, 1)
    return (p_start, p_end)


_REFERENCES_RE = re.compile(
    r"^(REFERENCES|References|Bibliography|BIBLIOGRAPHY)\s*$",
    re.MULTILINE,
)


def _split_sections(full_text: str, pages: list[tuple[int, str]],
                    page_spans: list[tuple[int, int, int]] | None = None) -> list[Section]:
    """
    Heuristic section splitter. Splits on lines that look like headings.
    Stops at the References/Bibliography section to avoid bibliography entries
    being treated as sections.
    Falls back to a single section containing the full text when detection fails.
    page_spans (optional) lets each section record its PDF page range.
    """
    page_spans = page_spans or []
    # Truncate at the references section. Use the LAST match, not the first:
    # a table of contents often lists "References" as an entry near the front,
    # and truncating there would drop the whole document. The real bibliography
    # is the last such line. (No-op on papers where it appears only once.)
    ref_matches = list(_REFERENCES_RE.finditer(full_text))
    ref_match = ref_matches[-1] if ref_matches else None
    content_text = full_text[: ref_match.start()] if ref_match else full_text

    def _split_by_pattern(text: str, pattern: re.Pattern) -> list[Section]:
        sections: list[Section] = []
        current_title = "Introduction"
        current_lines: list[str] = []
        seg_start = 0          # offset in `text` of the segment's first content line
        seg_started = False
        pos = 0                # running offset of the current line's start in `text`

        def _flush(end_off: int) -> None:
            p_s, p_e = _pages_for_span(seg_start, end_off, page_spans)
            sections.append(Section(
                title=current_title,
                text="\n".join(current_lines).strip(),
                page_start=p_s, page_end=p_e,
            ))

        for line in text.split("\n"):
            stripped = line.strip()
            if pattern.match(stripped) and not _is_false_heading(stripped):
                if current_lines:
                    _flush(pos)
                current_title = line.strip()
                current_lines = []
                seg_started = False
            else:
                if not seg_started:
                    seg_start = pos
                    seg_started = True
                current_lines.append(line)
            pos += len(line) + 1   # +1 for the "\n" that split() removed

        if current_lines:
            _flush(pos)
        return [s for s in sections if len(s.text.strip()) > 100]

    # Try primary pattern (numbered headings)
    sections = _split_by_pattern(content_text, _HEADING_RE)

    # Fall back to bare title-case headings if primary found nothing useful
    if len(sections) <= 1:
        sections = _split_by_pattern(content_text, _HEADING_BARE_RE)

    # Last resort: single full-paper section
    if len(sections) <= 1:
        sections = [Section(title="Full Paper", text=content_text,
                            page_start=1, page_end=len(pages))]

    return _cap_section_sizes(sections)


# Per-section character budget. Sections feed the LLM whole (one P#1 call each),
# so an oversized section silently overflows the model context and is truncated.
# Normal arXiv sections are well under this, so the cap is a no-op for them; it
# only splits the very large monolithic sections seen in guideline PDFs.
_MAX_SECTION_CHARS = 30_000


def _cap_section_sizes(sections: list[Section]) -> list[Section]:
    """Split any section longer than _MAX_SECTION_CHARS into part 1/N chunks,
    preferring paragraph boundaries so sentences are not cut mid-way."""
    out: list[Section] = []
    for s in sections:
        if len(s.text) <= _MAX_SECTION_CHARS:
            out.append(s)
            continue
        chunks = _split_text_budget(s.text, _MAX_SECTION_CHARS)
        for i, chunk in enumerate(chunks, 1):
            out.append(Section(
                title=f"{s.title} (part {i}/{len(chunks)})",
                text=chunk,
                page_start=s.page_start, page_end=s.page_end,
            ))
    return out


def _split_text_budget(text: str, budget: int) -> list[str]:
    """Greedily pack paragraphs into <=budget chunks; hard-slice a lone paragraph
    that itself exceeds the budget."""
    paras = text.split("\n\n")
    chunks: list[str] = []
    cur = ""
    for p in paras:
        if len(p) > budget:                      # single oversized paragraph
            if cur:
                chunks.append(cur); cur = ""
            for k in range(0, len(p), budget):
                chunks.append(p[k:k + budget])
            continue
        if cur and len(cur) + 2 + len(p) > budget:
            chunks.append(cur); cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def load_paper(pdf_path: str) -> Paper:
    doc = fitz.open(pdf_path)
    full_text, pages, page_spans = _extract_full_text(doc)
    sections = _split_sections(full_text, pages, page_spans)
    filename = pdf_path.split("/")[-1]
    return Paper(filename=filename, full_text=full_text, sections=sections)
