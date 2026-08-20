"""
Chunking module: extract text from a PDF and split it into chunks.

Three strategies (DD-013):
  sentence  — one sentence per chunk
  paragraph — one paragraph per chunk
  section   — one section per chunk

Each chunk is a dict:
  {
    "text":    str,
    "paper":   str,   # filename only
    "section": str,   # section title or "Unknown"
    "page":    int,
  }
"""

import re
from dataclasses import dataclass
from pathlib import Path

import fitz   # PyMuPDF


CHUNK_STRATEGIES = ("sentence", "paragraph", "section")


@dataclass
class Chunk:
    text: str
    paper: str
    section: str
    page: int

    @property
    def source_string(self) -> str:
        return f"{self.paper}, {self.section}, page {self.page}"


# ── PDF extraction ─────────────────────────────────────────────────────────

# Patterns that identify non-content lines to strip
_NOISE_PATTERNS = [
    re.compile(r"^\s*\d+\s*$"),                          # bare page numbers
    re.compile(r"^(figure|fig\.|table)\s+\d+", re.I),    # figure/table captions
    re.compile(r"^\s*references?\s*$", re.I),             # "References" heading
    # Running headers: affiliation lines, journal names, arxiv ids
    re.compile(r"arXiv:\d{4}\.\d{4,5}", re.I),
    re.compile(r"^\s*preprint\b", re.I),
    re.compile(r"^.{0,80}(University|Institute|Laboratory|Technologies|Inc\.|Ltd\.)"
               r".{0,80}$"),
]

# Section headings: numbered (1.2 Title) or ALL-CAPS lines, but NOT affiliation lines
_SECTION_HEADING = re.compile(
    r"^(\d{1,2}\.?\d{0,2}\.?\s{1,3}[A-Z][a-zA-Z\s\-:]{3,60}|"
    r"[A-Z][A-Z\s\-]{4,50})$"
)


def _is_noise(line: str) -> bool:
    return any(p.match(line.strip()) for p in _NOISE_PATTERNS)


def extract_pages(pdf_path: Path) -> list[dict]:
    """
    Return a list of page dicts:
      {"text": str, "page": int}
    with noise lines stripped.
    """
    doc = fitz.open(str(pdf_path))
    pages = []
    for page_num, page in enumerate(doc, start=1):
        lines = page.get_text().splitlines()
        clean = [l for l in lines if not _is_noise(l)]
        pages.append({"text": "\n".join(clean), "page": page_num})
    doc.close()
    return pages


# ── Section detection ──────────────────────────────────────────────────────

def _detect_section(line: str) -> bool:
    return bool(_SECTION_HEADING.match(line.strip()))


def _attach_sections(pages: list[dict]) -> list[dict]:
    """
    Add a 'section' key to each page dict.
    Scans page text top-to-bottom; the last detected heading before
    the page's text is used as the section label.
    """
    current_section = "Introduction"
    result = []
    for p in pages:
        for line in p["text"].splitlines():
            if _detect_section(line):
                current_section = line.strip()
        result.append({**p, "section": current_section})
    return result


# ── Three chunking strategies ──────────────────────────────────────────────

def _chunk_by_sentence(pages: list[dict], paper: str) -> list[Chunk]:
    # lazy import — nltk punkt only needed here
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    from nltk.tokenize import sent_tokenize

    chunks = []
    for p in pages:
        sentences = sent_tokenize(p["text"])
        for sent in sentences:
            sent = sent.strip()
            if len(sent) > 20:   # skip very short fragments
                chunks.append(Chunk(
                    text=sent,
                    paper=paper,
                    section=p["section"],
                    page=p["page"],
                ))
    return chunks


def _chunk_by_paragraph(pages: list[dict], paper: str) -> list[Chunk]:
    chunks = []
    for p in pages:
        # paragraphs are separated by blank lines
        paragraphs = re.split(r"\n\s*\n", p["text"])
        for para in paragraphs:
            para = para.strip()
            if len(para) > 40:
                chunks.append(Chunk(
                    text=para,
                    paper=paper,
                    section=p["section"],
                    page=p["page"],
                ))
    return chunks


def _chunk_by_section(pages: list[dict], paper: str) -> list[Chunk]:
    """Accumulate pages with the same section label into one chunk."""
    chunks = []
    current_section = None
    current_text = []
    current_page = 1

    for p in pages:
        if p["section"] != current_section:
            if current_text and current_section:
                chunks.append(Chunk(
                    text="\n".join(current_text).strip(),
                    paper=paper,
                    section=current_section,
                    page=current_page,
                ))
            current_section = p["section"]
            current_text = [p["text"]]
            current_page = p["page"]
        else:
            current_text.append(p["text"])

    if current_text and current_section:
        chunks.append(Chunk(
            text="\n".join(current_text).strip(),
            paper=paper,
            section=current_section,
            page=current_page,
        ))
    return chunks


# ── Public API ─────────────────────────────────────────────────────────────

def chunk_pdf(pdf_path, strategy: str = "paragraph") -> list:
    """
    Extract and chunk a PDF.

    Args:
        pdf_path: path to the PDF file
        strategy: "sentence" | "paragraph" | "section"

    Returns:
        list of Chunk objects, each with text + source metadata
    """
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"strategy must be one of {CHUNK_STRATEGIES}")

    pdf_path = Path(pdf_path)
    paper = pdf_path.name

    pages = extract_pages(pdf_path)
    pages = _attach_sections(pages)

    if strategy == "sentence":
        return _chunk_by_sentence(pages, paper)
    elif strategy == "paragraph":
        return _chunk_by_paragraph(pages, paper)
    else:
        return _chunk_by_section(pages, paper)
